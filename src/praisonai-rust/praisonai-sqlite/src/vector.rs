//! SQLite-backed [`VectorStoreProtocol`] implementation.

use std::collections::HashMap;

use praisonai::{async_trait, Error, Result, SearchResultItem, VectorRecord, VectorStoreProtocol};
use rusqlite::{params, OptionalExtension, TransactionBehavior};

use crate::db::{sqlite_err, SqliteDatabase, DEFAULT_NAMESPACE};

/// Persistent [`VectorStoreProtocol`] backed by a [`SqliteDatabase`].
///
/// Embeddings are stored as compact little-endian `f32` `BLOB`s (`4 * dims`
/// bytes) with precomputed L2 norms, dimension enforcement, and strict
/// isolation per `namespace`.
#[derive(Clone, Debug)]
pub struct SqliteVectorStore {
    db: SqliteDatabase,
    namespace: String,
}

impl SqliteVectorStore {
    /// Create a vector store in the `"default"` namespace.
    pub fn new(db: SqliteDatabase) -> Self {
        Self::with_namespace(db, DEFAULT_NAMESPACE)
    }

    /// Create a vector store scoped to `namespace`.
    pub fn with_namespace(db: SqliteDatabase, namespace: impl Into<String>) -> Self {
        Self {
            db,
            namespace: namespace.into(),
        }
    }

    /// Namespace isolating this store's vector records.
    pub fn namespace(&self) -> &str {
        &self.namespace
    }
}

fn validate_vector(vector: &[f32]) -> Result<()> {
    if vector.is_empty() {
        return Err(Error::Embedding("the vector is empty".into()));
    }
    if vector.iter().any(|v| !v.is_finite()) {
        return Err(Error::Embedding(
            "the vector contains non-finite values (NaN or infinity)".into(),
        ));
    }
    Ok(())
}

fn l2_norm(vector: &[f32]) -> f64 {
    let sum_sq: f64 = vector.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    sum_sq.sqrt()
}

fn encode_embedding(embedding: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(embedding.len().saturating_mul(4));
    for &v in embedding {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn decode_embedding(bytes: &[u8], expected_dims: usize) -> Result<Vec<f32>> {
    let expected_bytes = expected_dims
        .checked_mul(4)
        .ok_or_else(|| Error::Embedding("vector dimension overflow".into()))?;
    if bytes.len() != expected_bytes {
        return Err(Error::Embedding(format!(
            "corrupted vector blob: expected {expected_bytes} bytes for {expected_dims} dimensions, got {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(expected_dims);
    for &chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

fn dot_with_le_bytes(query: &[f32], blob: &[u8]) -> Result<f64> {
    let expected_bytes = query
        .len()
        .checked_mul(4)
        .ok_or_else(|| Error::Embedding("vector dimension overflow".into()))?;
    if blob.len() != expected_bytes {
        return Err(Error::Embedding(format!(
            "corrupted vector blob: expected {expected_bytes} bytes, got {}",
            blob.len()
        )));
    }
    let mut sum = 0.0_f64;
    for (&q, &chunk) in query.iter().zip(blob.as_chunks::<4>().0) {
        let v = f32::from_le_bytes(chunk);
        sum += f64::from(q) * f64::from(v);
    }
    Ok(sum)
}

fn cosine_similarity_from_dot(dot: f64, norm_a: f64, norm_b: f64) -> f32 {
    let denom = norm_a * norm_b;
    if denom == 0.0 || !denom.is_finite() {
        return 0.0;
    }
    let sim = dot / denom;
    if sim.is_finite() {
        sim.clamp(-1.0, 1.0) as f32
    } else {
        0.0
    }
}

fn check_namespace_dims(
    conn: &rusqlite::Connection,
    namespace: &str,
    got_dims: usize,
) -> Result<Option<usize>> {
    let existing: Option<i64> = conn
        .query_row(
            "SELECT dims FROM vectors WHERE namespace = ?1 LIMIT 1",
            params![namespace],
            |row| row.get(0),
        )
        .optional()
        .map_err(|e| sqlite_err("cannot check vector dimensions", e))?;

    let Some(existing_i64) = existing else {
        return Ok(None);
    };
    let existing_dims = usize::try_from(existing_i64)
        .map_err(|_| Error::Embedding(format!("invalid stored vector dimension {existing_i64}")))?;

    if existing_dims != got_dims {
        return Err(Error::Embedding(format!(
            "the store holds vectors of {existing_dims} dimensions, got {got_dims}"
        )));
    }
    Ok(Some(existing_dims))
}

fn parse_metadata(id: &str, metadata_json: &str) -> Result<HashMap<String, String>> {
    serde_json::from_str(metadata_json)
        .map_err(|e| Error::from(e).with_context(format!("corrupted vector metadata for '{id}'")))
}

fn decode_record(
    id: String,
    text: String,
    blob: Vec<u8>,
    dims: i64,
    metadata_json: String,
) -> Result<VectorRecord> {
    let expected_dims = usize::try_from(dims)
        .map_err(|_| Error::Embedding(format!("invalid stored vector dimension {dims}")))?;
    let embedding = decode_embedding(&blob, expected_dims)?;
    let metadata = parse_metadata(&id, &metadata_json)?;
    Ok(VectorRecord {
        id,
        text,
        embedding,
        metadata,
    })
}

#[async_trait]
impl VectorStoreProtocol for SqliteVectorStore {
    async fn add(&self, record: VectorRecord) -> Result<String> {
        validate_vector(&record.embedding)?;
        let dims = record.embedding.len();
        let dims_i64 = i64::try_from(dims)
            .map_err(|_| Error::Embedding(format!("vector dimension {dims} exceeds SQLite range")))?;
        let norm = l2_norm(&record.embedding);
        let blob = encode_embedding(&record.embedding);
        let metadata_json = serde_json::to_string(&record.metadata)?;
        let namespace = self.namespace.clone();
        let id = record.id;
        let text = record.text;

        self.db
            .with_conn(move |conn| {
                let tx = conn
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .map_err(|e| sqlite_err("cannot begin vector upsert transaction", e))?;

                check_namespace_dims(&tx, &namespace, dims)?;

                tx.execute(
                    "INSERT INTO vectors (namespace, id, text, embedding, norm, dims, metadata_json)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                     ON CONFLICT(namespace, id) DO UPDATE SET
                         text = excluded.text,
                         embedding = excluded.embedding,
                         norm = excluded.norm,
                         dims = excluded.dims,
                         metadata_json = excluded.metadata_json",
                    params![namespace, id, text, blob, norm, dims_i64, metadata_json],
                )
                .map_err(|e| sqlite_err(format!("cannot store vector '{id}'"), e))?;

                tx.commit()
                    .map_err(|e| sqlite_err("cannot commit vector upsert transaction", e))?;
                Ok(id)
            })
            .await
    }

    async fn search(&self, query_embedding: &[f32], limit: usize) -> Result<Vec<SearchResultItem>> {
        validate_vector(query_embedding)?;
        let query = query_embedding.to_vec();
        let query_norm = l2_norm(&query);
        let namespace = self.namespace.clone();

        self.db
            .with_conn(move |conn| {
                if check_namespace_dims(conn, &namespace, query.len())?.is_none() || limit == 0 {
                    return Ok(Vec::new());
                }

                let mut stmt = conn
                    .prepare(
                        "SELECT id, text, embedding, norm, metadata_json
                         FROM vectors
                         WHERE namespace = ?1",
                    )
                    .map_err(|e| sqlite_err("cannot prepare vector search query", e))?;

                let rows = stmt
                    .query_map(params![namespace], |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            row.get::<_, String>(1)?,
                            row.get::<_, Vec<u8>>(2)?,
                            row.get::<_, f64>(3)?,
                            row.get::<_, String>(4)?,
                        ))
                    })
                    .map_err(|e| sqlite_err("cannot execute vector search query", e))?;

                let mut items = Vec::new();
                for row in rows {
                    let (id, text, blob, norm, metadata_json) =
                        row.map_err(|e| sqlite_err("cannot read vector row", e))?;
                    let dot = dot_with_le_bytes(&query, &blob)?;
                    let score = cosine_similarity_from_dot(dot, query_norm, norm);
                    let metadata = parse_metadata(&id, &metadata_json)?;
                    items.push(SearchResultItem {
                        metadata,
                        ..SearchResultItem::new(id, text, score)
                    });
                }

                items.sort_by(|a, b| {
                    let ka = if a.score.is_nan() {
                        f32::NEG_INFINITY
                    } else {
                        a.score
                    };
                    let kb = if b.score.is_nan() {
                        f32::NEG_INFINITY
                    } else {
                        b.score
                    };
                    kb.total_cmp(&ka)
                });
                items.truncate(limit);
                Ok(items)
            })
            .await
    }

    async fn get(&self, id: &str) -> Result<Option<VectorRecord>> {
        let namespace = self.namespace.clone();
        let id = id.to_string();
        self.db
            .with_conn(move |conn| {
                let row = conn
                    .query_row(
                        "SELECT id, text, embedding, dims, metadata_json
                         FROM vectors
                         WHERE namespace = ?1 AND id = ?2",
                        params![namespace, id],
                        |row| {
                            Ok((
                                row.get::<_, String>(0)?,
                                row.get::<_, String>(1)?,
                                row.get::<_, Vec<u8>>(2)?,
                                row.get::<_, i64>(3)?,
                                row.get::<_, String>(4)?,
                            ))
                        },
                    )
                    .optional()
                    .map_err(|e| sqlite_err(format!("cannot load vector '{id}'"), e))?;

                match row {
                    Some((id, text, blob, dims, metadata_json)) => {
                        Ok(Some(decode_record(id, text, blob, dims, metadata_json)?))
                    }
                    None => Ok(None),
                }
            })
            .await
    }

    async fn delete(&self, id: &str) -> Result<bool> {
        let namespace = self.namespace.clone();
        let id = id.to_string();
        self.db
            .with_conn(move |conn| {
                let removed = conn
                    .execute(
                        "DELETE FROM vectors WHERE namespace = ?1 AND id = ?2",
                        params![namespace, id],
                    )
                    .map_err(|e| sqlite_err(format!("cannot delete vector '{id}'"), e))?;
                Ok(removed > 0)
            })
            .await
    }

    async fn get_all(&self, limit: usize) -> Result<Vec<VectorRecord>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let namespace = self.namespace.clone();
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
        self.db
            .with_conn(move |conn| {
                let mut stmt = conn
                    .prepare(
                        "SELECT id, text, embedding, dims, metadata_json
                         FROM vectors
                         WHERE namespace = ?1
                         ORDER BY rowid ASC
                         LIMIT ?2",
                    )
                    .map_err(|e| sqlite_err("cannot prepare vector get_all query", e))?;

                let rows = stmt
                    .query_map(params![namespace, limit_i64], |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            row.get::<_, String>(1)?,
                            row.get::<_, Vec<u8>>(2)?,
                            row.get::<_, i64>(3)?,
                            row.get::<_, String>(4)?,
                        ))
                    })
                    .map_err(|e| sqlite_err("cannot execute vector get_all query", e))?;

                let mut records = Vec::new();
                for row in rows {
                    let (id, text, blob, dims, metadata_json) =
                        row.map_err(|e| sqlite_err("cannot read vector row", e))?;
                    records.push(decode_record(id, text, blob, dims, metadata_json)?);
                }
                Ok(records)
            })
            .await
    }

    async fn clear(&self) -> Result<()> {
        let namespace = self.namespace.clone();
        self.db
            .with_conn(move |conn| {
                conn.execute(
                    "DELETE FROM vectors WHERE namespace = ?1",
                    params![namespace],
                )
                .map_err(|e| sqlite_err("cannot clear vectors", e))?;
                Ok(())
            })
            .await
    }

    async fn len(&self) -> Result<usize> {
        let namespace = self.namespace.clone();
        self.db
            .with_conn(move |conn| {
                let count: i64 = conn
                    .query_row(
                        "SELECT COUNT(*) FROM vectors WHERE namespace = ?1",
                        params![namespace],
                        |row| row.get(0),
                    )
                    .map_err(|e| sqlite_err("cannot count vectors", e))?;
                usize::try_from(count)
                    .map_err(|_| Error::Embedding(format!("invalid vector count {count}")))
            })
            .await
    }

    async fn is_empty(&self) -> Result<bool> {
        Ok(self.len().await? == 0)
    }
}
