//! SQLite-backed [`MemoryAdapter`] with transactional turns and FTS5 long-term search.

use std::collections::HashSet;

use praisonai::{async_trait, Error, MemoryAdapter, Message, Result};
use rusqlite::{params, TransactionBehavior};

use crate::db::{sqlite_err, SqliteDatabase, DEFAULT_NAMESPACE};

/// Persistent [`MemoryAdapter`] backed by a [`SqliteDatabase`].
///
/// Supports both short-term conversation history (with atomic transactional
/// [`store_turn`](MemoryAdapter::store_turn)) and FTS5 BM25-ranked long-term
/// memory, strictly isolated by `namespace`.
#[derive(Clone, Debug)]
pub struct SqliteMemoryAdapter {
    db: SqliteDatabase,
    namespace: String,
}

impl SqliteMemoryAdapter {
    /// Create a memory adapter in the `"default"` namespace.
    pub fn new(db: SqliteDatabase) -> Self {
        Self::with_namespace(db, DEFAULT_NAMESPACE)
    }

    /// Create a memory adapter scoped to `namespace`.
    pub fn with_namespace(db: SqliteDatabase, namespace: impl Into<String>) -> Self {
        Self {
            db,
            namespace: namespace.into(),
        }
    }

    /// Namespace isolating this adapter's short-term and long-term entries.
    pub fn namespace(&self) -> &str {
        &self.namespace
    }
}

/// Tokenize `query` into safe, double-quoted FTS5 terms combined with `OR` so
/// arbitrary punctuation or reserved operators (`AND`, `OR`, `NOT`, `NEAR`,
/// `:`, `*`, `"`, parentheses) can never produce an FTS5 syntax error.
fn build_fts5_query(query: &str) -> Option<String> {
    let mut seen = HashSet::new();
    let mut terms = Vec::new();
    for raw in query.split(|c: char| !c.is_alphanumeric()) {
        if raw.is_empty() {
            continue;
        }
        let key = raw.to_lowercase();
        if seen.insert(key) {
            let escaped = raw.replace('"', "\"\"");
            terms.push(format!("\"{escaped}\""));
        }
    }
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" OR "))
    }
}

/// Escape `%`, `_`, and `\` for a `LIKE ? ESCAPE '\'` substring pattern.
fn build_like_pattern(query: &str) -> String {
    let mut escaped = String::with_capacity(query.len() + 2);
    escaped.push('%');
    for ch in query.chars() {
        if matches!(ch, '\\' | '%' | '_') {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    escaped.push('%');
    escaped
}

/// Relevance score for short-term message search.
///
/// Exact case-insensitive phrase matches outrank partial token matches.
fn score_short_term(content: &str, query_lower: &str, tokens: &[String]) -> usize {
    let content_lower = content.to_lowercase();
    let exact = content_lower.contains(query_lower);
    let token_hits = tokens
        .iter()
        .filter(|tok| content_lower.contains(tok.as_str()))
        .count();
    if exact {
        1_000_000_usize.saturating_add(token_hits)
    } else {
        token_hits
    }
}

#[async_trait]
impl MemoryAdapter for SqliteMemoryAdapter {
    async fn store_short_term(&self, message: Message) -> Result<()> {
        let message_json = serde_json::to_string(&message)?;
        let namespace = self.namespace.clone();
        self.db
            .with_conn(move |conn| {
                conn.execute(
                    "INSERT INTO memory_short_term (namespace, message_json) VALUES (?1, ?2)",
                    params![namespace, message_json],
                )
                .map_err(|e| sqlite_err("cannot store short-term memory message", e))?;
                Ok(())
            })
            .await
    }

    async fn store_turn(&self, messages: Vec<Message>) -> Result<()> {
        if messages.is_empty() {
            return Ok(());
        }
        let serialized: Vec<String> = messages
            .iter()
            .map(serde_json::to_string)
            .collect::<std::result::Result<_, _>>()?;
        let namespace = self.namespace.clone();

        self.db
            .with_conn(move |conn| {
                let tx = conn
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .map_err(|e| sqlite_err("cannot begin short-term memory turn transaction", e))?;
                {
                    let mut stmt = tx
                        .prepare(
                            "INSERT INTO memory_short_term (namespace, message_json) VALUES (?1, ?2)",
                        )
                        .map_err(|e| sqlite_err("cannot prepare short-term memory insert", e))?;
                    for message_json in &serialized {
                        stmt.execute(params![namespace, message_json])
                            .map_err(|e| sqlite_err("cannot insert short-term memory message", e))?;
                    }
                }
                tx.commit()
                    .map_err(|e| sqlite_err("cannot commit short-term memory turn transaction", e))?;
                Ok(())
            })
            .await
    }

    async fn search_short_term(&self, query: &str, limit: usize) -> Result<Vec<Message>> {
        if limit == 0 || query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let query_lower = query.trim().to_lowercase();
        let mut seen = HashSet::new();
        let tokens: Vec<String> = query_lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .filter(|t| seen.insert((*t).to_string()))
            .map(str::to_string)
            .collect();

        let messages = self.get_short_term().await?;
        let mut scored: Vec<(usize, usize, Message)> = messages
            .into_iter()
            .enumerate()
            .filter_map(|(idx, msg)| {
                let score = score_short_term(&msg.content, &query_lower, &tokens);
                (score > 0).then_some((score, idx, msg))
            })
            .collect();

        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored.truncate(limit);
        Ok(scored.into_iter().map(|(_, _, msg)| msg).collect())
    }

    async fn get_short_term(&self) -> Result<Vec<Message>> {
        let namespace = self.namespace.clone();
        self.db
            .with_conn(move |conn| {
                let mut stmt = conn
                    .prepare(
                        "SELECT message_json FROM memory_short_term
                         WHERE namespace = ?1
                         ORDER BY id ASC",
                    )
                    .map_err(|e| sqlite_err("cannot prepare short-term memory query", e))?;

                let rows = stmt
                    .query_map(params![namespace], |row| row.get::<_, String>(0))
                    .map_err(|e| sqlite_err("cannot query short-term memory", e))?;

                let mut messages = Vec::new();
                for row in rows {
                    let json = row.map_err(|e| sqlite_err("cannot read short-term memory row", e))?;
                    let msg: Message = serde_json::from_str(&json).map_err(|e| {
                        Error::from(e).with_context("corrupted short-term memory message")
                    })?;
                    messages.push(msg);
                }
                Ok(messages)
            })
            .await
    }

    async fn clear_short_term(&self) -> Result<()> {
        let namespace = self.namespace.clone();
        self.db
            .with_conn(move |conn| {
                conn.execute(
                    "DELETE FROM memory_short_term WHERE namespace = ?1",
                    params![namespace],
                )
                .map_err(|e| sqlite_err("cannot clear short-term memory", e))?;
                Ok(())
            })
            .await
    }

    async fn store_long_term(
        &self,
        text: &str,
        metadata: Option<serde_json::Value>,
    ) -> Result<()> {
        let namespace = self.namespace.clone();
        let content = text.to_string();
        let metadata_json = metadata.map(|v| serde_json::to_string(&v)).transpose()?;
        let created_at = chrono::Utc::now().to_rfc3339();

        self.db
            .with_conn(move |conn| {
                conn.execute(
                    "INSERT INTO memory_long_term (namespace, content, metadata_json, created_at)
                     VALUES (?1, ?2, ?3, ?4)",
                    params![namespace, content, metadata_json, created_at],
                )
                .map_err(|e| sqlite_err("cannot store long-term memory entry", e))?;
                Ok(())
            })
            .await
    }

    async fn search_long_term(&self, query: &str, limit: usize) -> Result<Vec<String>> {
        if limit == 0 || query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let namespace = self.namespace.clone();
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
        let fts_query = build_fts5_query(query);
        let raw_trimmed = query.trim().to_string();

        self.db
            .with_conn(move |conn| {
                if let Some(fts) = fts_query {
                    let mut stmt = conn
                        .prepare(
                            "SELECT m.content
                             FROM memory_long_term_fts
                             JOIN memory_long_term AS m ON m.id = memory_long_term_fts.rowid
                             WHERE memory_long_term_fts MATCH ?1
                               AND m.namespace = ?2
                             ORDER BY bm25(memory_long_term_fts) ASC, m.id DESC
                             LIMIT ?3",
                        )
                        .map_err(|e| sqlite_err("cannot prepare long-term FTS5 query", e))?;

                    let rows = stmt
                        .query_map(params![fts, namespace, limit_i64], |row| {
                            row.get::<_, String>(0)
                        })
                        .map_err(|e| sqlite_err("cannot execute long-term FTS5 search", e))?;

                    let mut results = Vec::new();
                    for row in rows {
                        results.push(
                            row.map_err(|e| sqlite_err("cannot read long-term FTS5 row", e))?,
                        );
                    }
                    Ok(results)
                } else {
                    let sanitized = raw_trimmed.replace('\0', "");
                    if sanitized.trim().is_empty() {
                        return Ok(Vec::new());
                    }
                    let pattern = build_like_pattern(&sanitized);
                    let mut stmt = conn
                        .prepare(
                            "SELECT content
                             FROM memory_long_term
                             WHERE namespace = ?1
                               AND content LIKE ?2 ESCAPE '\\'
                             ORDER BY id DESC
                             LIMIT ?3",
                        )
                        .map_err(|e| sqlite_err("cannot prepare long-term LIKE query", e))?;

                    let rows = stmt
                        .query_map(params![namespace, pattern, limit_i64], |row| {
                            row.get::<_, String>(0)
                        })
                        .map_err(|e| sqlite_err("cannot execute long-term LIKE search", e))?;

                    let mut results = Vec::new();
                    for row in rows {
                        results.push(
                            row.map_err(|e| sqlite_err("cannot read long-term LIKE row", e))?,
                        );
                    }
                    Ok(results)
                }
            })
            .await
    }
}
