//! SQLite-backed [`SessionStore`] implementation.

use praisonai::{async_trait, Error, Result, SessionData, SessionInfo, SessionStore};
use rusqlite::{params, OptionalExtension, TransactionBehavior};

use crate::db::{sqlite_err, SqliteDatabase};

/// Persistent [`SessionStore`] backed by a [`SqliteDatabase`].
///
/// Updates run inside `BEGIN IMMEDIATE` transactions so concurrent writers
/// across threads or processes never lose messages.
#[derive(Clone, Debug)]
pub struct SqliteSessionStore {
    db: SqliteDatabase,
    max_messages: Option<usize>,
}

impl SqliteSessionStore {
    /// Create a new SQLite session store backed by `db`.
    pub fn new(db: SqliteDatabase) -> Self {
        Self {
            db,
            max_messages: None,
        }
    }

    /// Cap the number of stored messages per session, trimming older turns
    /// via [`SessionData::keep_newest`] without splitting tool exchanges.
    pub fn with_max_messages(mut self, max: usize) -> Self {
        self.max_messages = Some(max);
        self
    }
}

fn validate_session_id(session_id: &str) -> Result<()> {
    if session_id.trim().is_empty() {
        return Err(Error::config("session id must not be empty"));
    }
    Ok(())
}

fn parse_session(session_id: &str, data_json: &str) -> Result<SessionData> {
    let mut data: SessionData = serde_json::from_str(data_json).map_err(|e| {
        Error::from(e).with_context(format!("corrupted session data for '{session_id}'"))
    })?;
    if data.session_id.is_empty() {
        data.session_id = session_id.to_string();
    }
    Ok(data)
}

fn upsert_session(
    conn: &rusqlite::Connection,
    session: &SessionData,
    data_json: &str,
) -> Result<()> {
    let message_count = i64::try_from(session.messages.len()).unwrap_or(i64::MAX);
    conn.execute(
        "INSERT INTO sessions (session_id, agent_name, created_at, updated_at, message_count, data_json)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT(session_id) DO UPDATE SET
             agent_name = excluded.agent_name,
             created_at = excluded.created_at,
             updated_at = excluded.updated_at,
             message_count = excluded.message_count,
             data_json = excluded.data_json",
        params![
            session.session_id,
            session.agent_name,
            session.created_at,
            session.updated_at,
            message_count,
            data_json,
        ],
    )
    .map_err(|e| sqlite_err(format!("cannot save session '{}'", session.session_id), e))?;
    Ok(())
}

#[async_trait]
impl SessionStore for SqliteSessionStore {
    async fn load(&self, session_id: &str) -> Result<SessionData> {
        validate_session_id(session_id)?;
        let session_id = session_id.to_string();
        self.db
            .with_conn(move |conn| {
                let row: Option<String> = conn
                    .query_row(
                        "SELECT data_json FROM sessions WHERE session_id = ?1",
                        params![session_id],
                        |row| row.get(0),
                    )
                    .optional()
                    .map_err(|e| sqlite_err(format!("cannot load session '{session_id}'"), e))?;

                match row {
                    Some(data_json) => parse_session(&session_id, &data_json),
                    None => Ok(SessionData::new(&session_id)),
                }
            })
            .await
    }

    async fn save(&self, session: &SessionData) -> Result<()> {
        validate_session_id(&session.session_id)?;
        let mut session = session.clone();
        if let Some(max) = self.max_messages {
            session.keep_newest(max);
        }
        let data_json = serde_json::to_string(&session)?;
        self.db
            .with_conn(move |conn| upsert_session(conn, &session, &data_json))
            .await
    }

    async fn exists(&self, session_id: &str) -> bool {
        if session_id.trim().is_empty() {
            return false;
        }
        let id = session_id.to_string();
        let result = self
            .db
            .with_conn(move |conn| {
                let found: Option<i64> = conn
                    .query_row(
                        "SELECT 1 FROM sessions WHERE session_id = ?1 LIMIT 1",
                        params![id],
                        |row| row.get(0),
                    )
                    .optional()
                    .map_err(|e| sqlite_err(format!("cannot check session '{id}'"), e))?;
                Ok(found.is_some())
            })
            .await;

        match result {
            Ok(exists) => exists,
            Err(err) => {
                tracing::warn!(session_id = %session_id, error = %err, "failed to check session existence");
                false
            }
        }
    }

    async fn delete(&self, session_id: &str) -> Result<()> {
        validate_session_id(session_id)?;
        let session_id = session_id.to_string();
        self.db
            .with_conn(move |conn| {
                conn.execute(
                    "DELETE FROM sessions WHERE session_id = ?1",
                    params![session_id],
                )
                .map_err(|e| sqlite_err(format!("cannot delete session '{session_id}'"), e))?;
                Ok(())
            })
            .await
    }

    async fn list(&self, limit: usize) -> Result<Vec<SessionInfo>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
        self.db
            .with_conn(move |conn| {
                let mut stmt = conn
                    .prepare(
                        "SELECT session_id, agent_name, created_at, updated_at, message_count
                         FROM sessions
                         ORDER BY updated_at DESC, session_id ASC
                         LIMIT ?1",
                    )
                    .map_err(|e| sqlite_err("cannot prepare session list query", e))?;

                let rows = stmt
                    .query_map(params![limit_i64], |row| {
                        let count: i64 = row.get(4)?;
                        Ok(SessionInfo {
                            session_id: row.get(0)?,
                            agent_name: row.get(1)?,
                            created_at: row.get(2)?,
                            updated_at: row.get(3)?,
                            message_count: usize::try_from(count).unwrap_or(0),
                        })
                    })
                    .map_err(|e| sqlite_err("cannot query session list", e))?;

                let mut sessions = Vec::new();
                for row in rows {
                    sessions.push(row.map_err(|e| sqlite_err("cannot read session row", e))?);
                }
                Ok(sessions)
            })
            .await
    }

    async fn update(
        &self,
        session_id: &str,
        change: Box<dyn FnOnce(&mut SessionData) + Send>,
    ) -> Result<SessionData> {
        validate_session_id(session_id)?;
        let session_id = session_id.to_string();
        let max_messages = self.max_messages;
        self.db
            .with_conn(move |conn| {
                let tx = conn
                    .transaction_with_behavior(TransactionBehavior::Immediate)
                    .map_err(|e| {
                        sqlite_err(format!("cannot begin update transaction for '{session_id}'"), e)
                    })?;

                let existing: Option<String> = tx
                    .query_row(
                        "SELECT data_json FROM sessions WHERE session_id = ?1",
                        params![session_id],
                        |row| row.get(0),
                    )
                    .optional()
                    .map_err(|e| sqlite_err(format!("cannot load session '{session_id}'"), e))?;

                let mut session = match existing {
                    Some(data_json) => parse_session(&session_id, &data_json)?,
                    None => SessionData::new(&session_id),
                };

                change(&mut session);
                session.session_id = session_id.clone();
                if let Some(max) = max_messages {
                    session.keep_newest(max);
                }

                let data_json = serde_json::to_string(&session)?;
                upsert_session(&tx, &session, &data_json)?;

                tx.commit().map_err(|e| {
                    sqlite_err(
                        format!("cannot commit update transaction for '{session_id}'"),
                        e,
                    )
                })?;
                Ok(session)
            })
            .await
    }
}
