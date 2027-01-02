//! SQLite-backed [`CheckpointStore`] implementation.

use praisonai::{async_trait, CheckpointStatus, CheckpointStore, Error, Result, RunCheckpoint};
use rusqlite::{params, OptionalExtension};

use crate::db::{sqlite_err, SqliteDatabase};

/// Persistent [`CheckpointStore`] backed by a [`SqliteDatabase`].
///
/// Stores durable run checkpoints atomically for crash recovery with
/// [`praisonai::Agent::resume_run`].
#[derive(Clone, Debug)]
pub struct SqliteCheckpointStore {
    db: SqliteDatabase,
}

impl SqliteCheckpointStore {
    /// Create a new SQLite checkpoint store backed by `db`.
    pub fn new(db: SqliteDatabase) -> Self {
        Self { db }
    }
}

fn validate_run_id(run_id: &str) -> Result<()> {
    if run_id.trim().is_empty() {
        return Err(Error::config("run_id must not be empty"));
    }
    Ok(())
}

fn status_label(status: CheckpointStatus) -> String {
    match status {
        CheckpointStatus::InProgress => "in_progress".to_string(),
        CheckpointStatus::Completed => "completed".to_string(),
        CheckpointStatus::Failed => "failed".to_string(),
        other => serde_json::to_value(other)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_else(|| "unknown".to_string()),
    }
}

#[async_trait]
impl CheckpointStore for SqliteCheckpointStore {
    async fn save(&self, checkpoint: &RunCheckpoint) -> Result<()> {
        validate_run_id(&checkpoint.run_id)?;
        let run_id = checkpoint.run_id.clone();
        let agent_name = checkpoint.agent_name.clone();
        let status = status_label(checkpoint.status);
        let updated_at = checkpoint.updated_at.clone();
        let payload_json = serde_json::to_string(checkpoint)?;

        self.db
            .with_conn(move |conn| {
                conn.execute(
                    "INSERT INTO checkpoints (run_id, agent_name, status, updated_at, payload_json)
                     VALUES (?1, ?2, ?3, ?4, ?5)
                     ON CONFLICT(run_id) DO UPDATE SET
                         agent_name = excluded.agent_name,
                         status = excluded.status,
                         updated_at = excluded.updated_at,
                         payload_json = excluded.payload_json",
                    params![run_id, agent_name, status, updated_at, payload_json],
                )
                .map_err(|e| sqlite_err(format!("cannot save checkpoint '{run_id}'"), e))?;
                Ok(())
            })
            .await
    }

    async fn load(&self, run_id: &str) -> Result<Option<RunCheckpoint>> {
        validate_run_id(run_id)?;
        let run_id = run_id.to_string();
        self.db
            .with_conn(move |conn| {
                let row: Option<String> = conn
                    .query_row(
                        "SELECT payload_json FROM checkpoints WHERE run_id = ?1",
                        params![run_id],
                        |row| row.get(0),
                    )
                    .optional()
                    .map_err(|e| sqlite_err(format!("cannot load checkpoint '{run_id}'"), e))?;

                match row {
                    Some(payload_json) => {
                        let checkpoint: RunCheckpoint =
                            serde_json::from_str(&payload_json).map_err(|e| {
                                Error::from(e).with_context(format!(
                                    "corrupted checkpoint payload for '{run_id}'"
                                ))
                            })?;
                        if checkpoint.run_id != run_id {
                            return Err(Error::config(format!(
                                "checkpoint row belongs to run '{}', not '{run_id}'",
                                checkpoint.run_id
                            )));
                        }
                        Ok(Some(checkpoint))
                    }
                    None => Ok(None),
                }
            })
            .await
    }

    async fn delete(&self, run_id: &str) -> Result<()> {
        validate_run_id(run_id)?;
        let run_id = run_id.to_string();
        self.db
            .with_conn(move |conn| {
                conn.execute("DELETE FROM checkpoints WHERE run_id = ?1", params![run_id])
                    .map_err(|e| sqlite_err(format!("cannot delete checkpoint '{run_id}'"), e))?;
                Ok(())
            })
            .await
    }
}
