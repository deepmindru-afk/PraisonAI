//! Shared SQLite database handle, connection configuration, and schema migrations.

use std::fs::{DirBuilder, OpenOptions};
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use praisonai::{Error, Result};
use rusqlite::{Connection, TransactionBehavior};

use crate::checkpoint::SqliteCheckpointStore;
use crate::memory::SqliteMemoryAdapter;
use crate::session::SqliteSessionStore;
use crate::vector::SqliteVectorStore;

/// Current schema version stored in SQLite `PRAGMA user_version`.
const SCHEMA_VERSION: i32 = 1;

/// Default namespace for memory adapters and vector stores.
pub(crate) const DEFAULT_NAMESPACE: &str = "default";

const SCHEMA_V1_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    agent_name TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    message_count INTEGER NOT NULL,
    data_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_updated_at
    ON sessions(updated_at DESC);

CREATE TABLE IF NOT EXISTS checkpoints (
    run_id TEXT PRIMARY KEY,
    agent_name TEXT NOT NULL,
    status TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_short_term (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace TEXT NOT NULL,
    message_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_short_term_ns_id
    ON memory_short_term(namespace, id);

CREATE TABLE IF NOT EXISTS memory_long_term (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata_json TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_long_term_ns_id
    ON memory_long_term(namespace, id);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_long_term_fts USING fts5(
    content,
    content='memory_long_term',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS memory_long_term_ai
AFTER INSERT ON memory_long_term BEGIN
    INSERT INTO memory_long_term_fts(rowid, content)
    VALUES (new.id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS memory_long_term_ad
AFTER DELETE ON memory_long_term BEGIN
    INSERT INTO memory_long_term_fts(memory_long_term_fts, rowid, content)
    VALUES ('delete', old.id, old.content);
END;

CREATE TRIGGER IF NOT EXISTS memory_long_term_au
AFTER UPDATE ON memory_long_term BEGIN
    INSERT INTO memory_long_term_fts(memory_long_term_fts, rowid, content)
    VALUES ('delete', old.id, old.content);
    INSERT INTO memory_long_term_fts(rowid, content)
    VALUES (new.id, new.content);
END;

CREATE TABLE IF NOT EXISTS vectors (
    namespace TEXT NOT NULL,
    id TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL,
    norm REAL NOT NULL,
    dims INTEGER NOT NULL,
    metadata_json TEXT NOT NULL,
    PRIMARY KEY (namespace, id)
);
"#;

/// Shared, thread-safe handle to an embedded SQLite database.
///
/// One `SqliteDatabase` can be cloned cheaply and used to construct lightweight
/// views for sessions, checkpoints, memory, and vectors — all persisted inside
/// the same `.db` file.
#[derive(Clone)]
pub struct SqliteDatabase {
    conn: Arc<Mutex<Connection>>,
}

impl std::fmt::Debug for SqliteDatabase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteDatabase").finish_non_exhaustive()
    }
}

impl SqliteDatabase {
    /// Open or create a SQLite database at `path`.
    ///
    /// Parent directories are created automatically (`0700` on Unix) and newly
    /// created database files are initialized with owner-private permissions
    /// (`0600` on Unix). Configures WAL mode, `NORMAL` synchronization,
    /// `busy_timeout = 5000`, foreign keys, and runs idempotent schema
    /// migrations tracked by `PRAGMA user_version`.
    ///
    /// # Errors
    ///
    /// Returns an error if parent directories or the database file cannot be
    /// created or opened, if PRAGMA setup fails, or if the database has an
    /// unsupported newer schema version.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        ensure_private_parent_and_file(path)?;

        let mut conn = Connection::open(path).map_err(|e| {
            sqlite_err(format!("cannot open SQLite database {}", path.display()), e)
        })?;
        conn.execute_batch(
            "PRAGMA busy_timeout = 5000;
             PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;",
        )
        .map_err(|e| sqlite_err("cannot configure SQLite PRAGMAs", e))?;

        migrate(&mut conn)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Open an isolated in-memory SQLite database.
    ///
    /// Configures `busy_timeout = 5000`, foreign keys, and runs the same
    /// idempotent schema migration as [`open`](Self::open).
    ///
    /// # Errors
    ///
    /// Returns an error if the in-memory database cannot be initialized.
    pub fn open_in_memory() -> Result<Self> {
        let mut conn = Connection::open_in_memory()
            .map_err(|e| sqlite_err("cannot open in-memory SQLite database", e))?;
        conn.execute_batch(
            "PRAGMA busy_timeout = 5000;
             PRAGMA foreign_keys = ON;",
        )
        .map_err(|e| sqlite_err("cannot configure in-memory SQLite PRAGMAs", e))?;

        migrate(&mut conn)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Create a [`SqliteSessionStore`] backed by this database.
    pub fn session_store(&self) -> SqliteSessionStore {
        SqliteSessionStore::new(self.clone())
    }

    /// Create a [`SqliteCheckpointStore`] backed by this database.
    pub fn checkpoint_store(&self) -> SqliteCheckpointStore {
        SqliteCheckpointStore::new(self.clone())
    }

    /// Create a [`SqliteMemoryAdapter`] using the `"default"` namespace.
    pub fn memory_adapter(&self) -> SqliteMemoryAdapter {
        SqliteMemoryAdapter::new(self.clone())
    }

    /// Create a [`SqliteMemoryAdapter`] isolated to `namespace`.
    pub fn memory_adapter_for(&self, namespace: impl Into<String>) -> SqliteMemoryAdapter {
        SqliteMemoryAdapter::with_namespace(self.clone(), namespace)
    }

    /// Create a [`SqliteVectorStore`] using the `"default"` namespace.
    pub fn vector_store(&self) -> SqliteVectorStore {
        SqliteVectorStore::new(self.clone())
    }

    /// Create a [`SqliteVectorStore`] isolated to `namespace`.
    pub fn vector_store_for(&self, namespace: impl Into<String>) -> SqliteVectorStore {
        SqliteVectorStore::with_namespace(self.clone(), namespace)
    }

    /// Execute a synchronous closure with exclusive access to the underlying
    /// SQLite connection, offloading to Tokio's blocking pool when inside a
    /// Tokio runtime and running inline otherwise.
    ///
    /// The connection lock is never held across an `.await` boundary.
    pub(crate) async fn with_conn<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce(&mut Connection) -> Result<T> + Send + 'static,
        T: Send + 'static,
    {
        let conn = Arc::clone(&self.conn);
        run_blocking(move || {
            let mut guard = lock_conn(&conn);
            f(&mut guard)
        })
        .await
    }
}

/// Poison-safe lock helper for the shared SQLite connection.
pub(crate) fn lock_conn(conn: &Mutex<Connection>) -> MutexGuard<'_, Connection> {
    conn.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Run a blocking closure on Tokio's blocking thread pool when a Tokio runtime
/// is active, or inline when invoked under another executor (e.g.
/// `futures::executor::block_on`).
pub(crate) async fn run_blocking<F, T>(f: F) -> Result<T>
where
    F: FnOnce() -> Result<T> + Send + 'static,
    T: Send + 'static,
{
    if tokio::runtime::Handle::try_current().is_ok() {
        tokio::task::spawn_blocking(f)
            .await
            .map_err(|e| Error::memory(format!("SQLite blocking task failed: {e}")))?
    } else {
        f()
    }
}

/// Map a `rusqlite::Error` into `praisonai::Error::Memory` with context.
pub(crate) fn sqlite_err(context: impl std::fmt::Display, err: rusqlite::Error) -> Error {
    Error::memory(format!("{context}: {err}"))
}

/// Ensure parent directories exist (`0700` on Unix) and pre-create any missing
/// database file with owner-private permissions (`0600` on Unix) before SQLite
/// opens it.
fn ensure_private_parent_and_file(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let mut dir_builder = DirBuilder::new();
            dir_builder.recursive(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                dir_builder.mode(0o700);
            }
            dir_builder.create(parent).map_err(|e| {
                Error::from(e).with_context(format!(
                    "cannot create SQLite parent directory {}",
                    parent.display()
                ))
            })?;
        }
    }

    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }

    match options.open(path) {
        Ok(_file) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(e) => Err(Error::from(e)
            .with_context(format!("cannot create SQLite file {}", path.display()))),
    }
}

/// Run idempotent schema migrations guarded by `PRAGMA user_version`.
fn migrate(conn: &mut Connection) -> Result<()> {
    let current = read_user_version(conn)?;
    if current > SCHEMA_VERSION {
        return Err(Error::config(format!(
            "SQLite schema version {current} is newer than supported version {SCHEMA_VERSION}"
        )));
    }
    if current == SCHEMA_VERSION {
        return Ok(());
    }

    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|e| sqlite_err("cannot begin SQLite migration transaction", e))?;

    let locked_version: i32 = tx
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .map_err(|e| sqlite_err("cannot read SQLite user_version", e))?;

    if locked_version > SCHEMA_VERSION {
        return Err(Error::config(format!(
            "SQLite schema version {locked_version} is newer than supported version {SCHEMA_VERSION}"
        )));
    }

    if locked_version < 1 {
        tx.execute_batch(SCHEMA_V1_SQL)
            .map_err(|e| sqlite_err("cannot apply SQLite schema v1", e))?;
        tx.execute_batch("PRAGMA user_version = 1;")
            .map_err(|e| sqlite_err("cannot update SQLite user_version", e))?;
    }

    tx.commit()
        .map_err(|e| sqlite_err("cannot commit SQLite migration transaction", e))?;
    Ok(())
}

fn read_user_version(conn: &Connection) -> Result<i32> {
    conn.query_row("PRAGMA user_version", [], |row| row.get(0))
        .map_err(|e| sqlite_err("cannot read SQLite user_version", e))
}
