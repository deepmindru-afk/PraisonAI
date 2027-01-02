//! SQLite storage backend for PraisonAI.
//!
//! This companion crate implements PraisonAI's persistence traits on top of a
//! single embedded SQLite database ([`SqliteDatabase`]):
//!
//! - [`SqliteSessionStore`] — [`praisonai::SessionStore`]
//! - [`SqliteCheckpointStore`] — [`praisonai::CheckpointStore`]
//! - [`SqliteMemoryAdapter`] — [`praisonai::MemoryAdapter`] (short-term + FTS5 long-term)
//! - [`SqliteVectorStore`] — [`praisonai::VectorStoreProtocol`]
//!
//! # Quickstart
//!
//! ```rust,no_run
//! use praisonai::{Agent, Memory, MemoryConfig};
//! use praisonai_sqlite::SqliteDatabase;
//!
//! # async fn demo() -> praisonai::Result<()> {
//! let db = SqliteDatabase::open("agent_state.db")?;
//! let memory = Memory::new(
//!     db.memory_adapter_for("assistant"),
//!     MemoryConfig::new().with_long_term(),
//! );
//!
//! let agent = Agent::new()
//!     .name("assistant")
//!     .instructions("You are a helpful assistant.")
//!     .session_id("session-1")
//!     .session_store(db.session_store())
//!     .checkpoint_store(db.checkpoint_store())
//!     .with_memory(memory)
//!     .build()?;
//!
//! let _reply = agent.chat("Hello!").await?;
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]

pub mod checkpoint;
pub mod db;
pub mod memory;
pub mod session;
pub mod vector;

pub use checkpoint::SqliteCheckpointStore;
pub use db::SqliteDatabase;
pub use memory::SqliteMemoryAdapter;
pub use session::SqliteSessionStore;
pub use vector::SqliteVectorStore;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctests {}
