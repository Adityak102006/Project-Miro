//! Batch queue, scheduler, headless render pipeline, and persistence.
//!
//! Full multi-stage pipeline and SQLite resume logic land in Phase 2.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum BatchError {
    #[error("batch error: {0}")]
    Message(String),
}
