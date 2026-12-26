//! Model loaders, scene normalization, and exporters.

pub mod export;
pub mod loaders;
pub mod normalize;
pub mod ply;

pub use export::{export_glb, export_showcase_folder};
pub use loaders::{LoadEvent, load_model, load_model_sync, spawn_load_worker};
pub use normalize::{detect_mesh_role, normalize_scene};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum IoError {
    #[error("unsupported file format: {0}")]
    UnsupportedFormat(String),
    #[error("failed to read {path}: {message}")]
    Read { path: String, message: String },
    #[error("failed to parse {path}: {message}")]
    Parse { path: String, message: String },
    #[error("failed to write {path}: {message}")]
    Write { path: String, message: String },
    #[error("import cancelled")]
    Cancelled,
}
