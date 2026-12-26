//! Standalone embeddable viewer library used for showcase export and SDK embedding.
//!
//! The public API (`load_model`, `set_material`, `set_variant`, `set_environment`,
//! `take_screenshot`) lands in Phase 3; showcase export lands in Phase 1 Step 5.

pub const VIEWER_VERSION: &str = env!("CARGO_PKG_VERSION");
