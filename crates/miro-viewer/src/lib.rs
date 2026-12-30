//! Standalone offline viewer library used for showcase export and SDK embedding.
//!
//! Full embeddable C ABI (`sdk-c`) lands in Phase 3.

use std::path::{Path, PathBuf};

use miro_core::{ProjectConfig, Scene, StudioPreset};
use miro_io::load_model_sync;

pub const VIEWER_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Loaded showcase bundle ready to render in `miro-viewer`.
pub struct ShowcaseBundle {
    pub scene: Scene,
    pub config: ProjectConfig,
    pub env_preset: StudioPreset,
}

/// Locate and load `model.glb` + optional `config.json` from `dir` or from an explicit model path.
pub fn load_showcase(target: Option<&Path>) -> Result<ShowcaseBundle, String> {
    let model_path = resolve_model_path(target)
        .ok_or_else(|| "No model found. Pass a model path or place `model.glb` next to miro-viewer.".to_string())?;
    let scene = load_model_sync(&model_path).map_err(|e| e.to_string())?;

    let config_path = model_path
        .parent()
        .map(|d| d.join("config.json"))
        .filter(|p| p.is_file());
    let config = config_path
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str::<ProjectConfig>(&s).ok())
        .filter(|c| c.validate().is_ok())
        .unwrap_or_else(|| ProjectConfig {
            model_name: scene.name.clone(),
            ..ProjectConfig::default()
        });

    let env_preset = StudioPreset::ALL
        .into_iter()
        .find(|p| p.id() == config.environment_preset)
        .unwrap_or(StudioPreset::Softbox);

    Ok(ShowcaseBundle {
        scene,
        config,
        env_preset,
    })
}

fn resolve_model_path(target: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = target {
        if p.is_file() {
            return Some(p.to_path_buf());
        }
        if p.is_dir() {
            let candidate = p.join("model.glb");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("model.glb");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let cwd = PathBuf::from("model.glb");
    cwd.is_file().then_some(cwd)
}
