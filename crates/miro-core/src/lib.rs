//! Shared domain types for Miro.
//!
//! Deliberately free of GPU, windowing, and filesystem-heavy dependencies so
//! every crate and unit test builds fast.

pub mod camera;
pub mod pick;
pub mod presets;

pub use camera::CameraState;
pub use pick::{PickHit, pick_scene, ray_from_viewport};
pub use presets::{
    default_gem_presets, default_metal_presets, effective_roughness, find_default_preset,
    find_preset,
};

use glam::Vec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Current version of the saved project configuration JSON schema.
pub const CONFIG_SCHEMA_VERSION: u32 = 1;

/// Default total runtime cache budget (5 GiB), user-adjustable in settings.
pub const DEFAULT_CACHE_BUDGET_BYTES: u64 = 5 * 1024 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("unsupported config schema version {found} (expected {expected})")]
    UnsupportedSchemaVersion { found: u32, expected: u32 },
}

/// Role assigned to a mesh in the scene tree (auto-detected or user-overridden).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MeshRole {
    Metal,
    Gem,
    #[default]
    Other,
}

impl MeshRole {
    pub fn label(self) -> &'static str {
        match self {
            Self::Metal => "Metal",
            Self::Gem => "Gem",
            Self::Other => "Other",
        }
    }
}

/// High-level material category for data-driven presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialKind {
    Metal,
    Gem,
    Standard,
}

/// Surface finish options for metal presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MetalFinish {
    #[default]
    Polished,
    Matte,
    Brushed,
    Hammered,
}

impl MetalFinish {
    pub const ALL: [Self; 4] = [Self::Polished, Self::Matte, Self::Brushed, Self::Hammered];

    pub fn label(self) -> &'static str {
        match self {
            Self::Polished => "Polished",
            Self::Matte => "Matte",
            Self::Brushed => "Brushed",
            Self::Hammered => "Hammered",
        }
    }
}

/// Viewport rendering quality tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum QualityLevel {
    Low,
    Medium,
    #[default]
    High,
    Ultra,
}

impl QualityLevel {
    pub const ALL: [Self; 4] = [Self::Low, Self::Medium, Self::High, Self::Ultra];

    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
        }
    }

    pub fn resolution_scale(self) -> f32 {
        match self {
            Self::Low => 0.75,
            Self::Medium | Self::High => 1.0,
            Self::Ultra => 1.25,
        }
    }

    pub fn msaa_samples(self) -> u32 {
        match self {
            // WebGPU guarantees [1, 4] MSAA for Rgba16Float without adapter-specific features.
            Self::Low | Self::Medium => 1,
            Self::High | Self::Ultra => 4,
        }
    }

    pub fn max_accumulation_samples(self) -> u32 {
        match self {
            Self::Low => 1,
            Self::Medium => 8,
            Self::High => 24,
            Self::Ultra => 48,
        }
    }

    pub fn high_quality_gem(self) -> bool {
        !matches!(self, Self::Low)
    }
}

/// Built-in procedural studio HDRI lighting preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StudioPreset {
    #[default]
    Softbox,
    JewelryStore,
    Outdoor,
    DarkLuxury,
}

impl StudioPreset {
    pub const ALL: [Self; 4] = [
        Self::Softbox,
        Self::JewelryStore,
        Self::Outdoor,
        Self::DarkLuxury,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Softbox => "softbox",
            Self::JewelryStore => "jewelry_store",
            Self::Outdoor => "outdoor",
            Self::DarkLuxury => "dark_luxury",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Softbox => "Softbox",
            Self::JewelryStore => "Jewelry store",
            Self::Outdoor => "Outdoor",
            Self::DarkLuxury => "Dark luxury",
        }
    }
}

/// Application theme preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ThemeMode {
    #[default]
    Dark,
    Light,
}

/// Data-driven material preset loaded from JSON/TOML.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialPreset {
    pub id: String,
    pub name: String,
    pub kind: MaterialKind,
    /// Linear RGB base color / absorption tint.
    pub color: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    /// Index of refraction (relevant for gems; e.g. diamond ~2.42).
    pub ior: f32,
    /// Per-channel dispersion factor (relevant for gems).
    pub dispersion: f32,
    #[serde(default)]
    pub finish: MetalFinish,
    /// Density in g/cm^3 used for weight estimation.
    pub density_g_cm3: Option<f32>,
}

impl MaterialPreset {
    /// Linearly interpolate visual material parameters for short variant transitions.
    pub fn lerp_visual(&self, target: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let lerp = |a: f32, b: f32| a + (b - a) * t;
        Self {
            id: target.id.clone(),
            name: target.name.clone(),
            kind: target.kind,
            color: [
                lerp(self.color[0], target.color[0]),
                lerp(self.color[1], target.color[1]),
                lerp(self.color[2], target.color[2]),
            ],
            roughness: lerp(self.roughness, target.roughness),
            metallic: lerp(self.metallic, target.metallic),
            ior: lerp(self.ior, target.ior),
            dispersion: lerp(self.dispersion, target.dispersion),
            finish: target.finish,
            density_g_cm3: target.density_g_cm3,
        }
    }
}

/// Versioned per-model configuration persisted as JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectConfig {
    pub schema_version: u32,
    pub model_name: String,
    pub active_variant: Option<String>,
    pub environment_preset: String,
    pub environment_rotation_deg: f32,
    pub environment_intensity: f32,
    pub show_environment_background: bool,
    pub meshes: Vec<MeshAssignment>,
    pub variants: Vec<Variant>,
}

impl Default for ProjectConfig {
    fn default() -> Self {
        Self {
            schema_version: CONFIG_SCHEMA_VERSION,
            model_name: String::new(),
            active_variant: None,
            environment_preset: "softbox".to_string(),
            environment_rotation_deg: 0.0,
            environment_intensity: 1.0,
            show_environment_background: false,
            meshes: Vec::new(),
            variants: Vec::new(),
        }
    }
}

impl ProjectConfig {
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.schema_version != CONFIG_SCHEMA_VERSION {
            return Err(CoreError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: CONFIG_SCHEMA_VERSION,
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshAssignment {
    pub mesh_id: String,
    pub role: MeshRole,
    pub material_preset_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Variant {
    pub name: String,
    pub assignments: Vec<MeshAssignment>,
}

/// Local review comment pinned to a 3D surface point with its saved camera pose.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Annotation {
    pub id: u64,
    pub mesh_id: String,
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub camera_yaw: f32,
    pub camera_pitch: f32,
    pub camera_distance: f32,
    pub camera_target: [f32; 3],
    pub author: String,
    pub timestamp: u64,
    pub text: String,
}

/// Interleaved CPU mesh vertex (units in millimeters).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

/// CPU-side triangle mesh belonging to a scene node.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshData {
    pub id: String,
    pub name: String,
    pub role: MeshRole,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    /// Approximate enclosed volume in mm^3 for weight estimation.
    pub volume_mm3: f32,
}

impl MeshData {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Normalized scene in millimeters with Y-up convention resting on Y = 0.
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    pub name: String,
    pub meshes: Vec<MeshData>,
    pub bounds_mm: BoundsMm,
}

impl Scene {
    pub fn from_meshes(name: impl Into<String>, meshes: Vec<MeshData>) -> Self {
        let bounds_mm = compute_bounds(&meshes);
        Self {
            name: name.into(),
            meshes,
            bounds_mm,
        }
    }

    pub fn triangle_count(&self) -> usize {
        self.meshes.iter().map(MeshData::triangle_count).sum()
    }
}

/// Axis-aligned bounding box in millimeters (normalized scene units).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundsMm {
    pub min: Vec3,
    pub max: Vec3,
}

impl BoundsMm {
    pub fn size(&self) -> Vec3 {
        self.max - self.min
    }

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }
}

pub fn compute_bounds(meshes: &[MeshData]) -> BoundsMm {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    let mut any = false;
    for mesh in meshes {
        for v in &mesh.vertices {
            let p = Vec3::from_array(v.position);
            min = min.min(p);
            max = max.max(p);
            any = true;
        }
    }
    if any {
        BoundsMm { min, max }
    } else {
        BoundsMm {
            min: Vec3::ZERO,
            max: Vec3::ZERO,
        }
    }
}

/// Simple bounded undo/redo history stack.
#[derive(Debug, Clone)]
pub struct UndoStack<T> {
    undo: Vec<T>,
    redo: Vec<T>,
    limit: usize,
}

impl<T: Clone + PartialEq> UndoStack<T> {
    pub fn new(limit: usize) -> Self {
        Self {
            undo: Vec::new(),
            redo: Vec::new(),
            limit: limit.max(1),
        }
    }

    pub fn push(&mut self, snapshot: T) {
        if self.undo.last() == Some(&snapshot) {
            return;
        }
        if self.undo.len() >= self.limit {
            self.undo.remove(0);
        }
        self.undo.push(snapshot);
        self.redo.clear();
    }

    pub fn undo(&mut self, current: T) -> Option<T> {
        let prev = self.undo.pop()?;
        self.redo.push(current);
        Some(prev)
    }

    pub fn redo(&mut self, current: T) -> Option<T> {
        let next = self.redo.pop()?;
        self.undo.push(current);
        Some(next)
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_config_round_trips_json_and_validates_schema() {
        let cfg = ProjectConfig {
            model_name: "Solitaire sample".into(),
            meshes: vec![MeshAssignment {
                mesh_id: "shank".into(),
                role: MeshRole::Metal,
                material_preset_id: "yellow_gold_18k".into(),
            }],
            ..ProjectConfig::default()
        };
        let json = serde_json::to_string(&cfg).expect("serialize");
        let back: ProjectConfig = serde_json::from_str(&json).expect("deserialize");
        back.validate().expect("valid schema");
        assert_eq!(cfg, back);

        let mut bad = back;
        bad.schema_version = CONFIG_SCHEMA_VERSION + 9;
        assert!(matches!(
            bad.validate(),
            Err(CoreError::UnsupportedSchemaVersion { .. })
        ));
    }

    #[test]
    fn undo_stack_handles_push_undo_redo() {
        let mut stack = UndoStack::new(4);
        stack.push(1);
        stack.push(2);
        assert_eq!(stack.undo(3), Some(2));
        assert_eq!(stack.redo(2), Some(3));
        assert_eq!(stack.undo(3), Some(2));
        stack.push(99);
        assert!(!stack.can_redo());
    }
}
