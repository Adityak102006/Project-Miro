//! Built-in data-driven material presets for metals and gemstones.

use crate::{MaterialKind, MaterialPreset, MetalFinish};

/// Returns the default library of metal presets.
pub fn default_metal_presets() -> Vec<MaterialPreset> {
    vec![
        MaterialPreset {
            id: "yellow_gold_18k".into(),
            name: "Yellow gold 18k".into(),
            kind: MaterialKind::Metal,
            color: [1.00, 0.77, 0.34],
            roughness: 0.08,
            metallic: 1.0,
            ior: 1.5,
            dispersion: 0.0,
            finish: MetalFinish::Polished,
            density_g_cm3: Some(15.5),
        },
        MaterialPreset {
            id: "rose_gold_18k".into(),
            name: "Rose gold 18k".into(),
            kind: MaterialKind::Metal,
            color: [0.95, 0.56, 0.44],
            roughness: 0.09,
            metallic: 1.0,
            ior: 1.5,
            dispersion: 0.0,
            finish: MetalFinish::Polished,
            density_g_cm3: Some(15.1),
        },
        MaterialPreset {
            id: "white_gold_18k".into(),
            name: "White gold 18k".into(),
            kind: MaterialKind::Metal,
            color: [0.90, 0.89, 0.86],
            roughness: 0.07,
            metallic: 1.0,
            ior: 1.5,
            dispersion: 0.0,
            finish: MetalFinish::Polished,
            density_g_cm3: Some(15.8),
        },
        MaterialPreset {
            id: "platinum_950".into(),
            name: "Platinum 950".into(),
            kind: MaterialKind::Metal,
            color: [0.85, 0.86, 0.89],
            roughness: 0.07,
            metallic: 1.0,
            ior: 1.5,
            dispersion: 0.0,
            finish: MetalFinish::Polished,
            density_g_cm3: Some(21.4),
        },
        MaterialPreset {
            id: "silver_925".into(),
            name: "Silver 925".into(),
            kind: MaterialKind::Metal,
            color: [0.96, 0.95, 0.93],
            roughness: 0.06,
            metallic: 1.0,
            ior: 1.5,
            dispersion: 0.0,
            finish: MetalFinish::Polished,
            density_g_cm3: Some(10.4),
        },
        MaterialPreset {
            id: "oxidized_rhodium".into(),
            name: "Black rhodium".into(),
            kind: MaterialKind::Metal,
            color: [0.16, 0.17, 0.19],
            roughness: 0.16,
            metallic: 1.0,
            ior: 1.5,
            dispersion: 0.0,
            finish: MetalFinish::Polished,
            density_g_cm3: Some(12.4),
        },
    ]
}

/// Returns the default library of gemstone presets.
pub fn default_gem_presets() -> Vec<MaterialPreset> {
    vec![
        MaterialPreset {
            id: "diamond".into(),
            name: "Diamond".into(),
            kind: MaterialKind::Gem,
            color: [0.98, 0.99, 1.00],
            roughness: 0.01,
            metallic: 0.0,
            ior: 2.418,
            dispersion: 0.044,
            finish: MetalFinish::Polished,
            density_g_cm3: Some(3.52),
        },
        MaterialPreset {
            id: "ruby".into(),
            name: "Ruby".into(),
            kind: MaterialKind::Gem,
            color: [0.85, 0.08, 0.16],
            roughness: 0.015,
            metallic: 0.0,
            ior: 1.77,
            dispersion: 0.018,
            finish: MetalFinish::Polished,
            density_g_cm3: Some(4.00),
        },
        MaterialPreset {
            id: "sapphire".into(),
            name: "Sapphire".into(),
            kind: MaterialKind::Gem,
            color: [0.09, 0.24, 0.82],
            roughness: 0.015,
            metallic: 0.0,
            ior: 1.77,
            dispersion: 0.018,
            finish: MetalFinish::Polished,
            density_g_cm3: Some(4.00),
        },
        MaterialPreset {
            id: "emerald".into(),
            name: "Emerald".into(),
            kind: MaterialKind::Gem,
            color: [0.05, 0.62, 0.30],
            roughness: 0.025,
            metallic: 0.0,
            ior: 1.58,
            dispersion: 0.014,
            finish: MetalFinish::Polished,
            density_g_cm3: Some(2.72),
        },
        MaterialPreset {
            id: "amethyst".into(),
            name: "Amethyst".into(),
            kind: MaterialKind::Gem,
            color: [0.54, 0.22, 0.82],
            roughness: 0.02,
            metallic: 0.0,
            ior: 1.544,
            dispersion: 0.013,
            finish: MetalFinish::Polished,
            density_g_cm3: Some(2.65),
        },
        MaterialPreset {
            id: "morganite".into(),
            name: "Morganite".into(),
            kind: MaterialKind::Gem,
            color: [0.95, 0.68, 0.64],
            roughness: 0.02,
            metallic: 0.0,
            ior: 1.58,
            dispersion: 0.014,
            finish: MetalFinish::Polished,
            density_g_cm3: Some(2.71),
        },
        MaterialPreset {
            id: "citrine".into(),
            name: "Citrine".into(),
            kind: MaterialKind::Gem,
            color: [0.95, 0.66, 0.14],
            roughness: 0.02,
            metallic: 0.0,
            ior: 1.544,
            dispersion: 0.013,
            finish: MetalFinish::Polished,
            density_g_cm3: Some(2.65),
        },
    ]
}

/// Find a preset by id across metals and gems.
pub fn find_default_preset(id: &str) -> Option<MaterialPreset> {
    default_metal_presets()
        .into_iter()
        .chain(default_gem_presets())
        .find(|p| p.id == id)
}

/// Find a preset by id inside custom preset lists, falling back to built-in defaults.
pub fn find_preset(
    id: &str,
    metals: &[MaterialPreset],
    gems: &[MaterialPreset],
) -> Option<MaterialPreset> {
    metals
        .iter()
        .chain(gems.iter())
        .find(|p| p.id == id)
        .cloned()
        .or_else(|| find_default_preset(id))
}

/// Roughness multiplier/floor representing a surface finish treatment.
pub fn effective_roughness(base_roughness: f32, finish: MetalFinish) -> f32 {
    match finish {
        MetalFinish::Polished => base_roughness.clamp(0.02, 1.0),
        MetalFinish::Matte => base_roughness.max(0.46).clamp(0.02, 1.0),
        MetalFinish::Brushed => base_roughness.max(0.24).clamp(0.02, 1.0),
        MetalFinish::Hammered => base_roughness.max(0.16).clamp(0.02, 1.0),
    }
}
