//! Procedural jewelry geometry, engraving, and measurements.
//!
//! Deliberately free of GPU dependencies (`wgpu`/`winit`/`egui`).

pub mod band;
pub mod engraving;
pub mod pricing;
pub mod profile_import;
pub mod ring;
pub mod sample_ring;

pub use band::{BandParams, EdgeStyle, EngravingSide, build_band};
pub use pricing::{PriceBreakdown, PriceTable, StoneRecord};
pub use profile_import::{parse_dxf_profile, parse_svg_profile};
pub use ring::{
    GeneratedPiece, HeadStyle, RingParams, SettingType, ShankProfile, StoneShape, build_ring,
    estimate_stone_carat,
};
pub use sample_ring::build_sample_solitaire_ring;

use miro_core::{MeshRole, Scene};

/// Estimate approximate mass in grams from volume in cubic millimeters and
/// material density in g/cm^3.
pub fn estimate_mass_g(volume_mm3: f32, density_g_cm3: f32) -> f32 {
    if volume_mm3 <= 0.0 || density_g_cm3 <= 0.0 {
        return 0.0;
    }
    (volume_mm3 / 1000.0) * density_g_cm3
}

/// Convert US ring size (typical range 3..=15) to inner diameter in millimeters.
/// Formula: d_mm = 11.63 + 0.8128 * us_size.
pub fn us_ring_size_to_inner_diameter_mm(us_size: f32) -> f32 {
    11.63 + 0.8128 * us_size
}

/// Inverse conversion: inner diameter in millimeters to US ring size.
pub fn inner_diameter_mm_to_us_size(diameter_mm: f32) -> f32 {
    ((diameter_mm - 11.63) / 0.8128).max(0.0)
}

/// Inner diameter in millimeters to European (ISO circumference) ring size.
pub fn inner_diameter_mm_to_eu_size(diameter_mm: f32) -> f32 {
    diameter_mm * std::f32::consts::PI
}

/// Inner diameter in millimeters to approximate UK/AU ring size letter.
pub fn inner_diameter_mm_to_uk_size(diameter_mm: f32) -> &'static str {
    const TABLE: &[(f32, &str)] = &[
        (14.1, "F"), (14.5, "G"), (14.9, "H"), (15.3, "I"), (15.7, "J"),
        (16.1, "K"), (16.5, "L"), (16.9, "M"), (17.3, "N"), (17.7, "O"),
        (18.1, "P"), (18.5, "Q"), (18.9, "R"), (19.4, "S"), (19.8, "T"),
        (20.2, "U"), (20.6, "V"), (21.0, "W"), (21.4, "X"), (21.8, "Y"),
        (22.2, "Z"),
    ];
    TABLE
        .iter()
        .min_by(|a, b| (a.0 - diameter_mm).abs().total_cmp(&(b.0 - diameter_mm).abs()))
        .map(|(_, s)| *s)
        .unwrap_or("?")
}

/// Inner diameter in millimeters to approximate Indian ring size (1..=32).
pub fn inner_diameter_mm_to_in_size(diameter_mm: f32) -> u8 {
    ((diameter_mm - 13.0) / 0.32 + 1.0).round().clamp(1.0, 32.0) as u8
}

/// Estimate ring inner diameter (mm) from a scene's metal shank mesh by measuring
/// radial clearance around the shank band center in its primary ring plane.
/// Returns `None` if no metal mesh looks ring-shaped.
pub fn estimate_ring_inner_diameter_mm(scene: &Scene) -> Option<f32> {
    let shank = scene
        .meshes
        .iter()
        .find(|m| m.name.to_ascii_lowercase().contains("shank"))
        .or_else(|| scene.meshes.iter().find(|m| m.role == MeshRole::Metal))?;
    if shank.vertices.len() < 12 {
        return None;
    }
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for v in &shank.vertices {
        min_x = min_x.min(v.position[0]);
        max_x = max_x.max(v.position[0]);
        min_y = min_y.min(v.position[1]);
        max_y = max_y.max(v.position[1]);
        min_z = min_z.min(v.position[2]);
        max_z = max_z.max(v.position[2]);
    }
    let dx = max_x - min_x;
    let dy = max_y - min_y;
    let dz = max_z - min_z;
    // Choose the two widest axes as the ring plane (normal is the narrow band width axis).
    let (a_idx, b_idx, c_a, c_b) = if dz <= dx && dz <= dy {
        (0, 1, (min_x + max_x) * 0.5, (min_y + max_y) * 0.5)
    } else if dx <= dy && dx <= dz {
        (1, 2, (min_y + max_y) * 0.5, (min_z + max_z) * 0.5)
    } else {
        (0, 2, (min_x + max_x) * 0.5, (min_z + max_z) * 0.5)
    };
    let mut min_r = f32::INFINITY;
    for v in &shank.vertices {
        let da = v.position[a_idx] - c_a;
        let db = v.position[b_idx] - c_b;
        min_r = min_r.min((da * da + db * db).sqrt());
    }
    let diam = min_r * 2.0;
    (11.0..=26.0).contains(&diam).then_some(diam)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_size_and_mass_estimates() {
        let d = us_ring_size_to_inner_diameter_mm(7.0);
        assert!((d - 17.3196).abs() < 0.01, "expected ~17.32 mm, got {d}");
        assert!((inner_diameter_mm_to_us_size(d) - 7.0).abs() < 0.01);
        assert!((inner_diameter_mm_to_eu_size(d) - 54.41).abs() < 0.05);
        assert_eq!(inner_diameter_mm_to_uk_size(17.3), "N");
        assert!(inner_diameter_mm_to_in_size(17.3) >= 13 && inner_diameter_mm_to_in_size(17.3) <= 15);
        let m = estimate_mass_g(1000.0, 15.5);
        assert!((m - 15.5).abs() < 1e-4);
        assert_eq!(estimate_mass_g(-5.0, 15.5), 0.0);

        let sample = build_sample_solitaire_ring();
        let est = estimate_ring_inner_diameter_mm(&sample).expect("estimate sample ring size");
        assert!((est - 17.32).abs() < 0.6, "expected ~17.32 mm, got {est}");
    }
}
