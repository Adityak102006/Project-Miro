//! Procedural jewelry geometry, engraving, and measurements.
//!
//! Deliberately free of GPU dependencies (`wgpu`/`winit`/`egui`).

pub mod sample_ring;

pub use sample_ring::build_sample_solitaire_ring;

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_size_and_mass_estimates() {
        let d = us_ring_size_to_inner_diameter_mm(7.0);
        assert!((d - 17.3196).abs() < 0.01, "expected ~17.32 mm, got {d}");
        let m = estimate_mass_g(1000.0, 15.5);
        assert!((m - 15.5).abs() < 1e-4);
        assert_eq!(estimate_mass_g(-5.0, 15.5), 0.0);
    }
}
