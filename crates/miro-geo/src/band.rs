//! Parametric wedding band configurator with edge styles, inlay groove,
//! custom SVG/DXF profile sweep, and engraving relief mesh.

use std::f32::consts::TAU;

use glam::{Vec2, Vec3};
use miro_core::{MeshData, MeshRole, MetalFinish, Scene, Vertex};
use serde::{Deserialize, Serialize};

use crate::engraving::build_engraving_mesh;
use crate::ring::{GeneratedPiece, ShankProfile, signed_mesh_volume};
use crate::us_ring_size_to_inner_diameter_mm;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EdgeStyle {
    Square,
    #[default]
    Beveled,
    Rounded,
    Milgrain,
}

impl EdgeStyle {
    pub const ALL: [Self; 4] = [Self::Square, Self::Beveled, Self::Rounded, Self::Milgrain];

    pub fn label(self) -> &'static str {
        match self {
            Self::Square => "Square",
            Self::Beveled => "Beveled",
            Self::Rounded => "Rounded",
            Self::Milgrain => "Milgrain",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EngravingSide {
    #[default]
    Inside,
    Outside,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BandParams {
    pub profile: ShankProfile,
    pub custom_profile_pts: Option<Vec<[f32; 2]>>,
    pub width_mm: f32,
    pub thickness_mm: f32,
    pub us_ring_size: f32,
    pub edge_style: EdgeStyle,
    pub finish: MetalFinish,
    pub inlay_enabled: bool,
    pub inlay_width_mm: f32,
    pub inlay_depth_mm: f32,
    pub metal_preset_id: String,
    pub inlay_metal_preset_id: String,
    pub engraving_text: String,
    pub engraving_side: EngravingSide,
    pub engraving_size_mm: f32,
    pub engraving_depth_mm: f32,
}

impl Default for BandParams {
    fn default() -> Self {
        Self {
            profile: ShankProfile::ComfortFit,
            custom_profile_pts: None,
            width_mm: 5.0,
            thickness_mm: 2.0,
            us_ring_size: 8.0,
            edge_style: EdgeStyle::Beveled,
            finish: MetalFinish::Polished,
            inlay_enabled: false,
            inlay_width_mm: 1.8,
            inlay_depth_mm: 0.45,
            metal_preset_id: "platinum_950".into(),
            inlay_metal_preset_id: "rose_gold_18k".into(),
            engraving_text: String::new(),
            engraving_side: EngravingSide::Inside,
            engraving_size_mm: 1.6,
            engraving_depth_mm: 0.14,
        }
    }
}

/// Build a parametric wedding band scene from `BandParams`.
pub fn build_band(params: &BandParams) -> GeneratedPiece {
    let us_size = params.us_ring_size.clamp(3.0, 15.0);
    let inner_r = us_ring_size_to_inner_diameter_mm(us_size) * 0.5;
    let thickness = params.thickness_mm.clamp(1.0, 5.0);
    let width = params.width_mm.clamp(2.0, 12.0);
    let half_t = thickness * 0.5;
    let half_w = width * 0.5;
    let center_y = inner_r + thickness;

    let contour: Vec<Vec2> = if let Some(custom) = params.custom_profile_pts.as_ref().filter(|p| p.len() >= 3) {
        custom.iter().map(|p| Vec2::new(p[0], p[1])).collect()
    } else {
        default_band_contour(params.profile, params.edge_style, 32)
    };

    let mut meshes = Vec::new();
    meshes.push(sweep_contour(
        "band",
        "Wedding band",
        &contour,
        inner_r,
        half_t,
        half_w,
        center_y,
        params.inlay_enabled,
        params.inlay_width_mm.clamp(0.4, width * 0.75) * 0.5,
        params.inlay_depth_mm.clamp(0.1, thickness * 0.5),
    ));

    if params.inlay_enabled {
        let inlay_hw = params.inlay_width_mm.clamp(0.4, width * 0.75) * 0.5;
        let inlay_d = params.inlay_depth_mm.clamp(0.1, thickness * 0.5);
        let inlay_contour = vec![
            Vec2::new(1.0 - inlay_d / half_t.max(0.1), -inlay_hw / half_w.max(0.1)),
            Vec2::new(1.02, -inlay_hw / half_w.max(0.1)),
            Vec2::new(1.02, inlay_hw / half_w.max(0.1)),
            Vec2::new(1.0 - inlay_d / half_t.max(0.1), inlay_hw / half_w.max(0.1)),
        ];
        meshes.push(sweep_contour(
            "inlay",
            "Inlay groove",
            &inlay_contour,
            inner_r,
            half_t,
            half_w,
            center_y,
            false,
            0.0,
            0.0,
        ));
    }

    if let Some(eng) = build_engraving_mesh(
        &params.engraving_text,
        params.engraving_size_mm,
        params.engraving_depth_mm,
        params.engraving_side,
        inner_r,
        inner_r + thickness,
        center_y,
    ) {
        meshes.push(eng);
    }

    let min_y = meshes
        .iter()
        .flat_map(|m| m.vertices.iter())
        .map(|v| v.position[1])
        .fold(f32::INFINITY, f32::min);
    if min_y.is_finite() {
        for m in &mut meshes {
            for v in &mut m.vertices {
                v.position[1] -= min_y;
            }
        }
    }

    GeneratedPiece {
        scene: Scene::from_meshes("Wedding band", meshes),
        stones: Vec::new(),
    }
}

fn default_band_contour(profile: ShankProfile, edge: EdgeStyle, segs: usize) -> Vec<Vec2> {
    let mut pts = Vec::with_capacity(segs);
    for j in 0..segs {
        let phi = j as f32 / segs as f32 * TAU;
        let cp = phi.cos();
        let sp = phi.sin();
        let (mut r, mut z) = match profile {
            ShankProfile::Round => (cp, sp),
            ShankProfile::Flat => (
                cp.signum() * cp.abs().powf(0.24),
                sp.signum() * sp.abs().powf(0.24),
            ),
            ShankProfile::ComfortFit => (
                cp.signum() * cp.abs().powf(if cp < 0.0 { 0.85 } else { 0.42 }),
                sp.signum() * sp.abs().powf(0.55),
            ),
            ShankProfile::KnifeEdge => (
                cp.signum() * cp.abs().powf(if cp > 0.0 { 1.35 } else { 0.80 }),
                sp * (1.0 - 0.25 * cp.max(0.0)),
            ),
        };
        match edge {
            EdgeStyle::Square => {}
            EdgeStyle::Beveled => {
                if r > 0.72 && z.abs() > 0.78 {
                    r *= 0.90;
                    z *= 0.95;
                }
            }
            EdgeStyle::Rounded => {
                let len = (r * r + z * z).sqrt().max(1e-4);
                r = r * 0.78 + (r / len) * 0.22;
                z = z * 0.78 + (z / len) * 0.22;
            }
            EdgeStyle::Milgrain => {
                if r > 0.65 && (z.abs() - 0.84).abs() < 0.14 {
                    r += 0.10;
                }
            }
        }
        pts.push(Vec2::new(r, z));
    }
    pts
}

#[allow(clippy::too_many_arguments)]
fn sweep_contour(
    id: &str,
    name: &str,
    contour: &[Vec2],
    inner_r: f32,
    half_t: f32,
    half_w: f32,
    center_y: f32,
    carve_inlay: bool,
    inlay_hw: f32,
    inlay_depth: f32,
) -> MeshData {
    let major_segs = 96usize;
    let minor_segs = contour.len();
    let mut vertices = Vec::with_capacity((major_segs + 1) * (minor_segs + 1));
    let mut indices = Vec::with_capacity(major_segs * minor_segs * 6);

    for i in 0..=major_segs {
        let u = i as f32 / major_segs as f32;
        let theta = u * TAU;
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        let radial = Vec3::new(cos_t, sin_t, 0.0);
        let center = Vec3::new((inner_r + half_t) * cos_t, center_y + (inner_r + half_t) * sin_t, 0.0);

        for j in 0..=minor_segs {
            let p = contour[j % minor_segs];
            let mut pr = p.x * half_t;
            let pz = p.y * half_w;
            if carve_inlay && p.x > 0.55 && pz.abs() <= inlay_hw {
                pr -= inlay_depth;
            }
            let pos = center + radial * pr + Vec3::Z * pz;
            let n = (radial * p.x + Vec3::Z * p.y).normalize_or(radial);
            vertices.push(Vertex {
                position: pos.to_array(),
                normal: n.to_array(),
                uv: [u * 4.0, j as f32 / minor_segs as f32],
            });
        }
    }

    let stride = minor_segs + 1;
    for i in 0..major_segs {
        for j in 0..minor_segs {
            let a = (i * stride + j) as u32;
            let b = ((i + 1) * stride + j) as u32;
            let c = ((i + 1) * stride + (j + 1)) as u32;
            let d = (i * stride + (j + 1)) as u32;
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    let volume_mm3 = signed_mesh_volume(&vertices, &indices).abs();
    MeshData {
        id: id.into(),
        name: name.into(),
        role: MeshRole::Metal,
        vertices,
        indices,
        volume_mm3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_band_with_inlay_and_engraving() {
        let params = BandParams {
            inlay_enabled: true,
            engraving_text: "MIRO".into(),
            ..BandParams::default()
        };
        let piece = build_band(&params);
        assert_eq!(piece.scene.meshes.len(), 3);
        assert!(piece.scene.bounds_mm.min.y.abs() < 1e-3);
        assert!(piece.scene.triangle_count() > 2000);
    }
}
