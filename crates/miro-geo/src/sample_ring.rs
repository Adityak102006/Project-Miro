//! Procedural solitaire ring generator used as Miro's bundled first-launch sample.
//!
//! Units are millimeters, Y-up, resting on Y = 0.

use std::f32::consts::{PI, TAU};

use glam::{Mat3, Vec3};
use miro_core::{MeshData, MeshRole, Scene, Vertex};

/// Build the default solitaire ring sample (US size 7, ~1.0 ct round brilliant).
pub fn build_sample_solitaire_ring() -> Scene {
    let inner_radius = crate::us_ring_size_to_inner_diameter_mm(7.0) * 0.5;
    let shank_thickness = 1.85;
    let ring_center_y = inner_radius + shank_thickness;

    let shank = build_comfort_fit_shank(inner_radius, shank_thickness, ring_center_y);
    let setting = build_six_prong_setting(inner_radius + shank_thickness * 0.72, ring_center_y);
    let stone_girdle_y = ring_center_y + inner_radius + shank_thickness + 3.45;
    let stone = build_round_brilliant_diamond(6.5, stone_girdle_y);

    let mut meshes = vec![shank, setting, stone];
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

    Scene::from_meshes("Sample solitaire ring", meshes)
}

fn build_comfort_fit_shank(inner_radius: f32, base_thickness: f32, center_y: f32) -> MeshData {
    let major_segs = 96usize;
    let minor_segs = 28usize;

    let mut vertices = Vec::with_capacity((major_segs + 1) * (minor_segs + 1));
    let mut indices = Vec::with_capacity(major_segs * minor_segs * 6);

    for i in 0..=major_segs {
        let u = (i as f32) / (major_segs as f32);
        let theta = u * TAU;
        let cos_t = theta.cos();
        let sin_t = theta.sin();

        let top_factor = (sin_t.max(0.0)).powf(2.0);
        let half_width = 1.38 - 0.30 * top_factor;
        let thickness = base_thickness + 0.32 * top_factor;
        let radial_mid = inner_radius + thickness * 0.5;
        let radial_half = thickness * 0.5;

        let radial = Vec3::new(cos_t, sin_t, 0.0);
        let axial = Vec3::Z;
        let center = Vec3::new(radial_mid * cos_t, center_y + radial_mid * sin_t, 0.0);

        for j in 0..=minor_segs {
            let v = (j as f32) / (minor_segs as f32);
            let phi = v * TAU;
            let cp = phi.cos();
            let sp = phi.sin();
            let exp_r = if cp < 0.0 { 0.85 } else { 0.72 };
            let r_off = cp.signum() * cp.abs().powf(exp_r) * radial_half;
            let z_off = sp.signum() * sp.abs().powf(0.76) * half_width;

            let pos = center + radial * r_off + axial * z_off;
            let dr = (cp / radial_half).clamp(-4.0, 4.0);
            let dz = (sp / half_width).clamp(-4.0, 4.0);
            let normal = (radial * dr + axial * dz).normalize_or_zero();

            vertices.push(Vertex {
                position: pos.to_array(),
                normal: normal.to_array(),
                uv: [u * 4.0, v],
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
        id: "shank".into(),
        name: "Shank".into(),
        role: MeshRole::Metal,
        vertices,
        indices,
        volume_mm3,
    }
}

fn build_six_prong_setting(seat_radius: f32, ring_center_y: f32) -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let base_y = ring_center_y + seat_radius;

    append_torus_y(
        &mut vertices,
        &mut indices,
        Vec3::new(0.0, base_y + 1.15, 0.0),
        1.78,
        0.34,
        40,
        14,
    );
    append_torus_y(
        &mut vertices,
        &mut indices,
        Vec3::new(0.0, base_y + 3.05, 0.0),
        2.76,
        0.30,
        48,
        14,
    );

    let prong_count = 6;
    for k in 0..prong_count {
        let angle = (k as f32) / (prong_count as f32) * TAU + PI / 6.0;
        let dir = Vec3::new(angle.cos(), 0.0, angle.sin());
        let p0 = dir * 1.62 + Vec3::Y * (base_y + 0.55);
        let p1 = dir * 2.55 + Vec3::Y * (base_y + 2.15);
        let p2 = dir * 3.36 + Vec3::Y * (base_y + 3.85);
        let p3 = dir * 2.92 + Vec3::Y * (base_y + 4.92);
        append_tapered_tube(
            &mut vertices,
            &mut indices,
            &[p0, p1, p2, p3],
            &[0.44, 0.40, 0.37, 0.30],
            14,
            12,
        );
    }

    let volume_mm3 = signed_mesh_volume(&vertices, &indices).abs();
    MeshData {
        id: "setting".into(),
        name: "Prong setting".into(),
        role: MeshRole::Metal,
        vertices,
        indices,
        volume_mm3,
    }
}

fn append_torus_y(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    center: Vec3,
    major_r: f32,
    minor_r: f32,
    major_segs: usize,
    minor_segs: usize,
) {
    let base = vertices.len() as u32;
    for i in 0..=major_segs {
        let u = (i as f32) / (major_segs as f32);
        let theta = u * TAU;
        let radial = Vec3::new(theta.cos(), 0.0, theta.sin());
        let ring_pt = center + radial * major_r;
        for j in 0..=minor_segs {
            let v = (j as f32) / (minor_segs as f32);
            let phi = v * TAU;
            let n = (radial * phi.cos() + Vec3::Y * phi.sin()).normalize_or_zero();
            let pos = ring_pt + n * minor_r;
            vertices.push(Vertex {
                position: pos.to_array(),
                normal: n.to_array(),
                uv: [u, v],
            });
        }
    }
    let stride = minor_segs + 1;
    for i in 0..major_segs {
        for j in 0..minor_segs {
            let a = base + (i * stride + j) as u32;
            let b = base + ((i + 1) * stride + j) as u32;
            let c = base + ((i + 1) * stride + (j + 1)) as u32;
            let d = base + (i * stride + (j + 1)) as u32;
            indices.extend_from_slice(&[a, c, b, a, d, c]);
        }
    }
}

fn append_tapered_tube(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    ctrl: &[Vec3; 4],
    radii: &[f32; 4],
    segs_along: usize,
    segs_around: usize,
) {
    let base = vertices.len() as u32;
    for i in 0..=segs_along {
        let t = (i as f32) / (segs_along as f32);
        let pos = eval_cubic_bezier(*ctrl, t);
        let tang = eval_cubic_bezier_deriv(*ctrl, t).normalize_or_zero();
        let ref_up = if tang.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let b1 = tang.cross(ref_up).normalize_or_zero();
        let b2 = tang.cross(b1).normalize_or_zero();
        let frame = Mat3::from_cols(b1, b2, tang);
        let r = eval_cubic_scalar(*radii, t);

        for j in 0..=segs_around {
            let v = (j as f32) / (segs_around as f32);
            let phi = v * TAU;
            let n = (frame * Vec3::new(phi.cos(), phi.sin(), 0.0)).normalize_or_zero();
            vertices.push(Vertex {
                position: (pos + n * r).to_array(),
                normal: n.to_array(),
                uv: [t, v],
            });
        }
    }

    let stride = segs_around + 1;
    for i in 0..segs_along {
        for j in 0..segs_around {
            let a = base + (i * stride + j) as u32;
            let b = base + ((i + 1) * stride + j) as u32;
            let c = base + ((i + 1) * stride + (j + 1)) as u32;
            let d = base + (i * stride + (j + 1)) as u32;
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    let tip_center_idx = vertices.len() as u32;
    let tip_pos = ctrl[3];
    let tip_dir = eval_cubic_bezier_deriv(*ctrl, 1.0).normalize_or_zero();
    vertices.push(Vertex {
        position: (tip_pos + tip_dir * radii[3] * 0.72).to_array(),
        normal: tip_dir.to_array(),
        uv: [1.0, 0.5],
    });
    let ring_start = base + (segs_along * stride) as u32;
    for j in 0..segs_around {
        indices.extend_from_slice(&[ring_start + j as u32, tip_center_idx, ring_start + j as u32 + 1]);
    }
}

fn eval_cubic_bezier(p: [Vec3; 4], t: f32) -> Vec3 {
    let it = 1.0 - t;
    p[0] * (it * it * it)
        + p[1] * (3.0 * it * it * t)
        + p[2] * (3.0 * it * t * t)
        + p[3] * (t * t * t)
}

fn eval_cubic_bezier_deriv(p: [Vec3; 4], t: f32) -> Vec3 {
    let it = 1.0 - t;
    (p[1] - p[0]) * (3.0 * it * it)
        + (p[2] - p[1]) * (6.0 * it * t)
        + (p[3] - p[2]) * (3.0 * t * t)
}

fn eval_cubic_scalar(p: [f32; 4], t: f32) -> f32 {
    let it = 1.0 - t;
    p[0] * (it * it * it)
        + p[1] * (3.0 * it * it * t)
        + p[2] * (3.0 * it * t * t)
        + p[3] * (t * t * t)
}

/// Generates a flat-faceted round brilliant diamond (8 main facets, 16-fold girdle).
fn build_round_brilliant_diamond(diameter_mm: f32, girdle_y: f32) -> MeshData {
    let r = diameter_mm * 0.5;
    let table_r = r * 0.56;
    let star_r = r * 0.785;
    let pav_mid_r = r * 0.24;

    let table_y = girdle_y + r * 0.33;
    let star_y = girdle_y + r * 0.205;
    let girdle_top_y = girdle_y + r * 0.032;
    let girdle_bot_y = girdle_y - r * 0.032;
    let pav_mid_y = girdle_y - r * 0.68;
    let culet_y = girdle_y - r * 0.875;

    let center = Vec3::new(0.0, girdle_y, 0.0);
    let n = 8usize;
    let pt = |radius: f32, y: f32, step: f32| -> Vec3 {
        let a = step * TAU / (n as f32);
        Vec3::new(radius * a.cos(), y, radius * a.sin())
    };

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let table_center = Vec3::new(0.0, table_y, 0.0);
    let culet = Vec3::new(0.0, culet_y, 0.0);

    for i in 0..n {
        let f = i as f32;
        let t0 = pt(table_r, table_y, f);
        let t1 = pt(table_r, table_y, f + 1.0);
        let s0 = pt(star_r, star_y, f + 0.5);
        let s1 = pt(star_r, star_y, f + 1.5);
        let g0 = pt(r, girdle_top_y, f);
        let g_half = pt(r, girdle_top_y, f + 0.5);
        let g1 = pt(r, girdle_top_y, f + 1.0);

        let gb0 = pt(r, girdle_bot_y, f);
        let gb_half = pt(r, girdle_bot_y, f + 0.5);
        let gb1 = pt(r, girdle_bot_y, f + 1.0);
        let pm0 = pt(pav_mid_r, pav_mid_y, f + 0.5);
        let pm1 = pt(pav_mid_r, pav_mid_y, f + 1.5);

        push_outward_tri(&mut vertices, &mut indices, center, table_center, t1, t0);
        push_outward_tri(&mut vertices, &mut indices, center, t0, t1, s0);
        push_outward_tri(&mut vertices, &mut indices, center, t1, s1, g1);
        push_outward_tri(&mut vertices, &mut indices, center, t1, g1, s0);
        push_outward_tri(&mut vertices, &mut indices, center, s0, g_half, g0);
        push_outward_tri(&mut vertices, &mut indices, center, s0, g1, g_half);
        push_outward_tri(&mut vertices, &mut indices, center, g0, g_half, gb_half);
        push_outward_tri(&mut vertices, &mut indices, center, g0, gb_half, gb0);
        push_outward_tri(&mut vertices, &mut indices, center, g_half, g1, gb1);
        push_outward_tri(&mut vertices, &mut indices, center, g_half, gb1, gb_half);
        push_outward_tri(&mut vertices, &mut indices, center, gb0, gb_half, pm0);
        push_outward_tri(&mut vertices, &mut indices, center, gb_half, gb1, pm0);
        push_outward_tri(&mut vertices, &mut indices, center, gb1, pm1, pm0);
        push_outward_tri(&mut vertices, &mut indices, center, pm0, pm1, culet);
    }

    let volume_mm3 = (0.0061 * diameter_mm.powi(3) * 0.2 * 1000.0) / 3.52;
    MeshData {
        id: "center_stone".into(),
        name: "Center stone".into(),
        role: MeshRole::Gem,
        vertices,
        indices,
        volume_mm3,
    }
}

fn push_outward_tri(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    center: Vec3,
    a: Vec3,
    mut b: Vec3,
    mut c: Vec3,
) {
    let mut n = (b - a).cross(c - a).normalize_or_zero();
    if n.length_squared() < 1e-6 || n.is_nan() {
        return;
    }
    let tri_center = (a + b + c) / 3.0;
    if n.dot(tri_center - center) < 0.0 {
        std::mem::swap(&mut b, &mut c);
        n = -n;
    }
    let base = vertices.len() as u32;
    vertices.push(Vertex {
        position: a.to_array(),
        normal: n.to_array(),
        uv: [0.0, 0.0],
    });
    vertices.push(Vertex {
        position: b.to_array(),
        normal: n.to_array(),
        uv: [1.0, 0.0],
    });
    vertices.push(Vertex {
        position: c.to_array(),
        normal: n.to_array(),
        uv: [0.5, 1.0],
    });
    indices.extend_from_slice(&[base, base + 1, base + 2]);
}

fn signed_mesh_volume(vertices: &[Vertex], indices: &[u32]) -> f32 {
    let mut vol = 0.0f32;
    for tri in indices.chunks_exact(3) {
        let a = Vec3::from_array(vertices[tri[0] as usize].position);
        let b = Vec3::from_array(vertices[tri[1] as usize].position);
        let c = Vec3::from_array(vertices[tri[2] as usize].position);
        vol += a.dot(b.cross(c)) / 6.0;
    }
    vol
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_ring_is_valid_grounded_and_has_expected_parts() {
        let scene = build_sample_solitaire_ring();
        assert_eq!(scene.meshes.len(), 3);
        assert!(scene.meshes.iter().any(|m| m.role == MeshRole::Metal));
        assert!(scene.meshes.iter().any(|m| m.role == MeshRole::Gem));
        assert!(scene.triangle_count() > 2000);
        assert!(
            scene.bounds_mm.min.y.abs() < 1e-3,
            "ring should rest on y = 0, got {}",
            scene.bounds_mm.min.y
        );
        for mesh in &scene.meshes {
            assert!(!mesh.vertices.is_empty());
            assert!(!mesh.indices.is_empty());
            for v in &mesh.vertices {
                assert!(v.position.iter().all(|c| c.is_finite()));
                assert!(v.normal.iter().all(|c| c.is_finite()));
            }
        }
    }
}
