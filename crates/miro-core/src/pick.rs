//! Exact CPU ray casting (AABB + Moller-Trumbore) for viewport picking and annotation pins.

use glam::Vec3;

use crate::{BoundsMm, CameraState, MeshData, Scene};

#[derive(Debug, Clone, PartialEq)]
pub struct PickHit {
    pub mesh_id: String,
    pub position: Vec3,
    pub normal: Vec3,
    pub distance: f32,
}

/// Build a world-space ray from normalized viewport coordinates `u, v` in `[0, 1]`
/// (top-left origin, matching egui pointer coordinates).
pub fn ray_from_viewport(camera: &CameraState, aspect: f32, u: f32, v: f32) -> (Vec3, Vec3) {
    let ndc_x = u * 2.0 - 1.0;
    let ndc_y = 1.0 - v * 2.0;
    let inv_vp = camera.view_proj(aspect).inverse();
    let near = inv_vp.project_point3(Vec3::new(ndc_x, ndc_y, 0.0));
    let far = inv_vp.project_point3(Vec3::new(ndc_x, ndc_y, 1.0));
    (near, (far - near).normalize_or_zero())
}

/// Cast a ray against every mesh in `scene` and return the closest hit.
pub fn pick_scene(scene: &Scene, origin: Vec3, dir: Vec3) -> Option<PickHit> {
    if !ray_intersects_aabb(origin, dir, scene.bounds_mm) {
        return None;
    }
    let mut best: Option<PickHit> = None;
    for mesh in &scene.meshes {
        if let Some(hit) = pick_mesh(mesh, origin, dir) {
            if best.as_ref().is_none_or(|b| hit.distance < b.distance) {
                best = Some(hit);
            }
        }
    }
    best
}

fn pick_mesh(mesh: &MeshData, origin: Vec3, dir: Vec3) -> Option<PickHit> {
    let mut best_t = f32::INFINITY;
    let mut best_pos = Vec3::ZERO;
    let mut best_n = Vec3::Y;

    for tri in mesh.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= mesh.vertices.len() || i1 >= mesh.vertices.len() || i2 >= mesh.vertices.len() {
            continue;
        }
        let v0 = Vec3::from_array(mesh.vertices[i0].position);
        let v1 = Vec3::from_array(mesh.vertices[i1].position);
        let v2 = Vec3::from_array(mesh.vertices[i2].position);
        if let Some(t) = ray_triangle(origin, dir, v0, v1, v2) {
            if t > 0.001 && t < best_t {
                best_t = t;
                best_pos = origin + dir * t;
                let mut n = (v1 - v0).cross(v2 - v0).normalize_or(Vec3::Y);
                if n.dot(dir) > 0.0 {
                    n = -n;
                }
                best_n = n;
            }
        }
    }

    if best_t.is_finite() {
        Some(PickHit {
            mesh_id: mesh.id.clone(),
            position: best_pos,
            normal: best_n,
            distance: best_t,
        })
    } else {
        None
    }
}

fn ray_intersects_aabb(origin: Vec3, dir: Vec3, b: BoundsMm) -> bool {
    let mut tmin = f32::NEG_INFINITY;
    let mut tmax = f32::INFINITY;
    for axis in 0..3 {
        let o = origin[axis];
        let d = dir[axis];
        let lo = b.min[axis];
        let hi = b.max[axis];
        if d.abs() < 1e-8 {
            if o < lo || o > hi {
                return false;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (lo - o) * inv;
            let mut t1 = (hi - o) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax {
                return false;
            }
        }
    }
    tmax >= 0.0
}

fn ray_triangle(origin: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<f32> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - v0;
    let u = tvec.dot(p) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = tvec.cross(e1);
    let v = dir.dot(q) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv_det;
    (t > 0.0).then_some(t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MeshRole, Vertex};

    #[test]
    fn picks_closest_triangle() {
        let mesh = MeshData {
            id: "tri".into(),
            name: "Tri".into(),
            role: MeshRole::Metal,
            vertices: vec![
                Vertex { position: [-1.0, -1.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0; 2] },
                Vertex { position: [1.0, -1.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0; 2] },
                Vertex { position: [0.0, 1.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0; 2] },
            ],
            indices: vec![0, 1, 2],
            volume_mm3: 0.0,
        };
        let scene = Scene::from_meshes("Pick", vec![mesh]);
        let hit = pick_scene(&scene, Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z).unwrap();
        assert_eq!(hit.mesh_id, "tri");
        assert!((hit.distance - 5.0).abs() < 1e-4);
        assert!(pick_scene(&scene, Vec3::new(5.0, 5.0, 5.0), Vec3::NEG_Z).is_none());
    }
}
