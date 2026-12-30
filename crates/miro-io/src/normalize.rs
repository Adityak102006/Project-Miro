//! Scene normalization, missing-normal synthesis, and mesh role auto-detection.

use std::collections::HashMap;

use glam::{Vec2, Vec3};
use miro_core::{MeshData, MeshRole, Scene, Vertex};

/// Standard max dimension (mm) applied when an imported model appears to be in
/// non-millimeter units (e.g. meters or arbitrary DCC units).
const TARGET_MAX_DIM_MM: f32 = 26.0;

/// Normalize an imported scene (assuming Y-up):
/// - synthesize vertex normals if absent/degenerate
/// - weld exact duplicate vertices where safe (preserving flat-faceted normals)
/// - auto-scale wildly non-mm models to ~26 mm max extent
/// - center X/Z on origin and rest min Y on Y = 0
/// - detect `MeshRole` by name and geometry heuristic
/// - estimate enclosed volume (mm^3)
pub fn normalize_scene(scene: Scene) -> Scene {
    normalize_scene_with_up(scene, false)
}

/// Normalize an imported scene, optionally rotating Z-up CAD exports (e.g. STL)
/// to Miro's Y-up convention (`(x, y, z) -> (x, z, -y)`).
pub fn normalize_scene_with_up(mut scene: Scene, z_up: bool) -> Scene {
    scene
        .meshes
        .retain(|m| !m.vertices.is_empty() && m.indices.len() >= 3);

    for mesh in &mut scene.meshes {
        if z_up {
            for v in &mut mesh.vertices {
                v.position = [v.position[0], v.position[2], -v.position[1]];
                v.normal = [v.normal[0], v.normal[2], -v.normal[1]];
            }
        }
        ensure_normals(mesh);
        if mesh.role == MeshRole::Other {
            mesh.role = detect_mesh_role(&mesh.name, mesh);
        }
        // Only weld smooth/non-gem meshes so faceted gemstone normals stay razor-sharp.
        if mesh.role != MeshRole::Gem {
            weld_duplicate_vertices(mesh);
        }
    }

    // Compute raw bounds and normalize scale/placement.
    let raw = miro_core::compute_bounds(&scene.meshes);
    let size = raw.size();
    let max_dim = size.x.max(size.y).max(size.z);
    let scale = if max_dim > 1e-6 && !(1.0..=150.0).contains(&max_dim) {
        TARGET_MAX_DIM_MM / max_dim
    } else {
        1.0
    };
    let center = raw.center();
    let offset = Vec3::new(-center.x * scale, -raw.min.y * scale, -center.z * scale);

    for mesh in &mut scene.meshes {
        for v in &mut mesh.vertices {
            v.position[0] = v.position[0] * scale + offset.x;
            v.position[1] = v.position[1] * scale + offset.y;
            v.position[2] = v.position[2] * scale + offset.z;
        }
        mesh.volume_mm3 = signed_mesh_volume(&mesh.vertices, &mesh.indices).abs();
    }

    Scene::from_meshes(scene.name, scene.meshes)
}

/// Merge vertices sharing identical quantized position, normal, and UV.
pub fn weld_duplicate_vertices(mesh: &mut MeshData) {
    if mesh.vertices.len() < 3 || mesh.indices.is_empty() {
        return;
    }
    let q = |v: f32, scale: f32| (v * scale).round() as i32;
    let mut map: HashMap<[i32; 8], u32> = HashMap::with_capacity(mesh.vertices.len());
    let mut new_verts = Vec::with_capacity(mesh.vertices.len());
    let mut remap = Vec::with_capacity(mesh.vertices.len());

    for v in &mesh.vertices {
        let key = [
            q(v.position[0], 1000.0),
            q(v.position[1], 1000.0),
            q(v.position[2], 1000.0),
            q(v.normal[0], 256.0),
            q(v.normal[1], 256.0),
            q(v.normal[2], 256.0),
            q(v.uv[0], 1024.0),
            q(v.uv[1], 1024.0),
        ];
        if let Some(&idx) = map.get(&key) {
            remap.push(idx);
        } else {
            let idx = new_verts.len() as u32;
            map.insert(key, idx);
            new_verts.push(*v);
            remap.push(idx);
        }
    }
    if new_verts.len() == mesh.vertices.len() {
        return;
    }
    for idx in &mut mesh.indices {
        if let Some(&new_idx) = remap.get(*idx as usize) {
            *idx = new_idx;
        }
    }
    mesh.vertices = new_verts;
}

/// Compute orthogonalized UV tangent vectors (`[tx, ty, tz, handedness]`).
pub fn compute_tangents(mesh: &MeshData) -> Vec<[f32; 4]> {
    let n = mesh.vertices.len();
    let mut tan1 = vec![Vec3::ZERO; n];
    let mut tan2 = vec![Vec3::ZERO; n];

    for tri in mesh.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= n || i1 >= n || i2 >= n {
            continue;
        }
        let v0 = Vec3::from_array(mesh.vertices[i0].position);
        let v1 = Vec3::from_array(mesh.vertices[i1].position);
        let v2 = Vec3::from_array(mesh.vertices[i2].position);
        let w0 = Vec2::from_array(mesh.vertices[i0].uv);
        let w1 = Vec2::from_array(mesh.vertices[i1].uv);
        let w2 = Vec2::from_array(mesh.vertices[i2].uv);

        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let d1 = w1 - w0;
        let d2 = w2 - w0;
        let denom = d1.x * d2.y - d2.x * d1.y;
        if denom.abs() < 1e-8 {
            continue;
        }
        let r = 1.0 / denom;
        let sdir = (e1 * d2.y - e2 * d1.y) * r;
        let tdir = (e2 * d1.x - e1 * d2.x) * r;
        for i in [i0, i1, i2] {
            tan1[i] += sdir;
            tan2[i] += tdir;
        }
    }

    mesh.vertices
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let nrm = Vec3::from_array(v.normal).normalize_or(Vec3::Y);
            let t = tan1[i];
            let ortho = (t - nrm * nrm.dot(t)).normalize_or(Vec3::X);
            let w = if nrm.cross(t).dot(tan2[i]) < 0.0 { -1.0 } else { 1.0 };
            [ortho.x, ortho.y, ortho.z, w]
        })
        .collect()
}

/// Auto-detect whether a mesh represents metal, gemstone, or other.
pub fn detect_mesh_role(name: &str, mesh: &MeshData) -> MeshRole {
    let lower = name.to_ascii_lowercase();
    const GEM_KEYS: &[&str] = &[
        "gem", "diamond", "stone", "brilliant", "ruby", "sapphire", "emerald", "amethyst",
        "morganite", "citrine", "topaz", "crystal", "carat", "halo_stone", "melee", "pave",
    ];
    if GEM_KEYS.iter().any(|k| lower.contains(k)) {
        return MeshRole::Gem;
    }
    const METAL_KEYS: &[&str] = &[
        "metal", "gold", "silver", "platinum", "rhodium", "shank", "band", "ring", "prong",
        "setting", "bezel", "gallery", "basket", "head", "halo", "collet", "clasp", "mount",
    ];
    if METAL_KEYS.iter().any(|k| lower.contains(k)) {
        return MeshRole::Metal;
    }

    // Geometry fallback: flat-faceted closed solids with many unshared vertices often
    // represent cut gemstones; larger smooth meshes default to metal for jewelry.
    if is_mostly_flat_faceted(mesh) && mesh.triangle_count() >= 24 && mesh.triangle_count() <= 4000
    {
        return MeshRole::Gem;
    }
    MeshRole::Metal
}

fn is_mostly_flat_faceted(mesh: &MeshData) -> bool {
    if mesh.indices.len() < 9 {
        return false;
    }
    let ratio = (mesh.vertices.len() as f32) / (mesh.indices.len() as f32);
    ratio > 0.85
}

fn ensure_normals(mesh: &mut MeshData) {
    let zero_count = mesh
        .vertices
        .iter()
        .filter(|v| Vec3::from_array(v.normal).length_squared() < 1e-6)
        .count();
    if zero_count * 2 <= mesh.vertices.len() {
        for v in &mut mesh.vertices {
            let n = Vec3::from_array(v.normal);
            v.normal = if n.length_squared() < 1e-6 {
                [0.0, 1.0, 0.0]
            } else {
                n.normalize().to_array()
            };
        }
        return;
    }

    // Recompute area-weighted vertex normals.
    let mut accum = vec![Vec3::ZERO; mesh.vertices.len()];
    for tri in mesh.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= accum.len() || i1 >= accum.len() || i2 >= accum.len() {
            continue;
        }
        let p0 = Vec3::from_array(mesh.vertices[i0].position);
        let p1 = Vec3::from_array(mesh.vertices[i1].position);
        let p2 = Vec3::from_array(mesh.vertices[i2].position);
        let fn_unnorm = (p1 - p0).cross(p2 - p0);
        accum[i0] += fn_unnorm;
        accum[i1] += fn_unnorm;
        accum[i2] += fn_unnorm;
    }
    for (v, n) in mesh.vertices.iter_mut().zip(accum) {
        v.normal = n.normalize_or(Vec3::Y).to_array();
    }
}

pub fn signed_mesh_volume(vertices: &[Vertex], indices: &[u32]) -> f32 {
    let mut vol = 0.0f32;
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
            continue;
        }
        let a = Vec3::from_array(vertices[i0].position);
        let b = Vec3::from_array(vertices[i1].position);
        let c = Vec3::from_array(vertices[i2].position);
        vol += a.dot(b.cross(c)) / 6.0;
    }
    vol
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_oversized_scene_onto_ground_and_detects_roles() {
        let verts = vec![
            Vertex { position: [100.0, 50.0, 0.0], normal: [0.0; 3], uv: [0.0; 2] },
            Vertex { position: [300.0, 50.0, 0.0], normal: [0.0; 3], uv: [0.0; 2] },
            Vertex { position: [100.0, 250.0, 0.0], normal: [0.0; 3], uv: [0.0; 2] },
            Vertex { position: [100.0, 50.0, 200.0], normal: [0.0; 3], uv: [0.0; 2] },
        ];
        let indices = vec![0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2];
        let scene = Scene::from_meshes(
            "Test",
            vec![MeshData {
                id: "m0".into(),
                name: "Diamond_Center".into(),
                role: MeshRole::Other,
                vertices: verts,
                indices,
                volume_mm3: 0.0,
            }],
        );
        let norm = normalize_scene(scene);
        assert_eq!(norm.meshes[0].role, MeshRole::Gem);
        assert!(norm.bounds_mm.min.y.abs() < 1e-4);
        let sz = norm.bounds_mm.size();
        let max_dim = sz.x.max(sz.y).max(sz.z);
        assert!((max_dim - TARGET_MAX_DIM_MM).abs() < 0.01);
        for v in &norm.meshes[0].vertices {
            assert!(Vec3::from_array(v.normal).length() > 0.9);
        }
    }

    #[test]
    fn z_up_rotation_welding_and_tangents() {
        let mesh = MeshData {
            id: "band".into(),
            name: "Band".into(),
            role: MeshRole::Metal,
            vertices: vec![
                Vertex { position: [0.0, 0.0, 10.0], normal: [0.0, 0.0, 1.0], uv: [0.0, 0.0] },
                Vertex { position: [10.0, 0.0, 10.0], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0] },
                Vertex { position: [10.0, 0.0, 10.0], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0] },
                Vertex { position: [0.0, 10.0, 10.0], normal: [0.0, 0.0, 1.0], uv: [0.0, 1.0] },
            ],
            indices: vec![0, 1, 3],
            volume_mm3: 0.0,
        };
        let scene = normalize_scene_with_up(Scene::from_meshes("ZUp", vec![mesh]), true);
        assert_eq!(scene.meshes[0].vertices.len(), 3);
        let tangents = compute_tangents(&scene.meshes[0]);
        assert_eq!(tangents.len(), 3);
        assert!(Vec3::new(tangents[0][0], tangents[0][1], tangents[0][2]).length() > 0.9);
    }
}
