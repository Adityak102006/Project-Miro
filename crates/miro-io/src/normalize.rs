//! Scene normalization, missing-normal synthesis, and mesh role auto-detection.

use glam::Vec3;
use miro_core::{MeshData, MeshRole, Scene, Vertex};

/// Standard max dimension (mm) applied when an imported model appears to be in
/// non-millimeter units (e.g. meters or arbitrary DCC units).
const TARGET_MAX_DIM_MM: f32 = 26.0;

/// Normalize an imported scene:
/// - synthesize vertex normals if absent/degenerate
/// - auto-scale wildly non-mm models to ~26 mm max extent
/// - center X/Z on origin and rest min Y on Y = 0
/// - detect `MeshRole` by name and geometry heuristic
/// - estimate enclosed volume (mm^3)
pub fn normalize_scene(mut scene: Scene) -> Scene {
    // 1. Drop empty meshes and synthesize normals where needed.
    scene
        .meshes
        .retain(|m| !m.vertices.is_empty() && m.indices.len() >= 3);
    for mesh in &mut scene.meshes {
        ensure_normals(mesh);
    }

    // 2. Compute raw bounds and normalize scale/placement.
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
        if mesh.role == MeshRole::Other {
            mesh.role = detect_mesh_role(&mesh.name, mesh);
        }
    }

    Scene::from_meshes(scene.name, scene.meshes)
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
}
