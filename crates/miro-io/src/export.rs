//! Exporters: binary glTF 2.0 (GLB) with materials, and standalone showcase folder.

use std::collections::HashMap;
use std::path::Path;

use miro_core::{MaterialKind, MaterialPreset, ProjectConfig, Scene};
use serde_json::json;

use crate::IoError;

/// Export a scene with assigned PBR material presets as a single `.glb` file.
pub fn export_glb(
    path: &Path,
    scene: &Scene,
    materials: &HashMap<String, MaterialPreset>,
) -> Result<(), IoError> {
    let mut bin = Vec::<u8>::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut gltf_materials = Vec::new();
    let mut gltf_meshes = Vec::new();
    let mut gltf_nodes = Vec::new();
    let mut uses_gem_ext = false;

    let pad4 = |buf: &mut Vec<u8>| {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    };

    for (mi, mesh) in scene.meshes.iter().enumerate() {
        if mesh.vertices.is_empty() || mesh.indices.is_empty() {
            continue;
        }
        let mat_idx = gltf_materials.len();
        if let Some(m) = materials.get(&mesh.id) {
            if m.kind == MaterialKind::Gem {
                uses_gem_ext = true;
                gltf_materials.push(json!({
                    "name": m.name,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [m.color[0], m.color[1], m.color[2], 1.0],
                        "metallicFactor": 0.0,
                        "roughnessFactor": m.roughness,
                    },
                    "extensions": {
                        "KHR_materials_ior": { "ior": m.ior },
                        "KHR_materials_transmission": { "transmissionFactor": 1.0 }
                    }
                }));
            } else {
                gltf_materials.push(json!({
                    "name": m.name,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [m.color[0], m.color[1], m.color[2], 1.0],
                        "metallicFactor": m.metallic,
                        "roughnessFactor": m.roughness,
                    }
                }));
            }
        } else {
            gltf_materials.push(json!({
                "name": "Default",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.85, 0.85, 0.85, 1.0],
                    "metallicFactor": 1.0,
                    "roughnessFactor": 0.2,
                }
            }));
        }

        // Positions
        let pos_off = bin.len();
        let mut pmin = [f32::INFINITY; 3];
        let mut pmax = [f32::NEG_INFINITY; 3];
        for v in &mesh.vertices {
            for c in 0..3 {
                pmin[c] = pmin[c].min(v.position[c]);
                pmax[c] = pmax[c].max(v.position[c]);
                bin.extend_from_slice(&v.position[c].to_le_bytes());
            }
        }
        let pos_len = bin.len() - pos_off;
        let pos_bv = buffer_views.len();
        buffer_views.push(json!({ "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": 34962 }));
        let pos_acc = accessors.len();
        accessors.push(json!({
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": mesh.vertices.len(),
            "type": "VEC3",
            "min": pmin,
            "max": pmax
        }));

        // Normals
        let nrm_off = bin.len();
        for v in &mesh.vertices {
            for n in v.normal {
                bin.extend_from_slice(&n.to_le_bytes());
            }
        }
        let nrm_len = bin.len() - nrm_off;
        let nrm_bv = buffer_views.len();
        buffer_views.push(json!({ "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_len, "target": 34962 }));
        let nrm_acc = accessors.len();
        accessors.push(json!({
            "bufferView": nrm_bv,
            "componentType": 5126,
            "count": mesh.vertices.len(),
            "type": "VEC3"
        }));

        // UVs
        let uv_off = bin.len();
        for v in &mesh.vertices {
            for c in v.uv {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let uv_len = bin.len() - uv_off;
        let uv_bv = buffer_views.len();
        buffer_views.push(json!({ "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len, "target": 34962 }));
        let uv_acc = accessors.len();
        accessors.push(json!({
            "bufferView": uv_bv,
            "componentType": 5126,
            "count": mesh.vertices.len(),
            "type": "VEC2"
        }));

        // Indices
        let idx_off = bin.len();
        for idx in &mesh.indices {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        let idx_len = bin.len() - idx_off;
        pad4(&mut bin);
        let idx_bv = buffer_views.len();
        buffer_views.push(json!({ "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963 }));
        let idx_acc = accessors.len();
        accessors.push(json!({
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": mesh.indices.len(),
            "type": "SCALAR"
        }));

        let mesh_idx = gltf_meshes.len();
        gltf_meshes.push(json!({
            "name": mesh.name,
            "primitives": [{
                "attributes": { "POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc },
                "indices": idx_acc,
                "material": mat_idx
            }]
        }));
        gltf_nodes.push(json!({ "name": mesh.name, "mesh": mesh_idx }));
        let _ = mi;
    }

    let node_indices: Vec<usize> = (0..gltf_nodes.len()).collect();
    let mut doc = json!({
        "asset": { "version": "2.0", "generator": "Miro" },
        "scene": 0,
        "scenes": [{ "name": scene.name, "nodes": node_indices }],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "materials": gltf_materials,
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": buffer_views,
        "accessors": accessors
    });
    if uses_gem_ext {
        doc["extensionsUsed"] = json!(["KHR_materials_ior", "KHR_materials_transmission"]);
    }
    let mut json_bytes = serde_json::to_vec(&doc).map_err(|e| IoError::Write {
        path: path.display().to_string(),
        message: e.to_string(),
    })?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12u32 + 8 + json_bytes.len() as u32 + 8 + bin.len() as u32;
    let mut glb = Vec::with_capacity(total_len as usize);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&total_len.to_le_bytes());
    // JSON chunk
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    // BIN chunk
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);

    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(path, glb).map_err(|e| IoError::Write {
        path: path.display().to_string(),
        message: e.to_string(),
    })
}

/// Export a standalone offline showcase folder containing the configured model,
/// config JSON, and the `miro-viewer` binary if found next to the current executable.
pub fn export_showcase_folder(
    out_dir: &Path,
    scene: &Scene,
    config: &ProjectConfig,
    materials: &HashMap<String, MaterialPreset>,
) -> Result<(), IoError> {
    std::fs::create_dir_all(out_dir).map_err(|e| IoError::Write {
        path: out_dir.display().to_string(),
        message: e.to_string(),
    })?;
    export_glb(&out_dir.join("model.glb"), scene, materials)?;
    let cfg_json = serde_json::to_string_pretty(config).map_err(|e| IoError::Write {
        path: out_dir.display().to_string(),
        message: e.to_string(),
    })?;
    std::fs::write(out_dir.join("config.json"), cfg_json).map_err(|e| IoError::Write {
        path: out_dir.display().to_string(),
        message: e.to_string(),
    })?;

    // Copy sibling miro-viewer binary if present.
    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            let viewer_name = if cfg!(windows) {
                "miro-viewer.exe"
            } else {
                "miro-viewer"
            };
            let src = bin_dir.join(viewer_name);
            if src.is_file() {
                let _ = std::fs::copy(src, out_dir.join(viewer_name));
            }
        }
    }
    std::fs::write(
        out_dir.join("README.txt"),
        "Offline Miro showcase.\nOpen `miro-viewer` in this folder to view `model.glb` with `config.json`.\n",
    )
    .map_err(|e| IoError::Write {
        path: out_dir.display().to_string(),
        message: e.to_string(),
    })?;
    Ok(())
}

/// Export a scene as a binary STL file (for 3D printing / casting production).
pub fn export_stl(path: &Path, scene: &Scene) -> Result<(), IoError> {
    let mut tris = Vec::new();
    for mesh in &scene.meshes {
        for tri in mesh.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= mesh.vertices.len() || i1 >= mesh.vertices.len() || i2 >= mesh.vertices.len() {
                continue;
            }
            let p0 = mesh.vertices[i0].position;
            let p1 = mesh.vertices[i1].position;
            let p2 = mesh.vertices[i2].position;
            let e1 = glam::Vec3::from_array(p1) - glam::Vec3::from_array(p0);
            let e2 = glam::Vec3::from_array(p2) - glam::Vec3::from_array(p0);
            let n = e1.cross(e2).normalize_or(glam::Vec3::Y);
            tris.push(stl_io::Triangle {
                normal: stl_io::Normal::new(n.to_array()),
                vertices: [
                    stl_io::Vertex::new(p0),
                    stl_io::Vertex::new(p1),
                    stl_io::Vertex::new(p2),
                ],
            });
        }
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut file = std::fs::File::create(path).map_err(|e| IoError::Write {
        path: path.display().to_string(),
        message: e.to_string(),
    })?;
    stl_io::write_stl(&mut file, tris.iter()).map_err(|e| IoError::Write {
        path: path.display().to_string(),
        message: e.to_string(),
    })
}

/// Row tuple for production stone CSV export:
/// `(index, shape, length_mm, width_mm, carat, position_mm, setting)`.
pub type StoneCsvRow = (usize, String, f32, f32, f32, [f32; 3], String);

/// Export a production stone list CSV (`index,shape,length_mm,width_mm,carat,x_mm,y_mm,z_mm,setting`).
pub fn export_stone_csv(path: &Path, rows: &[StoneCsvRow]) -> Result<(), IoError> {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut csv = String::from("index,shape,length_mm,width_mm,carat,x_mm,y_mm,z_mm,setting\n");
    for (idx, shape, len, wid, ct, pos, setting) in rows {
        csv.push_str(&format!(
            "{idx},{shape},{len:.2},{wid:.2},{ct:.3},{:.2},{:.2},{:.2},{setting}\n",
            pos[0], pos[1], pos[2]
        ));
    }
    std::fs::write(path, csv).map_err(|e| IoError::Write {
        path: path.display().to_string(),
        message: e.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use miro_core::{MeshData, MeshRole, Vertex, default_metal_presets};

    #[test]
    fn stl_and_csv_export_work() {
        let mesh = MeshData {
            id: "b".into(),
            name: "B".into(),
            role: MeshRole::Metal,
            vertices: vec![
                Vertex { position: [0.0, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0; 2] },
                Vertex { position: [5.0, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0] },
                Vertex { position: [0.0, 5.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0, 1.0] },
            ],
            indices: vec![0, 1, 2],
            volume_mm3: 0.0,
        };
        let scene = Scene::from_meshes("StlTest", vec![mesh]);
        let stl_path = std::env::temp_dir().join("miro_export_test.stl");
        export_stl(&stl_path, &scene).unwrap();
        assert!(std::fs::metadata(&stl_path).unwrap().len() > 80);
        let _ = std::fs::remove_file(&stl_path);

        let csv_path = std::env::temp_dir().join("miro_stones_test.csv");
        export_stone_csv(
            &csv_path,
            &[(1, "Round".into(), 6.5, 6.5, 1.0, [0.0, 20.0, 0.0], "Prong".into())],
        )
        .unwrap();
        let text = std::fs::read_to_string(&csv_path).unwrap();
        let _ = std::fs::remove_file(&csv_path);
        assert!(text.contains("Round,6.50,6.50,1.000"));
    }

    #[test]
    fn glb_export_round_trips_through_loader() {
        let mesh = MeshData {
            id: "shank".into(),
            name: "Shank".into(),
            role: MeshRole::Metal,
            vertices: vec![
                Vertex { position: [0.0, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0; 2] },
                Vertex { position: [10.0, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0] },
                Vertex { position: [0.0, 10.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0, 1.0] },
            ],
            indices: vec![0, 1, 2],
            volume_mm3: 0.0,
        };
        let scene = Scene::from_meshes("RoundTrip", vec![mesh]);
        let mut mats = HashMap::new();
        mats.insert("shank".into(), default_metal_presets()[0].clone());

        let path = std::env::temp_dir().join("miro_roundtrip_test.glb");
        export_glb(&path, &scene, &mats).unwrap();
        let loaded = crate::load_model_sync(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.meshes.len(), 1);
        assert_eq!(loaded.meshes[0].triangle_count(), 1);
    }
}
