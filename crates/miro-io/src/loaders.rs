//! Multi-format model loaders with worker-thread progress and cancellation.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread;

use glam::{Mat4, Vec3};
use miro_core::{
    MaterialPreset, MeshData, MeshRole, Scene, Vertex, default_gem_presets, default_metal_presets,
};

use crate::{IoError, normalize::normalize_scene_with_up, ply::load_ply_mesh};

/// Load metal and gem material presets from a JSON file (`{"metals": [...], "gems": [...]}`),
/// falling back to Miro's built-in defaults if missing or invalid.
pub fn load_material_presets(path: &Path) -> (Vec<MaterialPreset>, Vec<MaterialPreset>) {
    let parsed = std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<HashMap<String, Vec<MaterialPreset>>>(&s).ok());
    if let Some(mut map) = parsed {
        let metals = map
            .remove("metals")
            .filter(|v| !v.is_empty())
            .unwrap_or_else(default_metal_presets);
        let gems = map
            .remove("gems")
            .filter(|v| !v.is_empty())
            .unwrap_or_else(default_gem_presets);
        (metals, gems)
    } else {
        (default_metal_presets(), default_gem_presets())
    }
}

/// Progress/completion events emitted by background import workers.
pub enum LoadEvent {
    Progress { fraction: f32, stage: String },
    Done(Scene),
    Cancelled,
    Error(String),
}

/// Spawn a background worker thread to load and normalize a 3D model.
pub fn spawn_load_worker(path: PathBuf) -> (Receiver<LoadEvent>, Arc<AtomicBool>) {
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_worker = cancel.clone();
    let (tx, rx) = mpsc::channel();

    thread::spawn(move || {
        let _ = tx.send(LoadEvent::Progress {
            fraction: 0.1,
            stage: format!("Reading {}", path.display()),
        });
        if cancel_worker.load(Ordering::Relaxed) {
            let _ = tx.send(LoadEvent::Cancelled);
            return;
        }
        match load_model(&path, &cancel_worker, &tx) {
            Ok(scene) => {
                if cancel_worker.load(Ordering::Relaxed) {
                    let _ = tx.send(LoadEvent::Cancelled);
                } else {
                    let _ = tx.send(LoadEvent::Done(scene));
                }
            }
            Err(IoError::Cancelled) => {
                let _ = tx.send(LoadEvent::Cancelled);
            }
            Err(err) => {
                let _ = tx.send(LoadEvent::Error(err.to_string()));
            }
        }
    });

    (rx, cancel)
}

/// Load a model synchronously from disk and normalize it for Miro's viewport.
pub fn load_model(
    path: &Path,
    cancel: &AtomicBool,
    progress: &mpsc::Sender<LoadEvent>,
) -> Result<Scene, IoError> {
    if !path.is_file() {
        return Err(IoError::Read {
            path: path.display().to_string(),
            message: "file does not exist".into(),
        });
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let mut z_up = false;
    let scene = match ext.as_str() {
        "gltf" | "glb" => load_gltf(path, cancel)?,
        "obj" => load_obj(path, cancel)?,
        "stl" => {
            z_up = true;
            load_stl(path, cancel)?
        }
        "ply" => {
            let name = file_stem(path);
            Scene::from_meshes(name, vec![load_ply_mesh(path, cancel)?])
        }
        "3dm" => {
            return Err(IoError::UnsupportedFormat(
                ".3dm requires building with the optional `threedm` feature (not enabled). Convert to GLB or STL, or rebuild with `--features threedm`."
                    .into(),
            ));
        }
        "fbx" => {
            return Err(IoError::UnsupportedFormat(
                ".fbx is not supported natively yet (deferred to preserve lean builds; see docs/decisions.md). Convert to GLB, OBJ, or STL."
                    .into(),
            ));
        }
        other => {
            return Err(IoError::UnsupportedFormat(format!(
                ".{other} is not supported. Supported formats: .glb, .gltf, .obj, .stl, .ply."
            )));
        }
    };

    if cancel.load(Ordering::Relaxed) {
        return Err(IoError::Cancelled);
    }
    let _ = progress.send(LoadEvent::Progress {
        fraction: 0.75,
        stage: "Normalizing geometry".into(),
    });
    let normalized = normalize_scene_with_up(scene, z_up);
    if normalized.meshes.is_empty() {
        return Err(IoError::Parse {
            path: path.display().to_string(),
            message: "file contained no valid triangle meshes".into(),
        });
    }
    Ok(normalized)
}

/// Convenience helper for synchronous callers and tests.
pub fn load_model_sync(path: &Path) -> Result<Scene, IoError> {
    let cancel = AtomicBool::new(false);
    let (tx, _rx) = mpsc::channel();
    load_model(path, &cancel, &tx)
}

fn load_gltf(path: &Path, cancel: &AtomicBool) -> Result<Scene, IoError> {
    let (doc, buffers, _) = gltf::import(path).map_err(|e| IoError::Parse {
        path: path.display().to_string(),
        message: e.to_string(),
    })?;
    let mut meshes = Vec::new();
    let mut counter = 0usize;

    for scene in doc.scenes() {
        for node in scene.nodes() {
            visit_gltf_node(
                &node,
                Mat4::IDENTITY,
                &buffers,
                cancel,
                &mut meshes,
                &mut counter,
            )?;
        }
    }
    // Fallback if scene graph had no nodes referencing meshes.
    if meshes.is_empty() {
        for mesh in doc.meshes() {
            read_gltf_mesh(
                &mesh,
                Mat4::IDENTITY,
                &buffers,
                mesh.name().unwrap_or("mesh"),
                &mut meshes,
                &mut counter,
            );
        }
    }
    Ok(Scene::from_meshes(file_stem(path), meshes))
}

fn visit_gltf_node(
    node: &gltf::Node<'_>,
    parent: Mat4,
    buffers: &[gltf::buffer::Data],
    cancel: &AtomicBool,
    out: &mut Vec<MeshData>,
    counter: &mut usize,
) -> Result<(), IoError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(IoError::Cancelled);
    }
    let local = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world = parent * local;
    if let Some(mesh) = node.mesh() {
        let name = node
            .name()
            .or_else(|| mesh.name())
            .unwrap_or("mesh");
        read_gltf_mesh(&mesh, world, buffers, name, out, counter);
    }
    for child in node.children() {
        visit_gltf_node(&child, world, buffers, cancel, out, counter)?;
    }
    Ok(())
}

fn read_gltf_mesh(
    mesh: &gltf::Mesh<'_>,
    world: Mat4,
    buffers: &[gltf::buffer::Data],
    name: &str,
    out: &mut Vec<MeshData>,
    counter: &mut usize,
) {
    let normal_mat = world.inverse().transpose();
    for prim in mesh.primitives() {
        if prim.mode() != gltf::mesh::Mode::Triangles {
            continue;
        }
        let reader = prim.reader(|buffer| buffers.get(buffer.index()).map(|b| &b[..]));
        let Some(positions) = reader.read_positions() else {
            continue;
        };
        let normals: Vec<[f32; 3]> = reader
            .read_normals()
            .map(|it| it.collect())
            .unwrap_or_default();
        let uvs: Vec<[f32; 2]> = reader
            .read_tex_coords(0)
            .map(|tc| tc.into_f32().collect())
            .unwrap_or_default();

        let vertices: Vec<Vertex> = positions
            .enumerate()
            .map(|(i, p)| {
                let wp = world.transform_point3(Vec3::from_array(p));
                let wn = normals
                    .get(i)
                    .map(|n| {
                        normal_mat
                            .transform_vector3(Vec3::from_array(*n))
                            .normalize_or_zero()
                            .to_array()
                    })
                    .unwrap_or([0.0, 0.0, 0.0]);
                let uv = uvs.get(i).copied().unwrap_or([0.0, 0.0]);
                Vertex {
                    position: wp.to_array(),
                    normal: wn,
                    uv,
                }
            })
            .collect();

        let indices: Vec<u32> = reader
            .read_indices()
            .map(|ind| ind.into_u32().collect())
            .unwrap_or_else(|| (0..vertices.len() as u32).collect());

        let id = format!("mesh_{}", *counter);
        *counter += 1;
        out.push(MeshData {
            id,
            name: name.to_string(),
            role: MeshRole::Other,
            vertices,
            indices,
            volume_mm3: 0.0,
        });
    }
}

fn load_obj(path: &Path, cancel: &AtomicBool) -> Result<Scene, IoError> {
    let opts = tobj::LoadOptions {
        triangulate: true,
        single_index: true,
        ..Default::default()
    };
    let (models, mats_res) = tobj::load_obj(path, &opts).map_err(|e| IoError::Parse {
        path: path.display().to_string(),
        message: e.to_string(),
    })?;
    let mats = mats_res.unwrap_or_default();
    let mut meshes = Vec::with_capacity(models.len());
    for (i, model) in models.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(IoError::Cancelled);
        }
        let m = model.mesh;
        let vcount = m.positions.len() / 3;
        let mut vertices = Vec::with_capacity(vcount);
        for v in 0..vcount {
            let position = [m.positions[v * 3], m.positions[v * 3 + 1], m.positions[v * 3 + 2]];
            let normal = if m.normals.len() >= (v + 1) * 3 {
                [m.normals[v * 3], m.normals[v * 3 + 1], m.normals[v * 3 + 2]]
            } else {
                [0.0; 3]
            };
            let uv = if m.texcoords.len() >= (v + 1) * 2 {
                [m.texcoords[v * 2], m.texcoords[v * 2 + 1]]
            } else {
                [0.0; 2]
            };
            vertices.push(Vertex {
                position,
                normal,
                uv,
            });
        }
        let mat_name = m
            .material_id
            .and_then(|id| mats.get(id))
            .map(|mat| mat.name.as_str())
            .unwrap_or("");
        let role = if !mat_name.is_empty() {
            let probe = MeshData {
                id: String::new(),
                name: mat_name.into(),
                role: MeshRole::Other,
                vertices: Vec::new(),
                indices: Vec::new(),
                volume_mm3: 0.0,
            };
            let by_name = crate::normalize::detect_mesh_role(&model.name, &probe);
            if by_name == MeshRole::Gem {
                MeshRole::Gem
            } else {
                crate::normalize::detect_mesh_role(mat_name, &probe)
            }
        } else {
            MeshRole::Other
        };
        meshes.push(MeshData {
            id: format!("mesh_{i}"),
            name: model.name,
            role,
            vertices,
            indices: m.indices,
            volume_mm3: 0.0,
        });
    }
    Ok(Scene::from_meshes(file_stem(path), meshes))
}

fn load_stl(path: &Path, cancel: &AtomicBool) -> Result<Scene, IoError> {
    let file = File::open(path).map_err(|e| IoError::Read {
        path: path.display().to_string(),
        message: e.to_string(),
    })?;
    let mut reader = BufReader::new(file);
    let stl = stl_io::read_stl(&mut reader).map_err(|e| IoError::Parse {
        path: path.display().to_string(),
        message: e.to_string(),
    })?;
    let mut vertices = Vec::with_capacity(stl.faces.len() * 3);
    let mut indices = Vec::with_capacity(stl.faces.len() * 3);
    for (fi, face) in stl.faces.iter().enumerate() {
        if fi % 4096 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(IoError::Cancelled);
        }
        let n = [face.normal[0], face.normal[1], face.normal[2]];
        let base = vertices.len() as u32;
        for vi in &face.vertices {
            let Some(p) = stl.vertices.get(*vi) else {
                return Err(IoError::Parse {
                    path: path.display().to_string(),
                    message: "STL face references out-of-range vertex index".into(),
                });
            };
            vertices.push(Vertex {
                position: [p[0], p[1], p[2]],
                normal: n,
                uv: [0.0, 0.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    let name = file_stem(path);
    Ok(Scene::from_meshes(
        name.clone(),
        vec![MeshData {
            id: "mesh_0".into(),
            name,
            role: MeshRole::Other,
            vertices,
            indices,
            volume_mm3: 0.0,
        }],
    ))
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Model".into())
}
