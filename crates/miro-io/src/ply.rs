//! Minimal pure-Rust PLY loader (ASCII, binary little-endian, and binary big-endian).
//! Avoids depending on unmaintained `ply-rs 0.1`.

use std::io::BufRead;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use miro_core::{MeshData, MeshRole, Vertex};

use crate::IoError;

const MAX_PLY_FILE_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Clone, Copy)]
enum PlyFormat {
    Ascii,
    BinaryLe,
    BinaryBe,
}

#[derive(Clone, Copy)]
enum PropType {
    F32,
    F64,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
}

impl PropType {
    fn from_str(s: &str) -> Option<Self> {
        match s {
            "float" | "float32" => Some(Self::F32),
            "double" | "float64" => Some(Self::F64),
            "char" | "int8" => Some(Self::I8),
            "uchar" | "uint8" => Some(Self::U8),
            "short" | "int16" => Some(Self::I16),
            "ushort" | "uint16" => Some(Self::U16),
            "int" | "int32" => Some(Self::I32),
            "uint" | "uint32" => Some(Self::U32),
            _ => None,
        }
    }

    fn read_bin(self, bytes: &[u8], off: &mut usize, big_endian: bool) -> Option<f64> {
        let take = |n: usize, off: &mut usize| -> Option<&[u8]> {
            let end = off.checked_add(n)?;
            let slice = bytes.get(*off..end)?;
            *off = end;
            Some(slice)
        };
        let v = match (self, big_endian) {
            (Self::F32, false) => f32::from_le_bytes(take(4, off)?.try_into().ok()?) as f64,
            (Self::F32, true) => f32::from_be_bytes(take(4, off)?.try_into().ok()?) as f64,
            (Self::F64, false) => f64::from_le_bytes(take(8, off)?.try_into().ok()?),
            (Self::F64, true) => f64::from_be_bytes(take(8, off)?.try_into().ok()?),
            (Self::I8, _) => take(1, off)?[0] as i8 as f64,
            (Self::U8, _) => take(1, off)?[0] as f64,
            (Self::I16, false) => i16::from_le_bytes(take(2, off)?.try_into().ok()?) as f64,
            (Self::I16, true) => i16::from_be_bytes(take(2, off)?.try_into().ok()?) as f64,
            (Self::U16, false) => u16::from_le_bytes(take(2, off)?.try_into().ok()?) as f64,
            (Self::U16, true) => u16::from_be_bytes(take(2, off)?.try_into().ok()?) as f64,
            (Self::I32, false) => i32::from_le_bytes(take(4, off)?.try_into().ok()?) as f64,
            (Self::I32, true) => i32::from_be_bytes(take(4, off)?.try_into().ok()?) as f64,
            (Self::U32, false) => u32::from_le_bytes(take(4, off)?.try_into().ok()?) as f64,
            (Self::U32, true) => u32::from_be_bytes(take(4, off)?.try_into().ok()?) as f64,
        };
        Some(v)
    }
}

pub fn load_ply_mesh(path: &Path, cancel: &AtomicBool) -> Result<MeshData, IoError> {
    let meta = std::fs::metadata(path).map_err(|e| IoError::Read {
        path: path.display().to_string(),
        message: e.to_string(),
    })?;
    if meta.len() > MAX_PLY_FILE_BYTES {
        return Err(IoError::Read {
            path: path.display().to_string(),
            message: format!("file exceeds {} MiB limit", MAX_PLY_FILE_BYTES / (1024 * 1024)),
        });
    }
    let raw = std::fs::read(path).map_err(|e| IoError::Read {
        path: path.display().to_string(),
        message: e.to_string(),
    })?;
    let mut cursor = std::io::Cursor::new(raw.as_slice());
    let mut format = None;
    let mut vertex_count = 0usize;
    let mut face_count = 0usize;
    let mut in_vertex = false;
    let mut in_face = false;
    let mut vertex_props: Vec<(String, PropType)> = Vec::new();
    let mut face_len_ty = PropType::U8;
    let mut face_idx_ty = PropType::I32;

    let mut line = String::new();
    loop {
        line.clear();
        let n = cursor.read_line(&mut line).map_err(|e| IoError::Parse {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        if n == 0 {
            return Err(IoError::Parse {
                path: path.display().to_string(),
                message: "unexpected EOF in PLY header".into(),
            });
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() || parts[0] == "comment" || parts[0] == "obj_info" {
            continue;
        }
        match parts[0] {
            "ply" => {}
            "format" => {
                format = match parts.get(1).copied() {
                    Some("ascii") => Some(PlyFormat::Ascii),
                    Some("binary_little_endian") => Some(PlyFormat::BinaryLe),
                    Some("binary_big_endian") => Some(PlyFormat::BinaryBe),
                    Some(other) => {
                        return Err(IoError::Parse {
                            path: path.display().to_string(),
                            message: format!("unsupported PLY format `{other}`"),
                        });
                    }
                    None => None,
                };
            }
            "element" => {
                in_vertex = parts.get(1) == Some(&"vertex");
                in_face = parts.get(1) == Some(&"face");
                if in_vertex {
                    vertex_count = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
                } else if in_face {
                    face_count = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
                }
            }
            "property" if in_vertex && parts.len() >= 3 => {
                let ty = PropType::from_str(parts[1]).ok_or_else(|| IoError::Parse {
                    path: path.display().to_string(),
                    message: format!("unsupported vertex property type `{}`", parts[1]),
                })?;
                vertex_props.push((parts[2].to_string(), ty));
            }
            "property" if in_face && parts.get(1) == Some(&"list") && parts.len() >= 5 => {
                face_len_ty = PropType::from_str(parts[2]).unwrap_or(PropType::U8);
                face_idx_ty = PropType::from_str(parts[3]).unwrap_or(PropType::I32);
            }
            "end_header" => break,
            _ => {}
        }
    }

    let format = format.ok_or_else(|| IoError::Parse {
        path: path.display().to_string(),
        message: "missing PLY format header".into(),
    })?;
    let body_offset = cursor.position() as usize;
    let body = &raw[body_offset..];

    let idx_of = |names: &[&str]| vertex_props.iter().position(|(n, _)| names.contains(&n.as_str()));
    let ix = idx_of(&["x"]).ok_or_else(|| IoError::Parse {
        path: path.display().to_string(),
        message: "PLY vertex element missing `x` property".into(),
    })?;
    let iy = idx_of(&["y"]).ok_or_else(|| IoError::Parse {
        path: path.display().to_string(),
        message: "PLY vertex element missing `y` property".into(),
    })?;
    let iz = idx_of(&["z"]).ok_or_else(|| IoError::Parse {
        path: path.display().to_string(),
        message: "PLY vertex element missing `z` property".into(),
    })?;
    let inx = idx_of(&["nx"]);
    let iny = idx_of(&["ny"]);
    let inz = idx_of(&["nz"]);
    let iu = idx_of(&["s", "u", "texture_u"]);
    let iv = idx_of(&["t", "v", "texture_v"]);

    let mut vertices = Vec::with_capacity(vertex_count);
    let mut indices = Vec::with_capacity(face_count * 3);

    match format {
        PlyFormat::Ascii => {
            let text = std::str::from_utf8(body).map_err(|e| IoError::Parse {
                path: path.display().to_string(),
                message: e.to_string(),
            })?;
            let mut lines = text.lines().filter(|l| !l.trim().is_empty());
            for vi in 0..vertex_count {
                if vi % 4096 == 0 && cancel.load(Ordering::Relaxed) {
                    return Err(IoError::Cancelled);
                }
                let Some(l) = lines.next() else {
                    break;
                };
                let vals: Vec<f32> = l
                    .split_whitespace()
                    .filter_map(|t| t.parse::<f32>().ok())
                    .collect();
                if vals.len() < vertex_props.len() {
                    return Err(IoError::Parse {
                        path: path.display().to_string(),
                        message: "truncated ASCII PLY vertex line".into(),
                    });
                }
                vertices.push(Vertex {
                    position: [vals[ix], vals[iy], vals[iz]],
                    normal: [
                        inx.map(|i| vals[i]).unwrap_or(0.0),
                        iny.map(|i| vals[i]).unwrap_or(0.0),
                        inz.map(|i| vals[i]).unwrap_or(0.0),
                    ],
                    uv: [
                        iu.map(|i| vals[i]).unwrap_or(0.0),
                        iv.map(|i| vals[i]).unwrap_or(0.0),
                    ],
                });
            }
            for fi in 0..face_count {
                if fi % 4096 == 0 && cancel.load(Ordering::Relaxed) {
                    return Err(IoError::Cancelled);
                }
                let Some(l) = lines.next() else {
                    break;
                };
                let toks: Vec<&str> = l.split_whitespace().collect();
                if toks.len() < 4 {
                    continue;
                }
                let n: usize = toks[0].parse().unwrap_or(0);
                if n < 3 || toks.len() < n + 1 {
                    continue;
                }
                let face: Vec<u32> = toks[1..=n].iter().filter_map(|s| s.parse().ok()).collect();
                if face.len() != n || face.iter().any(|&i| i as usize >= vertices.len()) {
                    continue;
                }
                for k in 1..(face.len() - 1) {
                    indices.extend_from_slice(&[face[0], face[k], face[k + 1]]);
                }
            }
        }
        PlyFormat::BinaryLe | PlyFormat::BinaryBe => {
            let big_endian = matches!(format, PlyFormat::BinaryBe);
            let mut off = 0usize;
            for vi in 0..vertex_count {
                if vi % 4096 == 0 && cancel.load(Ordering::Relaxed) {
                    return Err(IoError::Cancelled);
                }
                let mut vals = vec![0.0f32; vertex_props.len()];
                for (slot, (_, ty)) in vals.iter_mut().zip(&vertex_props) {
                    *slot = ty.read_bin(body, &mut off, big_endian).ok_or_else(|| IoError::Parse {
                        path: path.display().to_string(),
                        message: "truncated binary PLY vertex".into(),
                    })? as f32;
                }
                vertices.push(Vertex {
                    position: [vals[ix], vals[iy], vals[iz]],
                    normal: [
                        inx.map(|i| vals[i]).unwrap_or(0.0),
                        iny.map(|i| vals[i]).unwrap_or(0.0),
                        inz.map(|i| vals[i]).unwrap_or(0.0),
                    ],
                    uv: [
                        iu.map(|i| vals[i]).unwrap_or(0.0),
                        iv.map(|i| vals[i]).unwrap_or(0.0),
                    ],
                });
            }
            for fi in 0..face_count {
                if fi % 4096 == 0 && cancel.load(Ordering::Relaxed) {
                    return Err(IoError::Cancelled);
                }
                let n = face_len_ty
                    .read_bin(body, &mut off, big_endian)
                    .ok_or_else(|| IoError::Parse {
                        path: path.display().to_string(),
                        message: "truncated binary PLY face count".into(),
                    })? as usize;
                let mut face = Vec::with_capacity(n.min(64));
                for _ in 0..n {
                    let idx = face_idx_ty
                        .read_bin(body, &mut off, big_endian)
                        .ok_or_else(|| IoError::Parse {
                            path: path.display().to_string(),
                            message: "truncated binary PLY face index".into(),
                        })? as u32;
                    face.push(idx);
                }
                if face.iter().any(|&i| i as usize >= vertices.len()) {
                    continue;
                }
                for k in 1..face.len().saturating_sub(1) {
                    indices.extend_from_slice(&[face[0], face[k], face[k + 1]]);
                }
            }
        }
    }

    let name = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "PLY mesh".into());
    Ok(MeshData {
        id: name.clone(),
        name,
        role: MeshRole::Other,
        vertices,
        indices,
        volume_mm3: 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_ascii_ply_quad() {
        let dir = std::env::temp_dir();
        let path = dir.join("miro_test_quad.ply");
        let content = "\
ply
format ascii 1.0
element vertex 4
property float x
property float y
property float z
element face 1
property list uchar int vertex_indices
end_header
0 0 0
1 0 0
1 1 0
0 1 0
4 0 1 2 3
";
        std::fs::write(&path, content).unwrap();
        let mesh = load_ply_mesh(&path, &AtomicBool::new(false)).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.indices.len(), 6);
    }
}
