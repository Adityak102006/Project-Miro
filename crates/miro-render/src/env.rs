//! Procedural and file-loaded (`.hdr`) studio environment cubemap generator
//! (RGBA16F with 7-level mip chain) plus lightweight binary disk caching.

use std::fs;
use std::path::Path;

use glam::Vec3;
use miro_core::StudioPreset;

pub const ENV_CUBE_SIZE: u32 = 256;
pub const ENV_MIP_COUNT: u32 = 7; // 256, 128, 64, 32, 16, 8, 4
const CACHE_MAGIC: &[u8; 8] = b"MIROENV2";

/// Generated cubemap ready to upload to a `wgpu::Texture`.
/// Layout: `mips[mip][face]` contains `size * size * 4` IEEE-754 half-floats (`u16`).
pub struct GeneratedCubemap {
    pub preset: StudioPreset,
    pub base_size: u32,
    pub mip_count: u32,
    pub mips: Vec<[Vec<u16>; 6]>,
    pub bg_color_linear: [f32; 3],
    pub floor_color_linear: [f32; 3],
}

/// Generate a cubemap from an equirectangular Radiance `.hdr` file on disk.
pub fn generate_cubemap_from_hdr(path: &Path) -> Result<GeneratedCubemap, String> {
    let img = image::ImageReader::open(path)
        .map_err(|e| format!("open HDRI {}: {e}", path.display()))?
        .decode()
        .map_err(|e| format!("decode HDRI {}: {e}", path.display()))?
        .to_rgb32f();
    let w = img.width().max(1);
    let h = img.height().max(1);
    let sample_equirect = |dir: Vec3| -> Vec3 {
        let d = dir.normalize_or(Vec3::Y);
        let u = d.z.atan2(d.x) / std::f32::consts::TAU + 0.5;
        let v = 0.5 - d.y.clamp(-1.0, 1.0).asin() / std::f32::consts::PI;
        let px = ((u * w as f32) as u32).min(w - 1);
        let py = ((v * h as f32) as u32).min(h - 1);
        let p = img.get_pixel(px, py).0;
        Vec3::new(p[0].min(40.0), p[1].min(40.0), p[2].min(40.0))
    };

    let base = ENV_CUBE_SIZE as usize;
    let mut base_faces: [Vec<Vec3>; 6] = std::array::from_fn(|_| Vec::with_capacity(base * base));
    let mut avg = Vec3::ZERO;
    for (face_idx, buf) in base_faces.iter_mut().enumerate() {
        for y in 0..base {
            let v = (y as f32 + 0.5) / (base as f32) * 2.0 - 1.0;
            for x in 0..base {
                let u = (x as f32 + 0.5) / (base as f32) * 2.0 - 1.0;
                let c = sample_equirect(cube_face_dir(face_idx, u, v));
                avg += c;
                buf.push(c);
            }
        }
    }
    avg /= (base * base * 6) as f32;
    let bg = (avg * 0.20).clamp(Vec3::splat(0.015), Vec3::splat(0.32)).to_array();
    let floor = (avg * 0.14).clamp(Vec3::splat(0.018), Vec3::splat(0.24)).to_array();

    Ok(build_mip_chain(StudioPreset::Softbox, base_faces, bg, floor))
}

/// Save a generated cubemap mip chain to a binary cache file.
pub fn save_cubemap_cache(path: &Path, cube: &GeneratedCubemap) -> Result<u64, String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut out = Vec::new();
    out.extend_from_slice(CACHE_MAGIC);
    out.extend_from_slice(&cube.base_size.to_le_bytes());
    out.extend_from_slice(&cube.mip_count.to_le_bytes());
    for c in cube.bg_color_linear.iter().chain(&cube.floor_color_linear) {
        out.extend_from_slice(&c.to_le_bytes());
    }
    for faces in &cube.mips {
        for face in faces {
            out.extend_from_slice(&(face.len() as u32).to_le_bytes());
            for &val in face {
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
    }
    fs::write(path, &out).map_err(|e| e.to_string())?;
    Ok(out.len() as u64)
}

/// Load a cached cubemap mip chain from disk if present and valid.
pub fn load_cubemap_cache(path: &Path, preset: StudioPreset) -> Option<GeneratedCubemap> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < 8 + 8 + 24 || &bytes[0..8] != CACHE_MAGIC {
        return None;
    }
    let mut off = 8usize;
    let take_u32 = |b: &[u8], o: &mut usize| -> Option<u32> {
        let s = b.get(*o..*o + 4)?;
        *o += 4;
        Some(u32::from_le_bytes(s.try_into().ok()?))
    };
    let take_f32 = |b: &[u8], o: &mut usize| -> Option<f32> {
        let s = b.get(*o..*o + 4)?;
        *o += 4;
        Some(f32::from_le_bytes(s.try_into().ok()?))
    };
    let base_size = take_u32(&bytes, &mut off)?;
    let mip_count = take_u32(&bytes, &mut off)?;
    if base_size != ENV_CUBE_SIZE || mip_count != ENV_MIP_COUNT {
        return None;
    }
    let bg_color_linear = [
        take_f32(&bytes, &mut off)?,
        take_f32(&bytes, &mut off)?,
        take_f32(&bytes, &mut off)?,
    ];
    let floor_color_linear = [
        take_f32(&bytes, &mut off)?,
        take_f32(&bytes, &mut off)?,
        take_f32(&bytes, &mut off)?,
    ];
    let mut mips = Vec::with_capacity(mip_count as usize);
    for _ in 0..mip_count {
        let mut faces: [Vec<u16>; 6] = std::array::from_fn(|_| Vec::new());
        for face in &mut faces {
            let count = take_u32(&bytes, &mut off)? as usize;
            let byte_len = count.checked_mul(2)?;
            let slice = bytes.get(off..off + byte_len)?;
            off += byte_len;
            *face = slice
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
        }
        mips.push(faces);
    }
    Some(GeneratedCubemap {
        preset,
        base_size,
        mip_count,
        mips,
        bg_color_linear,
        floor_color_linear,
    })
}

pub fn generate_studio_cubemap(preset: StudioPreset) -> GeneratedCubemap {
    let base = ENV_CUBE_SIZE as usize;
    let mut base_faces_f32: [Vec<Vec3>; 6] = std::array::from_fn(|_| Vec::with_capacity(base * base));

    for (face_idx, buf) in base_faces_f32.iter_mut().enumerate() {
        for y in 0..base {
            let v = (y as f32 + 0.5) / (base as f32) * 2.0 - 1.0;
            for x in 0..base {
                let u = (x as f32 + 0.5) / (base as f32) * 2.0 - 1.0;
                let dir = cube_face_dir(face_idx, u, v).normalize();
                buf.push(sample_studio(preset, dir));
            }
        }
    }

    let (bg_color_linear, floor_color_linear) = match preset {
        StudioPreset::Softbox => ([0.028, 0.031, 0.038], [0.044, 0.048, 0.056]),
        StudioPreset::JewelryStore => ([0.036, 0.030, 0.026], [0.056, 0.047, 0.040]),
        StudioPreset::Outdoor => ([0.11, 0.16, 0.25], [0.085, 0.092, 0.105]),
        StudioPreset::DarkLuxury => ([0.008, 0.009, 0.013], [0.015, 0.017, 0.023]),
    };

    build_mip_chain(preset, base_faces_f32, bg_color_linear, floor_color_linear)
}

fn build_mip_chain(
    preset: StudioPreset,
    base_faces_f32: [Vec<Vec3>; 6],
    bg_color_linear: [f32; 3],
    floor_color_linear: [f32; 3],
) -> GeneratedCubemap {
    let mut mips = Vec::with_capacity(ENV_MIP_COUNT as usize);
    let mut prev = base_faces_f32;
    let mut size = ENV_CUBE_SIZE as usize;

    for mip in 0..ENV_MIP_COUNT {
        let mut encoded: [Vec<u16>; 6] = std::array::from_fn(|_| Vec::with_capacity(size * size * 4));
        for face in 0..6 {
            for c in &prev[face] {
                encoded[face].push(f32_to_f16(c.x.max(0.0)));
                encoded[face].push(f32_to_f16(c.y.max(0.0)));
                encoded[face].push(f32_to_f16(c.z.max(0.0)));
                encoded[face].push(f32_to_f16(1.0));
            }
        }
        mips.push(encoded);

        if mip + 1 < ENV_MIP_COUNT {
            let next_size = (size / 2).max(1);
            let mut next: [Vec<Vec3>; 6] =
                std::array::from_fn(|_| Vec::with_capacity(next_size * next_size));
            // Progressive Gaussian-like tent filter approximates roughness prefiltering smoothly.
            for face in 0..6 {
                for y in 0..next_size {
                    for x in 0..next_size {
                        let sx = (x * 2).min(size - 1);
                        let sy = (y * 2).min(size - 1);
                        let mut sum = Vec3::ZERO;
                        let mut weight = 0.0f32;
                        for dy in -2i32..=3 {
                            for dx in -2i32..=3 {
                                let ix = (sx as i32 + dx).clamp(0, size as i32 - 1) as usize;
                                let iy = (sy as i32 + dy).clamp(0, size as i32 - 1) as usize;
                                let fx = (dx as f32) - 0.5;
                                let fy = (dy as f32) - 0.5;
                                let w = (-0.38 * (fx * fx + fy * fy)).exp();
                                sum += prev[face][iy * size + ix] * w;
                                weight += w;
                            }
                        }
                        next[face].push(sum / weight.max(1e-5));
                    }
                }
            }
            prev = next;
            size = next_size;
        }
    }

    GeneratedCubemap {
        preset,
        base_size: ENV_CUBE_SIZE,
        mip_count: ENV_MIP_COUNT,
        mips,
        bg_color_linear,
        floor_color_linear,
    }
}

/// Convert cubemap face index (+X,-X,+Y,-Y,+Z,-Z) and NDC (u,v) in [-1,1] to direction.
fn cube_face_dir(face: usize, u: f32, v: f32) -> Vec3 {
    match face {
        0 => Vec3::new(1.0, -v, -u),  // +X
        1 => Vec3::new(-1.0, -v, u),  // -X
        2 => Vec3::new(u, 1.0, v),    // +Y
        3 => Vec3::new(u, -1.0, -v),  // -Y
        4 => Vec3::new(u, -v, 1.0),   // +Z
        _ => Vec3::new(-u, -v, -1.0), // -Z
    }
}

fn sample_studio(preset: StudioPreset, d: Vec3) -> Vec3 {
    let up = d.y.clamp(-1.0, 1.0);
    let az = d.z.atan2(d.x);
    match preset {
        StudioPreset::Softbox => {
            // Luxury jewelry light tent: warm/neutral dome with crisp black negative-fill
            // flags and sharp overhead/side strip softboxes so polished gold & diamonds gleam.
            let mut c = Vec3::new(0.24, 0.255, 0.285) * (0.45 + 0.55 * up.max(0.0));
            if up < 0.0 {
                c = Vec3::new(0.11, 0.115, 0.128) * (0.75 + 0.45 * (1.0 + up));
            }
            // Negative-fill dark flags for sculpted metallic gradients & high facet contrast
            let horizon_flag = (1.0 - (up - 0.06).abs() * 3.8).clamp(0.0, 1.0);
            let side_flag = (az * 2.0).cos().max(0.0).powf(3.0) * (1.0 - up.abs()).clamp(0.0, 1.0);
            c *= 1.0 - 0.78 * horizon_flag;
            c *= 1.0 - 0.60 * side_flag;

            // Main overhead diffuser
            c += softbox_panel(d, Vec3::new(0.0, 0.98, 0.16).normalize(), 0.58, 0.26, 0.08)
                * Vec3::new(4.2, 4.1, 3.95);
            // Warm key strip (sculpts gold midtones)
            c += softbox_panel(d, Vec3::new(-0.80, 0.46, 0.39).normalize(), 0.20, 0.54, 0.06)
                * Vec3::new(5.2, 4.65, 3.85);
            // Cool fill strip (creates crisp gold/platinum separation)
            c += softbox_panel(d, Vec3::new(0.84, 0.34, -0.42).normalize(), 0.20, 0.48, 0.06)
                * Vec3::new(3.2, 3.7, 4.7);
            // Razor back rim light
            c += softbox_panel(d, Vec3::new(0.18, 0.66, -0.73).normalize(), 0.50, 0.10, 0.04)
                * Vec3::new(7.4, 7.2, 7.6);
            // High-intensity pinlights for crisp diamond scintillation & HDR bloom peaks
            c += spot(d, Vec3::new(0.40, 0.86, 0.30).normalize(), 0.993, 22.0)
                * Vec3::new(1.0, 0.98, 0.95);
            c += spot(d, Vec3::new(-0.56, 0.72, -0.40).normalize(), 0.994, 20.0)
                * Vec3::new(0.92, 0.96, 1.0);
            c += spot(d, Vec3::new(0.06, 0.70, 0.71).normalize(), 0.994, 18.0)
                * Vec3::new(1.0, 0.95, 0.88);
            c += spot(d, Vec3::new(-0.22, 0.91, 0.35).normalize(), 0.995, 24.0)
                * Vec3::new(1.0, 1.0, 1.0);
            c
        }
        StudioPreset::JewelryStore => {
            let mut c = Vec3::new(0.16, 0.14, 0.115) * (0.38 + 0.62 * up.max(0.0));
            if up < 0.0 {
                c = Vec3::new(0.05, 0.045, 0.04);
            }
            // Ring of crisp ceiling halogen spotlights for intense diamond fire
            for i in 0..10 {
                let a = (i as f32) * std::f32::consts::TAU / 10.0;
                let ldir = Vec3::new(a.cos() * 0.64, 0.74, a.sin() * 0.64).normalize();
                let tint = if i % 2 == 0 {
                    Vec3::new(1.0, 0.93, 0.80)
                } else {
                    Vec3::new(0.93, 0.97, 1.0)
                };
                c += spot(d, ldir, 0.993, 21.0) * tint;
            }
            c += softbox_panel(d, Vec3::new(0.0, 0.97, 0.20).normalize(), 0.44, 0.18, 0.06)
                * Vec3::new(4.2, 3.85, 3.3);
            c
        }
        StudioPreset::Outdoor => {
            let sky_t = up.max(0.0).powf(0.52);
            let mut c = Vec3::new(0.42, 0.56, 0.78).lerp(Vec3::new(0.12, 0.32, 0.78), sky_t);
            if up < 0.0 {
                c = Vec3::new(0.16, 0.15, 0.14).lerp(Vec3::new(0.07, 0.075, 0.08), (-up).sqrt());
            }
            let sun = Vec3::new(0.55, 0.68, 0.48).normalize();
            c += spot(d, sun, 0.997, 28.0) * Vec3::new(1.0, 0.93, 0.80);
            c += spot(d, sun, 0.92, 1.4) * Vec3::new(1.0, 0.92, 0.78);
            let horizon = (1.0 - up.abs()).powf(6.0);
            c += Vec3::new(0.52, 0.48, 0.42) * horizon;
            c
        }
        StudioPreset::DarkLuxury => {
            let mut c = Vec3::new(0.010, 0.012, 0.017) * (0.35 + 0.65 * up.max(0.0));
            // Razor-sharp strip lights for dramatic obsidian-studio photography
            c += softbox_panel(d, Vec3::new(-0.74, 0.56, 0.37).normalize(), 0.075, 0.64, 0.03)
                * Vec3::new(11.5, 10.6, 9.2);
            c += softbox_panel(d, Vec3::new(0.76, 0.40, -0.51).normalize(), 0.070, 0.54, 0.03)
                * Vec3::new(8.8, 9.5, 11.2);
            c += softbox_panel(d, Vec3::new(0.0, 0.98, -0.18).normalize(), 0.56, 0.06, 0.025)
                * Vec3::new(12.5, 12.1, 11.6);
            c += spot(d, Vec3::new(0.32, 0.88, 0.36).normalize(), 0.995, 26.0)
                * Vec3::new(1.0, 0.97, 0.90);
            c += spot(d, Vec3::new(-0.42, 0.78, -0.46).normalize(), 0.995, 22.0)
                * Vec3::new(0.90, 0.95, 1.0);
            c
        }
    }
}

fn softbox_panel(dir: Vec3, center: Vec3, half_w: f32, half_h: f32, softness: f32) -> f32 {
    let forward = dir.dot(center);
    if forward <= 0.05 {
        return 0.0;
    }
    let ref_up = if center.y.abs() > 0.92 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let right = center.cross(ref_up).normalize();
    let up = right.cross(center).normalize();
    let x = dir.dot(right).abs() / forward;
    let y = dir.dot(up).abs() / forward;
    let wx = smoothstep(half_w + softness, half_w, x);
    let wy = smoothstep(half_h + softness, half_h, y);
    wx * wy
}

fn spot(dir: Vec3, center: Vec3, threshold: f32, intensity: f32) -> f32 {
    let d = dir.dot(center).max(0.0);
    smoothstep(threshold, 1.0, d) * intensity
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Minimal IEEE-754 binary32 -> binary16 encoder (avoids adding the `half` crate).
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7bff;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        return sign | ((m + 0x0000_1000) >> 13) as u16;
    }
    sign | ((new_exp as u16) << 10) | ((mant + 0x0000_1000) >> 13) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_all_studio_presets_with_expected_mip_sizes() {
        for preset in StudioPreset::ALL {
            let cube = generate_studio_cubemap(preset);
            assert_eq!(cube.mips.len(), ENV_MIP_COUNT as usize);
            assert_eq!(
                cube.mips[0][0].len(),
                (ENV_CUBE_SIZE * ENV_CUBE_SIZE * 4) as usize
            );
        }
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);

        let path = std::env::temp_dir().join("miro_env_cache_test.bin");
        let cube = generate_studio_cubemap(StudioPreset::DarkLuxury);
        assert!(save_cubemap_cache(&path, &cube).unwrap() > 100);
        let loaded = load_cubemap_cache(&path, StudioPreset::DarkLuxury).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.base_size, cube.base_size);
        assert_eq!(loaded.mips[0][0], cube.mips[0][0]);
    }
}
