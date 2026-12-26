//! Procedural HDR studio environment cubemap generator (RGBA16F with mip chain).

use glam::Vec3;
use miro_core::StudioPreset;

pub const ENV_CUBE_SIZE: u32 = 128;
pub const ENV_MIP_COUNT: u32 = 6; // 128, 64, 32, 16, 8, 4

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

    let mut mips = Vec::with_capacity(ENV_MIP_COUNT as usize);
    let mut prev = base_faces_f32;
    let mut size = base;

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
            for face in 0..6 {
                for y in 0..next_size {
                    for x in 0..next_size {
                        // Simple box downsample + gentle cross-pixel blur per mip level
                        // to approximate roughness prefiltering cheaply on CPU.
                        let sx = (x * 2).min(size - 1);
                        let sy = (y * 2).min(size - 1);
                        let mut sum = Vec3::ZERO;
                        let mut weight = 0.0f32;
                        for dy in -1i32..=2 {
                            for dx in -1i32..=2 {
                                let ix = (sx as i32 + dx).clamp(0, size as i32 - 1) as usize;
                                let iy = (sy as i32 + dy).clamp(0, size as i32 - 1) as usize;
                                let w = if (dx == 0 || dx == 1) && (dy == 0 || dy == 1) {
                                    2.0
                                } else {
                                    0.75
                                };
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

    let (bg_color_linear, floor_color_linear) = match preset {
        StudioPreset::Softbox => ([0.045, 0.049, 0.058], [0.060, 0.064, 0.072]),
        StudioPreset::JewelryStore => ([0.055, 0.048, 0.042], [0.075, 0.066, 0.058]),
        StudioPreset::Outdoor => ([0.11, 0.16, 0.24], [0.09, 0.095, 0.105]),
        StudioPreset::DarkLuxury => ([0.012, 0.014, 0.018], [0.018, 0.020, 0.026]),
    };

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
    match preset {
        StudioPreset::Softbox => {
            // Balanced jewelry studio dome: warm wrap for gold midtones plus
            // deeper dark reflection bands so diamond facets pop with contrast.
            let mut c = Vec3::new(0.32, 0.34, 0.38) * (0.58 + 0.42 * up.max(0.0));
            if up < 0.0 {
                c = Vec3::new(0.18, 0.19, 0.21) * (0.85 + 0.35 * (1.0 + up));
            }
            let dark_band = (1.0 - (up - 0.10).abs() * 3.2).clamp(0.0, 1.0);
            c *= 1.0 - 0.72 * dark_band;
            c += softbox_panel(d, Vec3::new(0.0, 0.98, 0.18).normalize(), 0.62, 0.34, 0.16)
                * Vec3::new(3.8, 3.7, 3.6);
            c += softbox_panel(d, Vec3::new(-0.78, 0.48, 0.42).normalize(), 0.28, 0.56, 0.14)
                * Vec3::new(3.6, 3.3, 2.8);
            c += softbox_panel(d, Vec3::new(0.84, 0.36, -0.44).normalize(), 0.30, 0.48, 0.14)
                * Vec3::new(2.5, 2.8, 3.5);
            c += softbox_panel(d, Vec3::new(0.20, 0.65, -0.74).normalize(), 0.46, 0.14, 0.08)
                * Vec3::new(5.4, 5.3, 5.5);
            // Crisp pinlights for intense diamond fire & sparkle
            c += spot(d, Vec3::new(0.42, 0.85, 0.32).normalize(), 0.989, 14.0)
                * Vec3::new(1.0, 0.98, 0.95);
            c += spot(d, Vec3::new(-0.55, 0.72, -0.42).normalize(), 0.991, 13.0)
                * Vec3::new(0.90, 0.96, 1.0);
            c += spot(d, Vec3::new(0.05, 0.68, 0.73).normalize(), 0.991, 12.5)
                * Vec3::new(1.0, 0.95, 0.88);
            c
        }
        StudioPreset::JewelryStore => {
            let mut c = Vec3::new(0.22, 0.19, 0.16) * (0.45 + 0.55 * up.max(0.0));
            if up < 0.0 {
                c = Vec3::new(0.08, 0.07, 0.06);
            }
            // Ring of bright ceiling halogen spotlights for intense diamond fire
            for i in 0..8 {
                let a = (i as f32) * std::f32::consts::TAU / 8.0;
                let ldir = Vec3::new(a.cos() * 0.62, 0.76, a.sin() * 0.62).normalize();
                let tint = if i % 2 == 0 {
                    Vec3::new(1.0, 0.94, 0.84)
                } else {
                    Vec3::new(0.95, 0.97, 1.0)
                };
                c += spot(d, ldir, 0.986, 11.5) * tint;
            }
            c += softbox_panel(d, Vec3::new(0.0, 0.96, 0.25).normalize(), 0.45, 0.22, 0.10)
                * Vec3::new(3.4, 3.1, 2.7);
            c
        }
        StudioPreset::Outdoor => {
            let sky_t = up.max(0.0).powf(0.55);
            let mut c = Vec3::new(0.45, 0.56, 0.72).lerp(Vec3::new(0.16, 0.36, 0.78), sky_t);
            if up < 0.0 {
                c = Vec3::new(0.16, 0.15, 0.14).lerp(Vec3::new(0.08, 0.085, 0.09), (-up).sqrt());
            }
            // Bright sun
            let sun = Vec3::new(0.55, 0.68, 0.48).normalize();
            c += spot(d, sun, 0.994, 16.0) * Vec3::new(1.0, 0.93, 0.80);
            c += spot(d, sun, 0.93, 1.2) * Vec3::new(1.0, 0.92, 0.78);
            // Soft horizon glow
            let horizon = (1.0 - up.abs()).powf(6.0);
            c += Vec3::new(0.45, 0.42, 0.38) * horizon;
            c
        }
        StudioPreset::DarkLuxury => {
            let mut c = Vec3::new(0.015, 0.018, 0.024) * (0.4 + 0.6 * up.max(0.0));
            // Razor-sharp strip lights for dramatic dark-studio reflections
            c += softbox_panel(d, Vec3::new(-0.72, 0.58, 0.38).normalize(), 0.10, 0.62, 0.05)
                * Vec3::new(8.5, 8.0, 7.2);
            c += softbox_panel(d, Vec3::new(0.76, 0.42, -0.49).normalize(), 0.09, 0.52, 0.05)
                * Vec3::new(6.8, 7.2, 8.2);
            c += softbox_panel(d, Vec3::new(0.0, 0.98, -0.18).normalize(), 0.54, 0.08, 0.04)
                * Vec3::new(9.5, 9.2, 8.8);
            c += spot(d, Vec3::new(0.32, 0.88, 0.36).normalize(), 0.992, 13.0)
                * Vec3::new(1.0, 0.96, 0.88);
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
        // Inf or NaN
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7bff; // clamp to max finite f16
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
        // Sanity check known f16 encodings (0.0 and 1.0)
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
    }
}
