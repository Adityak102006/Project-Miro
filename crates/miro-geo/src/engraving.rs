//! Pure-Rust band engraving relief mesh generator using compact 5x7 stroke glyphs.
//!
//! shortcut: uses built-in uppercase/digit 5x7 vector blocks to avoid adding `ttf-parser`
//! before custom font-outline extrusion is needed.

use glam::Vec3;
use miro_core::{MeshData, MeshRole, Vertex};

use crate::band::EngravingSide;

/// Build raised/recessed micro-relief lettering wrapped along a cylindrical band surface.
pub fn build_engraving_mesh(
    text: &str,
    font_size_mm: f32,
    depth_mm: f32,
    side: EngravingSide,
    inner_radius: f32,
    outer_radius: f32,
    center_y: f32,
) -> Option<MeshData> {
    let clean: Vec<char> = text.trim().chars().take(32).collect();
    if clean.is_empty() || font_size_mm <= 0.2 || depth_mm <= 0.01 {
        return None;
    }

    let (radius, radial_sign) = match side {
        EngravingSide::Inside => (inner_radius + 0.02, 1.0f32),
        EngravingSide::Outside => (outer_radius - 0.02, -1.0f32),
    };
    let pixel_h = font_size_mm / 7.0;
    let pixel_w = pixel_h * 0.9;
    let glyph_adv = pixel_w * 6.0;
    let total_arc = glyph_adv * clean.len() as f32;
    let d_theta_per_mm = 1.0 / radius.max(2.0);
    let start_arc = -total_arc * 0.5;
    let base_angle = match side {
        EngravingSide::Inside => -std::f32::consts::FRAC_PI_2,
        EngravingSide::Outside => std::f32::consts::FRAC_PI_2,
    };

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for (gi, ch) in clean.iter().enumerate() {
        let rows = glyph_5x7(*ch);
        let gx = start_arc + gi as f32 * glyph_adv;
        for (row_idx, bits) in rows.iter().enumerate() {
            for col in 0..5usize {
                if (bits >> (4 - col)) & 1 == 0 {
                    continue;
                }
                let arc0 = gx + col as f32 * pixel_w;
                let arc1 = arc0 + pixel_w * 0.94;
                let z0 = ((row_idx as f32) - 3.5) * pixel_h;
                let z1 = z0 + pixel_h * 0.94;
                let t0 = base_angle + arc0 * d_theta_per_mm;
                let t1 = base_angle + arc1 * d_theta_per_mm;
                let r_inner = radius - depth_mm * radial_sign;
                let r_outer = radius;
                append_arc_box(
                    &mut vertices,
                    &mut indices,
                    center_y,
                    r_inner.min(r_outer),
                    r_inner.max(r_outer),
                    t0,
                    t1,
                    z0,
                    z1,
                );
            }
        }
    }

    if indices.is_empty() {
        return None;
    }
    Some(MeshData {
        id: "engraving".into(),
        name: "Engraving".into(),
        role: MeshRole::Metal,
        vertices,
        indices,
        volume_mm3: 0.0,
    })
}

#[allow(clippy::too_many_arguments)]
fn append_arc_box(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    center_y: f32,
    r0: f32,
    r1: f32,
    t0: f32,
    t1: f32,
    z0: f32,
    z1: f32,
) {
    let pt = |r: f32, t: f32, z: f32| Vec3::new(r * t.cos(), center_y + r * t.sin(), z);
    let c000 = pt(r0, t0, z0);
    let c100 = pt(r1, t0, z0);
    let c110 = pt(r1, t1, z0);
    let c010 = pt(r0, t1, z0);
    let c001 = pt(r0, t0, z1);
    let c101 = pt(r1, t0, z1);
    let c111 = pt(r1, t1, z1);
    let c011 = pt(r0, t1, z1);

    let quad = |v: &mut Vec<Vertex>, ix: &mut Vec<u32>, a: Vec3, b: Vec3, c: Vec3, d: Vec3| {
        let n = (b - a).cross(c - a).normalize_or(Vec3::Y).to_array();
        let base = v.len() as u32;
        for p in [a, b, c, d] {
            v.push(Vertex {
                position: p.to_array(),
                normal: n,
                uv: [0.0, 0.0],
            });
        }
        ix.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    quad(vertices, indices, c100, c110, c111, c101); // outer
    quad(vertices, indices, c010, c000, c001, c011); // inner
    quad(vertices, indices, c001, c101, c111, c011); // +Z
    quad(vertices, indices, c010, c110, c100, c000); // -Z
    quad(vertices, indices, c000, c100, c101, c001); // -theta
    quad(vertices, indices, c110, c010, c011, c111); // +theta
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b10000, 0b11110, 0b00001, 0b00001, 0b11110],
        '6' => [0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        '&' => [0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101],
        ' ' => [0; 7],
        _ => [0b00000, 0b01010, 0b11111, 0b11111, 0b01110, 0b00100, 0b00000], // heart fallback
    }
}
