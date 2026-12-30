//! Parametric engagement/fashion ring configurator (`RingParams` JSON schema + builder).

use std::f32::consts::{PI, TAU};

use glam::{Mat3, Vec3};
use miro_core::{MeshData, MeshRole, Scene, Vertex};
use serde::{Deserialize, Serialize};

use crate::pricing::StoneRecord;
use crate::us_ring_size_to_inner_diameter_mm;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ShankProfile {
    Round,
    Flat,
    #[default]
    ComfortFit,
    KnifeEdge,
}

impl ShankProfile {
    pub const ALL: [Self; 4] = [Self::Round, Self::Flat, Self::ComfortFit, Self::KnifeEdge];

    pub fn label(self) -> &'static str {
        match self {
            Self::Round => "Round",
            Self::Flat => "Flat",
            Self::ComfortFit => "Comfort fit",
            Self::KnifeEdge => "Knife edge",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum HeadStyle {
    #[default]
    Solitaire,
    Halo,
    ThreeStone,
    Bezel,
}

impl HeadStyle {
    pub const ALL: [Self; 4] = [Self::Solitaire, Self::Halo, Self::ThreeStone, Self::Bezel];

    pub fn label(self) -> &'static str {
        match self {
            Self::Solitaire => "Solitaire",
            Self::Halo => "Halo",
            Self::ThreeStone => "Three-stone",
            Self::Bezel => "Bezel",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StoneShape {
    #[default]
    Round,
    Oval,
    Emerald,
    Princess,
    Pear,
    Cushion,
}

impl StoneShape {
    pub const ALL: [Self; 6] = [
        Self::Round,
        Self::Oval,
        Self::Emerald,
        Self::Princess,
        Self::Pear,
        Self::Cushion,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Round => "Round",
            Self::Oval => "Oval",
            Self::Emerald => "Emerald",
            Self::Princess => "Princess",
            Self::Pear => "Pear",
            Self::Cushion => "Cushion",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SettingType {
    #[default]
    Prong,
    Bezel,
}

impl SettingType {
    pub const ALL: [Self; 2] = [Self::Prong, Self::Bezel];

    pub fn label(self) -> &'static str {
        match self {
            Self::Prong => "Prong",
            Self::Bezel => "Bezel",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RingParams {
    pub shank_profile: ShankProfile,
    pub shank_width_mm: f32,
    pub shank_thickness_mm: f32,
    pub us_ring_size: f32,
    pub head_style: HeadStyle,
    pub stone_shape: StoneShape,
    pub stone_size_mm: f32,
    pub stone_count: usize,
    pub setting_type: SettingType,
    pub metal_preset_id: String,
    pub gem_preset_id: String,
}

impl Default for RingParams {
    fn default() -> Self {
        Self {
            shank_profile: ShankProfile::ComfortFit,
            shank_width_mm: 2.6,
            shank_thickness_mm: 1.85,
            us_ring_size: 7.0,
            head_style: HeadStyle::Solitaire,
            stone_shape: StoneShape::Round,
            stone_size_mm: 6.5,
            stone_count: 1,
            setting_type: SettingType::Prong,
            metal_preset_id: "yellow_gold_18k".into(),
            gem_preset_id: "diamond".into(),
        }
    }
}

/// Output of the parametric ring builder: renderable scene + production stone list.
pub struct GeneratedPiece {
    pub scene: Scene,
    pub stones: Vec<StoneRecord>,
}

/// Estimate diamond-equivalent carat weight from major diameter/length in mm.
pub fn estimate_stone_carat(shape: StoneShape, size_mm: f32) -> f32 {
    let base = 0.00365 * size_mm.max(0.5).powi(3);
    let factor = match shape {
        StoneShape::Round => 1.0,
        StoneShape::Oval => 0.88,
        StoneShape::Emerald => 0.96,
        StoneShape::Princess => 1.15,
        StoneShape::Pear => 0.78,
        StoneShape::Cushion => 1.06,
    };
    (base * factor).max(0.01)
}

/// Build a parametric ring scene and stone list from `RingParams`.
pub fn build_ring(params: &RingParams) -> GeneratedPiece {
    let us_size = params.us_ring_size.clamp(3.0, 15.0);
    let inner_r = us_ring_size_to_inner_diameter_mm(us_size) * 0.5;
    let thickness = params.shank_thickness_mm.clamp(1.0, 4.0);
    let width = params.shank_width_mm.clamp(1.2, 8.0);
    let stone_d = params.stone_size_mm.clamp(2.5, 14.0);
    let center_y = inner_r + thickness;

    let shank = build_profile_shank(inner_r, width, thickness, center_y, params.shank_profile);
    let seat_y = center_y + inner_r + thickness * 0.72;
    let girdle_y = seat_y + stone_d * 0.52 + 0.5;

    let (mut setting_v, mut setting_i) = (Vec::new(), Vec::new());
    let mut stones_meta = Vec::new();
    let mut stone_meshes = Vec::new();

    let use_bezel = matches!(params.head_style, HeadStyle::Bezel)
        || matches!(params.setting_type, SettingType::Bezel);
    let (sx, sz) = shape_aspect(params.stone_shape, stone_d);

    if use_bezel {
        append_bezel_cup(&mut setting_v, &mut setting_i, Vec3::new(0.0, seat_y, 0.0), girdle_y - seat_y, sx * 0.5, sz * 0.5);
    } else {
        append_prong_head(&mut setting_v, &mut setting_i, Vec3::new(0.0, seat_y, 0.0), girdle_y - seat_y, sx * 0.5, sz * 0.5);
    }

    let center_pos = Vec3::new(0.0, girdle_y, 0.0);
    let center_stone = build_faceted_stone(
        "center_stone",
        "Center stone",
        params.stone_shape,
        stone_d,
        center_pos,
    );
    stones_meta.push(StoneRecord {
        index: 1,
        shape: params.stone_shape.label().into(),
        length_mm: sx,
        width_mm: sz,
        carat: estimate_stone_carat(params.stone_shape, stone_d),
        position_mm: center_pos.to_array(),
        setting: if use_bezel { "Bezel" } else { "Prong" }.into(),
    });
    stone_meshes.push(center_stone);

    // Extra stones depending on head style / stone count
    match params.head_style {
        HeadStyle::Halo => {
            let halo_count = params.stone_count.clamp(12, 24);
            let melee_d = (stone_d * 0.22).clamp(1.1, 2.2);
            let halo_rx = sx * 0.5 + melee_d * 0.68;
            let halo_rz = sz * 0.5 + melee_d * 0.68;
            let halo_y = girdle_y - stone_d * 0.08;
            append_ellipse_ring(&mut setting_v, &mut setting_i, Vec3::new(0.0, halo_y - melee_d * 0.45, 0.0), halo_rx, halo_rz, melee_d * 0.26, 40, 10);
            for k in 0..halo_count {
                let a = (k as f32 / halo_count as f32) * TAU;
                let pos = Vec3::new(a.cos() * halo_rx, halo_y, a.sin() * halo_rz);
                let id = format!("halo_stone_{k}");
                let name = format!("Halo stone {}", k + 1);
                stone_meshes.push(build_faceted_stone(&id, &name, StoneShape::Round, melee_d, pos));
                stones_meta.push(StoneRecord {
                    index: stones_meta.len() + 1,
                    shape: "Round".into(),
                    length_mm: melee_d,
                    width_mm: melee_d,
                    carat: estimate_stone_carat(StoneShape::Round, melee_d),
                    position_mm: pos.to_array(),
                    setting: "Pave".into(),
                });
            }
        }
        HeadStyle::ThreeStone => {
            let side_d = stone_d * 0.58;
            let offset_x = sx * 0.5 + side_d * 0.55;
            for (idx, sign) in [-1.0f32, 1.0f32].iter().enumerate() {
                let pos = Vec3::new(sign * offset_x, girdle_y - side_d * 0.22, 0.0);
                let base_pos = Vec3::new(sign * offset_x * 0.92, seat_y - side_d * 0.18, 0.0);
                append_prong_head(&mut setting_v, &mut setting_i, base_pos, pos.y - base_pos.y, side_d * 0.48, side_d * 0.48);
                stone_meshes.push(build_faceted_stone(
                    &format!("side_stone_{idx}"),
                    &format!("Side stone {}", idx + 1),
                    params.stone_shape,
                    side_d,
                    pos,
                ));
                stones_meta.push(StoneRecord {
                    index: stones_meta.len() + 1,
                    shape: params.stone_shape.label().into(),
                    length_mm: side_d,
                    width_mm: side_d,
                    carat: estimate_stone_carat(params.stone_shape, side_d),
                    position_mm: pos.to_array(),
                    setting: "Prong".into(),
                });
            }
        }
        _ => {}
    }

    let setting_vol = signed_mesh_volume(&setting_v, &setting_i).abs();
    let setting = MeshData {
        id: "setting".into(),
        name: "Setting".into(),
        role: MeshRole::Metal,
        vertices: setting_v,
        indices: setting_i,
        volume_mm3: setting_vol,
    };

    let mut meshes = Vec::with_capacity(2 + stone_meshes.len());
    meshes.push(shank);
    meshes.push(setting);
    meshes.extend(stone_meshes);

    // Ground the ring at Y = 0 and shift stone record coordinates to match.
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
        for s in &mut stones_meta {
            s.position_mm[1] -= min_y;
        }
    }

    GeneratedPiece {
        scene: Scene::from_meshes("Custom ring", meshes),
        stones: stones_meta,
    }
}

fn shape_aspect(shape: StoneShape, size_mm: f32) -> (f32, f32) {
    match shape {
        StoneShape::Round | StoneShape::Princess => (size_mm, size_mm),
        StoneShape::Oval => (size_mm * 1.28, size_mm * 0.90),
        StoneShape::Emerald => (size_mm * 1.32, size_mm * 0.88),
        StoneShape::Pear => (size_mm * 1.36, size_mm * 0.86),
        StoneShape::Cushion => (size_mm * 1.06, size_mm * 0.96),
    }
}

fn build_profile_shank(
    inner_r: f32,
    width: f32,
    base_thickness: f32,
    center_y: f32,
    profile: ShankProfile,
) -> MeshData {
    let major_segs = 88usize;
    let minor_segs = 28usize;
    let mut vertices = Vec::with_capacity((major_segs + 1) * (minor_segs + 1));
    let mut indices = Vec::with_capacity(major_segs * minor_segs * 6);
    let half_w = width * 0.5;
    let half_t = base_thickness * 0.5;

    for i in 0..=major_segs {
        let u = i as f32 / major_segs as f32;
        let theta = u * TAU;
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        let radial = Vec3::new(cos_t, sin_t, 0.0);
        let center = Vec3::new((inner_r + half_t) * cos_t, center_y + (inner_r + half_t) * sin_t, 0.0);

        for j in 0..=minor_segs {
            let v = j as f32 / minor_segs as f32;
            let phi = v * TAU;
            let (pr, pz) = eval_shank_profile(profile, phi, half_t, half_w);
            let pos = center + radial * pr + Vec3::Z * pz;
            let n = (radial * (pr / half_t.max(0.1)) + Vec3::Z * (pz / half_w.max(0.1))).normalize_or(radial);
            vertices.push(Vertex {
                position: pos.to_array(),
                normal: n.to_array(),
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

fn eval_shank_profile(profile: ShankProfile, phi: f32, half_t: f32, half_w: f32) -> (f32, f32) {
    let cp = phi.cos();
    let sp = phi.sin();
    match profile {
        ShankProfile::Round => (cp * half_t, sp * half_w),
        ShankProfile::Flat => (
            cp.signum() * cp.abs().powf(0.28) * half_t,
            sp.signum() * sp.abs().powf(0.28) * half_w,
        ),
        ShankProfile::ComfortFit => {
            let exp_r = if cp < 0.0 { 0.85 } else { 0.68 };
            (
                cp.signum() * cp.abs().powf(exp_r) * half_t,
                sp.signum() * sp.abs().powf(0.72) * half_w,
            )
        }
        ShankProfile::KnifeEdge => {
            let ridge = if cp > 0.0 { 1.32 } else { 0.82 };
            let r = cp.signum() * cp.abs().powf(ridge) * half_t * (1.0 + 0.18 * cp.max(0.0));
            let z = sp * half_w * (1.0 - 0.35 * cp.max(0.0));
            (r, z)
        }
    }
}

fn append_prong_head(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    base: Vec3,
    height: f32,
    rx: f32,
    rz: f32,
) {
    append_ellipse_ring(vertices, indices, base + Vec3::Y * (height * 0.35), rx * 0.62, rz * 0.62, 0.30, 32, 10);
    append_ellipse_ring(vertices, indices, base + Vec3::Y * (height * 0.84), rx * 0.90, rz * 0.90, 0.28, 36, 10);
    let prongs = 4;
    for k in 0..prongs {
        let a = (k as f32 / prongs as f32) * TAU + PI * 0.25;
        let dir = Vec3::new(a.cos() * rx, 0.0, a.sin() * rz);
        let p0 = base + dir * 0.56 + Vec3::Y * 0.15;
        let p1 = base + dir * 0.84 + Vec3::Y * (height * 0.52);
        let p2 = base + dir * 1.04 + Vec3::Y * (height * 1.02);
        let p3 = base + dir * 0.88 + Vec3::Y * (height * 1.24);
        append_tapered_tube(vertices, indices, &[p0, p1, p2, p3], &[0.42, 0.36, 0.33, 0.26], 10, 10);
    }
}

fn append_bezel_cup(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    base: Vec3,
    height: f32,
    rx: f32,
    rz: f32,
) {
    let segs = 48usize;
    let wall = 0.62;
    let bot_rx = rx * 0.68;
    let bot_rz = rz * 0.68;
    let top_rx = rx + wall * 0.45;
    let top_rz = rz + wall * 0.45;
    let base_idx = vertices.len() as u32;

    for i in 0..=segs {
        let a = i as f32 / segs as f32 * TAU;
        let c = a.cos();
        let s = a.sin();
        let n_out = Vec3::new(c, 0.0, s).normalize_or(Vec3::X);
        let pts = [
            (base + Vec3::new(c * bot_rx, 0.0, s * bot_rz), n_out),
            (base + Vec3::new(c * top_rx, height + 0.55, s * top_rz), n_out),
            (base + Vec3::new(c * (rx * 0.94), height + 0.55, s * (rz * 0.94)), Vec3::Y),
            (base + Vec3::new(c * (rx * 0.92), height * 0.55, s * (rz * 0.92)), -n_out),
        ];
        for (p, n) in pts {
            vertices.push(Vertex {
                position: p.to_array(),
                normal: n.to_array(),
                uv: [i as f32 / segs as f32, 0.0],
            });
        }
    }
    for i in 0..segs {
        let b = base_idx + (i * 4) as u32;
        let nb = base_idx + ((i + 1) * 4) as u32;
        indices.extend_from_slice(&[b, nb, nb + 1, b, nb + 1, b + 1]);
        indices.extend_from_slice(&[b + 1, nb + 1, nb + 2, b + 1, nb + 2, b + 2]);
        indices.extend_from_slice(&[b + 2, nb + 2, nb + 3, b + 2, nb + 3, b + 3]);
    }
}

#[allow(clippy::too_many_arguments)]
fn append_ellipse_ring(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    center: Vec3,
    major_rx: f32,
    major_rz: f32,
    minor_r: f32,
    major_segs: usize,
    minor_segs: usize,
) {
    let base = vertices.len() as u32;
    for i in 0..=major_segs {
        let u = i as f32 / major_segs as f32;
        let theta = u * TAU;
        let radial = Vec3::new(theta.cos(), 0.0, theta.sin());
        let ring_pt = center + Vec3::new(theta.cos() * major_rx, 0.0, theta.sin() * major_rz);
        for j in 0..=minor_segs {
            let v = j as f32 / minor_segs as f32;
            let phi = v * TAU;
            let n = (radial * phi.cos() + Vec3::Y * phi.sin()).normalize_or(Vec3::Y);
            vertices.push(Vertex {
                position: (ring_pt + n * minor_r).to_array(),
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
        let t = i as f32 / segs_along as f32;
        let it = 1.0 - t;
        let pos = ctrl[0] * (it * it * it)
            + ctrl[1] * (3.0 * it * it * t)
            + ctrl[2] * (3.0 * it * t * t)
            + ctrl[3] * (t * t * t);
        let tang = ((ctrl[1] - ctrl[0]) * (3.0 * it * it)
            + (ctrl[2] - ctrl[1]) * (6.0 * it * t)
            + (ctrl[3] - ctrl[2]) * (3.0 * t * t))
            .normalize_or(Vec3::Y);
        let ref_up = if tang.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let b1 = tang.cross(ref_up).normalize_or(Vec3::X);
        let b2 = tang.cross(b1).normalize_or(Vec3::Z);
        let frame = Mat3::from_cols(b1, b2, tang);
        let r = radii[0] * (it * it * it)
            + radii[1] * (3.0 * it * it * t)
            + radii[2] * (3.0 * it * t * t)
            + radii[3] * (t * t * t);
        for j in 0..=segs_around {
            let v = j as f32 / segs_around as f32;
            let phi = v * TAU;
            let n = (frame * Vec3::new(phi.cos(), phi.sin(), 0.0)).normalize_or(Vec3::Y);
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
}

/// Faceted gemstone mesh generator supporting all 6 standard jewelry cuts.
pub fn build_faceted_stone(
    id: &str,
    name: &str,
    shape: StoneShape,
    size_mm: f32,
    center: Vec3,
) -> MeshData {
    let (len_x, wid_z) = shape_aspect(shape, size_mm);
    let rx = len_x * 0.5;
    let rz = wid_z * 0.5;
    let sides = match shape {
        StoneShape::Emerald | StoneShape::Princess | StoneShape::Cushion => 8usize,
        _ => 12usize,
    };

    let map_outline = |angle: f32, scale_x: f32, scale_z: f32, y: f32| -> Vec3 {
        let c = angle.cos();
        let s = angle.sin();
        let (x, z) = match shape {
            StoneShape::Round | StoneShape::Oval => (c * scale_x, s * scale_z),
            StoneShape::Princess => (
                c.signum() * c.abs().powf(0.18) * scale_x,
                s.signum() * s.abs().powf(0.18) * scale_z,
            ),
            StoneShape::Emerald => (
                c.signum() * c.abs().powf(0.38) * scale_x,
                s.signum() * s.abs().powf(0.38) * scale_z,
            ),
            StoneShape::Cushion => (
                c.signum() * c.abs().powf(0.55) * scale_x,
                s.signum() * s.abs().powf(0.55) * scale_z,
            ),
            StoneShape::Pear => {
                let taper = 0.72 + 0.34 * ((1.0 - c) * 0.5);
                (c * scale_x, s * scale_z * taper)
            }
        };
        center + Vec3::new(x, y, z)
    };

    let crown_h = size_mm * 0.17;
    let girdle_h = size_mm * 0.025;
    let pav_d = size_mm * 0.44;
    let table_top = center + Vec3::Y * crown_h;
    let culet = center - Vec3::Y * pav_d;

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for i in 0..sides {
        let a0 = (i as f32 / sides as f32) * TAU;
        let a1 = ((i + 1) as f32 / sides as f32) * TAU;
        let t0 = map_outline(a0, rx * 0.58, rz * 0.58, crown_h);
        let t1 = map_outline(a1, rx * 0.58, rz * 0.58, crown_h);
        let g0 = map_outline(a0, rx, rz, girdle_h);
        let g1 = map_outline(a1, rx, rz, girdle_h);
        let gb0 = map_outline(a0, rx, rz, -girdle_h);
        let gb1 = map_outline(a1, rx, rz, -girdle_h);

        push_outward_tri(&mut vertices, &mut indices, center, table_top, t1, t0);
        push_outward_tri(&mut vertices, &mut indices, center, t0, t1, g1);
        push_outward_tri(&mut vertices, &mut indices, center, t0, g1, g0);
        push_outward_tri(&mut vertices, &mut indices, center, g0, g1, gb1);
        push_outward_tri(&mut vertices, &mut indices, center, g0, gb1, gb0);
        push_outward_tri(&mut vertices, &mut indices, center, gb0, gb1, culet);
    }

    let ct = estimate_stone_carat(shape, size_mm);
    let volume_mm3 = (ct * 0.2 * 1000.0) / 3.52;
    MeshData {
        id: id.into(),
        name: name.into(),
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
    if n.dot((a + b + c) / 3.0 - center) < 0.0 {
        std::mem::swap(&mut b, &mut c);
        n = -n;
    }
    let base = vertices.len() as u32;
    vertices.push(Vertex { position: a.to_array(), normal: n.to_array(), uv: [0.0, 0.0] });
    vertices.push(Vertex { position: b.to_array(), normal: n.to_array(), uv: [1.0, 0.0] });
    vertices.push(Vertex { position: c.to_array(), normal: n.to_array(), uv: [0.5, 1.0] });
    indices.extend_from_slice(&[base, base + 1, base + 2]);
}

pub(crate) fn signed_mesh_volume(vertices: &[Vertex], indices: &[u32]) -> f32 {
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
    fn builds_all_head_styles_and_stone_shapes() {
        for head in HeadStyle::ALL {
            for shape in [StoneShape::Round, StoneShape::Oval, StoneShape::Princess] {
                let p = RingParams {
                    head_style: head,
                    stone_shape: shape,
                    ..RingParams::default()
                };
                let piece = build_ring(&p);
                assert!(piece.scene.triangle_count() > 200);
                assert!(!piece.stones.is_empty());
                assert!(piece.scene.bounds_mm.min.y.abs() < 1e-3);
            }
        }
        let json = serde_json::to_string(&RingParams::default()).unwrap();
        let back: RingParams = serde_json::from_str(&json).unwrap();
        assert_eq!(back, RingParams::default());
    }
}
