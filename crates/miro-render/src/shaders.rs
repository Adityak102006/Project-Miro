//! WGSL shaders for Miro's linear-HDR PBR metal, 5-band spectral gem,
//! PCF directional shadow map, depth-based SSAO, cyclorama stage, HDR
//! accumulation, and bloom/ACES post pass.

/// Minimal depth-only shader reused for both the directional shadow map pass
/// and the non-MSAA camera depth prepass feeding SSAO.
pub const DEPTH_SHADER: &str = r#"
struct DepthUniforms {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> depth_u: DepthUniforms;

@vertex
fn vs_depth(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    return depth_u.view_proj * vec4<f32>(pos, 1.0);
}
"#;

pub const SCENE_SHADER: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,        // xyz = eye, w = env_intensity
    env_params: vec4<f32>,        // x = rot_cos, y = rot_sin, z = show_bg (0/1), w = max_mip
    bg_color: vec4<f32>,          // rgb = linear background color, w = alpha (0/1)
    floor_color: vec4<f32>,       // rgb = linear floor color, w = gem_high_quality (0/1)
    shadow_extents: vec4<f32>,    // x = half width X (mm), y = half depth Z (mm), z = shadow_enabled (0/1)
};

struct MaterialUniforms {
    base_color: vec4<f32>,        // rgb = linear albedo/tint, w = metallic
    params: vec4<f32>,            // x = roughness, y = ior, z = dispersion, w = kind (0=metal, 1=gem, 2=std)
    flags: vec4<f32>,             // x = selected (0/1), y = finish (0=pol,1=matte,2=brushed,3=hammered), z = unused, w = unused
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var env_tex: texture_cube<f32>;
@group(0) @binding(2) var env_sampler: sampler;
@group(0) @binding(3) var shadow_tex: texture_depth_2d;
@group(0) @binding(4) var shadow_sampler: sampler_comparison;

@group(1) @binding(0) var<uniform> mat: MaterialUniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.world_pos = in.pos;
    out.world_normal = in.normal;
    out.uv = in.uv;
    out.clip_pos = frame.view_proj * vec4<f32>(in.pos, 1.0);
    return out;
}

fn rotate_env(dir: vec3<f32>) -> vec3<f32> {
    let c = frame.env_params.x;
    let s = frame.env_params.y;
    return vec3<f32>(c * dir.x + s * dir.z, dir.y, -s * dir.x + c * dir.z);
}

fn sample_env(dir: vec3<f32>, lod: f32) -> vec3<f32> {
    let r = rotate_env(normalize(dir));
    return textureSampleLevel(env_tex, env_sampler, r, clamp(lod, 0.0, frame.env_params.w)).rgb
        * frame.camera_pos.w;
}

// Soft 12-tap PCF directional shadow factor (1.0 = lit, 0.0 = shadowed).
fn sample_shadow(world_pos: vec3<f32>, bias: f32, spread_texels: f32) -> f32 {
    if (frame.shadow_extents.z < 0.5) {
        return 1.0;
    }
    let lp = frame.light_view_proj * vec4<f32>(world_pos, 1.0);
    let ndc = lp.xyz / max(lp.w, 1e-5);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let texel = vec2<f32>(1.0 / 2048.0, 1.0 / 2048.0) * spread_texels;
    let z = ndc.z - bias;
    let taps = array<vec2<f32>, 12>(
        vec2<f32>(-0.326, -0.406), vec2<f32>(-0.840, -0.074),
        vec2<f32>(-0.696,  0.457), vec2<f32>(-0.203,  0.621),
        vec2<f32>( 0.962, -0.195), vec2<f32>( 0.473, -0.480),
        vec2<f32>( 0.519,  0.767), vec2<f32>( 0.185, -0.893),
        vec2<f32>( 0.507,  0.064), vec2<f32>( 0.896,  0.412),
        vec2<f32>(-0.322, -0.933), vec2<f32>(-0.792, -0.598),
    );
    var sum = 0.0;
    for (var i = 0; i < 12; i = i + 1) {
        sum += textureSampleCompareLevel(shadow_tex, shadow_sampler, uv + taps[i] * texel, z);
    }
    return sum / 12.0;
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let max_f = max(vec3<f32>(1.0 - roughness), f0);
    return f0 + (max_f - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn distribution_ggx(ndh: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * denom * denom, 1e-5);
}

fn visibility_smith_ggx(ndv: f32, ndl: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let ggx_v = ndl * sqrt(max(ndv * ndv * (1.0 - a2) + a2, 1e-6));
    let ggx_l = ndv * sqrt(max(ndl * ndl * (1.0 - a2) + a2, 1e-6));
    return 0.5 / max(ggx_v + ggx_l, 1e-5);
}

fn direct_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l_dir: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let l = normalize(l_dir);
    let ndl = max(dot(n, l), 0.0);
    if (ndl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ndv = max(dot(n, v), 0.001);
    let h = normalize(l + v);
    let ndh = max(dot(n, h), 0.0);
    let vdh = max(dot(h, v), 0.0);
    let d = distribution_ggx(ndh, roughness);
    let vis = visibility_smith_ggx(ndv, ndl, roughness);
    let f = fresnel_schlick(vdh, f0);
    let spec = d * vis * f;
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    return (kd * albedo / 3.14159265 + spec) * radiance * ndl;
}

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let d = dot(q, q + 45.32);
    return fract((q.x + q.y) * d);
}

fn finish_normal(n: vec3<f32>, world_pos: vec3<f32>, finish: f32) -> vec3<f32> {
    if (finish > 1.5 && finish < 2.5) {
        let ang = atan2(world_pos.y, world_pos.x);
        let streak = sin(world_pos.z * 58.0 + sin(ang * 14.0) * 1.6) * 0.032
            + sin(world_pos.z * 112.0 + ang * 7.0) * 0.015;
        return normalize(n + vec3<f32>(0.0, streak * 0.5, streak));
    }
    if (finish >= 2.5) {
        let p = world_pos.xy * 1.35 + world_pos.z * 0.85;
        let cell = floor(p);
        let f = fract(p) - 0.5;
        let jx = (hash21(cell) - 0.5) * 0.45;
        let jy = (hash21(cell + 17.3) - 0.5) * 0.45;
        let d = f - vec2<f32>(jx, jy);
        let bump = d * exp(-dot(d, d) * 6.0) * 0.36;
        return normalize(n + vec3<f32>(bump.x, bump.y, (bump.x - bump.y) * 0.45));
    }
    return n;
}

fn shade_metal(n_in: vec3<f32>, v: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let n = finish_normal(n_in, world_pos, mat.flags.y);
    let albedo = mat.base_color.rgb;
    let metallic = clamp(mat.base_color.w, 0.0, 1.0);
    let roughness = clamp(mat.params.x, 0.025, 1.0);
    let ndv = max(dot(n, v), 0.001);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    // Real directional self-shadowing from prongs/basket onto shank
    let key_dir = normalize(vec3<f32>(-0.50, 0.78, 0.42));
    let key_shadow = mix(0.38, 1.0, sample_shadow(world_pos + n * 0.06, 0.0025, 2.2));

    // 3-point jewelry studio direct rig (warm key, crisp back rim, cool fill)
    var color = direct_light(n, v, key_dir, vec3<f32>(2.45, 2.34, 2.16), albedo, metallic, roughness, f0) * key_shadow;
    color += direct_light(n, v, vec3<f32>(0.42, 0.62, -0.68), vec3<f32>(1.95, 1.98, 2.15), albedo, metallic, roughness, f0);
    color += direct_light(n, v, vec3<f32>(0.76, 0.28, 0.56), vec3<f32>(0.85, 0.94, 1.12), albedo, metallic, roughness, f0);

    // Split-sum-inspired IBL with multi-scattering energy compensation
    let refl = reflect(-v, n);
    let spec_lod = sqrt(roughness) * frame.env_params.w;
    let env_spec = sample_env(refl, spec_lod);
    let f_ibl = fresnel_schlick_roughness(ndv, f0, roughness);
    let energy_comp = 1.0 + f0 * (roughness * 0.45);
    let env_diff = sample_env(n, frame.env_params.w);
    color += env_spec * f_ibl * energy_comp * mix(1.0, 0.78, roughness);
    color += env_diff * albedo * (1.0 - metallic) * (vec3<f32>(1.0) - f_ibl) * 0.55;

    let ground_ao = clamp(world_pos.y * 0.24 + 0.58, 0.58, 1.0);
    let up_ao = clamp(n.y * 0.16 + 0.90, 0.76, 1.0);
    return color * ground_ao * up_ao;
}

fn trace_gem_ray(v: vec3<f32>, n: vec3<f32>, world_pos: vec3<f32>, ior: f32, outer_refl: vec3<f32>) -> vec3<f32> {
    var d = refract(-v, n, 1.0 / max(ior, 1.05));
    if (length(d) < 0.01) {
        return sample_env(outer_refl, 0.0);
    }

    let h = world_pos * 0.14;
    let fn1 = normalize(vec3<f32>(-n.z * 0.74 + h.x, 0.62, n.x * 0.74 + h.z));
    let fn2 = normalize(vec3<f32>(n.z * 0.70 - h.z, -0.56, -n.x * 0.70 + h.x));
    let fn3 = normalize(vec3<f32>(n.x * 0.52 - n.z * 0.48, 0.68, n.z * 0.52 + n.x * 0.48));

    let b1 = reflect(d, fn1);
    let b2 = reflect(b1, fn2);
    let b3 = reflect(b2, fn3);

    let s1 = sample_env(b1, 0.0);
    let s2 = sample_env(b2, 0.0);
    let s3 = sample_env(b3, 0.0);
    let deep = sample_env(d, 0.2);

    return s1 * 0.34 + s2 * 0.48 + s3 * 0.56 + deep * 0.22;
}

fn shade_gem(n_in: vec3<f32>, v: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let n = normalize(n_in);
    let ior = max(mat.params.y, 1.15);
    let disp = mat.params.z;
    let tint = clamp(mat.base_color.rgb, vec3<f32>(0.015), vec3<f32>(1.0));
    let high_q = frame.floor_color.w > 0.5;

    let cos_i = clamp(dot(n, v), 0.0, 1.0);
    let f0_scalar = pow((ior - 1.0) / (ior + 1.0), 2.0);
    let fresnel = f0_scalar + (1.0 - f0_scalar) * pow(1.0 - cos_i, 5.0);

    let outer_refl = reflect(-v, n);
    var reflection = sample_env(outer_refl, 0.0);
    let key1 = normalize(vec3<f32>(-0.46, 0.80, 0.38));
    let key2 = normalize(vec3<f32>(0.48, 0.68, -0.55));
    let glint1 = pow(max(dot(n, normalize(key1 + v)), 0.0), 280.0) * 6.5;
    let glint2 = pow(max(dot(n, normalize(key2 + v)), 0.0), 240.0) * 4.5;
    reflection += vec3<f32>(glint1 + glint2);

    var refracted = vec3<f32>(0.0);
    if (high_q) {
        let w = array<vec3<f32>, 5>(
            vec3<f32>(0.90, 0.14, 0.00),
            vec3<f32>(0.42, 0.44, 0.00),
            vec3<f32>(0.00, 0.62, 0.18),
            vec3<f32>(0.00, 0.24, 0.56),
            vec3<f32>(0.16, 0.00, 0.92),
        );
        let offsets = array<f32, 5>(-2.2, -1.0, 0.0, 1.1, 2.4);
        var spec_sum = vec3<f32>(0.0);
        for (var k = 0; k < 5; k = k + 1) {
            let ior_k = max(ior + disp * offsets[k], 1.08);
            let sample_k = trace_gem_ray(v, n, world_pos, ior_k, outer_refl);
            spec_sum += sample_k * w[k];
        }
        spec_sum *= vec3<f32>(0.68, 0.69, 0.60);

        let sigma = -log(max(tint, vec3<f32>(0.02)));
        let path_depth = mix(0.65, 1.55, 1.0 - cos_i);
        let transmittance = exp(-sigma * path_depth);
        refracted = spec_sum * transmittance;

        let luma = dot(spec_sum, vec3<f32>(0.2126, 0.7152, 0.0722));
        let chroma = spec_sum - vec3<f32>(luma);
        refracted += chroma * 0.65 * transmittance;

        let peak = max(refracted.r, max(refracted.g, refracted.b));
        refracted += pow(max(peak - 1.6, 0.0), 1.25) * vec3<f32>(0.32, 0.31, 0.34) * mix(vec3<f32>(1.0), tint, 0.4);
    } else {
        let d_g = refract(-v, n, 1.0 / ior);
        let dir = select(outer_refl, d_g, length(d_g) > 0.01);
        refracted = sample_env(dir, 0.25) * tint;
    }

    return mix(refracted, reflection, clamp(fresnel * 1.12, 0.12, 0.88));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let kind = mat.params.w;

    var color: vec3<f32>;
    if (kind > 0.5 && kind < 1.5) {
        color = shade_gem(n, v, in.world_pos);
    } else {
        color = shade_metal(n, v, in.world_pos);
    }

    if (mat.flags.x > 0.5) {
        let rim = pow(clamp(1.0 - max(dot(n, v), 0.0), 0.0, 1.0), 3.0);
        color = mix(color, vec3<f32>(0.08, 0.72, 1.25), rim * 0.52);
    }

    return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}

// ---------- Fullscreen linear-HDR studio cyclorama & shadow-mapped floor ----------

struct BgOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> BgOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: BgOut;
    let p = positions[vid];
    out.pos = vec4<f32>(p, 1.0, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_bg(in: BgOut) -> @location(0) vec4<f32> {
    if (frame.bg_color.w < 0.5) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let near_p = frame.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
    let far_p = frame.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let ro = frame.camera_pos.xyz;
    let rd = normalize(far_p.xyz / far_p.w - near_p.xyz / near_p.w);

    var color = frame.bg_color.rgb;
    if (frame.env_params.z > 0.5) {
        color = sample_env(rd, 1.4) * 0.42;
    } else {
        let horizon = exp(-abs(rd.y + 0.04) * 3.6);
        let vignette = clamp(1.0 - dot(in.ndc, in.ndc) * 0.18, 0.72, 1.0);
        color = color * (0.82 + 0.55 * horizon) * vignette;
    }

    if (rd.y < -0.002) {
        let t = -ro.y / rd.y;
        if (t > 0.0 && t < 320.0) {
            let hit = ro + rd * t;
            let dist = length(hit.xz);
            let fade = exp(-dist * dist * 0.0014);
            let hx = max(frame.shadow_extents.x, 2.5);
            let hz = max(frame.shadow_extents.y, 2.5);
            let sx = hit.x / hx;
            let sz = hit.z / hz;

            // Tight ambient contact core + soft studio-penumbra PCF silhouette shadow
            let contact_core = exp(-(sx * sx * 3.8 + sz * sz * 4.4)) * 0.54;
            let pcf_tight = sample_shadow(hit, 0.0018, 3.2);
            let pcf_soft = sample_shadow(hit, 0.0018, 7.5);
            let pcf_shadow = pcf_tight * 0.45 + pcf_soft * 0.55;
            let cast_dark = (1.0 - pcf_shadow) * 0.42;
            let shadow = clamp(1.0 - contact_core - cast_dark, 0.14, 1.0);

            let spot_pool = 1.0 + 0.36 * exp(-dist * dist * 0.0020);
            let refl_dir = reflect(rd, vec3<f32>(0.0, 1.0, 0.0));
            let fresnel = 0.025 + 0.12 * pow(1.0 - clamp(-rd.y, 0.0, 1.0), 4.0);
            let floor_refl = sample_env(refl_dir, frame.env_params.w * 0.85) * fresnel * shadow;
            let floor_col = frame.floor_color.rgb * spot_pool * shadow + floor_refl * 0.22;
            color = mix(color, floor_col, fade);
        }
    }

    return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
"#;

pub const ACCUM_SHADER: &str = r#"
struct AccumUniforms {
    blend: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> params: AccumUniforms;
@group(0) @binding(1) var curr_tex: texture_2d<f32>;
@group(0) @binding(2) var prev_tex: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> Out {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: Out;
    let p = positions[vid];
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_main(in: Out) -> @location(0) vec4<f32> {
    let curr = textureSampleLevel(curr_tex, samp, in.uv, 0.0);
    let prev = textureSampleLevel(prev_tex, samp, in.uv, 0.0);
    return mix(prev, curr, params.blend);
}
"#;

// Linear-HDR post-processing pass: depth-based SSAO, smooth 5x5 Gaussian bloom,
// ACES Filmic tone mapping, fine gradient dithering, and sRGB encoding.
pub const POST_SHADER: &str = r#"
struct PostUniforms {
    texel_size: vec2<f32>,
    bloom_enabled: f32,
    exposure: f32,
    ssao_params: vec4<f32>, // x = enabled (0/1), y = near, z = far, w = strength
};

@group(0) @binding(0) var<uniform> post: PostUniforms;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var depth_tex: texture_depth_2d;

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> Out {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: Out;
    let p = positions[vid];
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn linear_depth(d: f32, near_z: f32, far_z: f32) -> f32 {
    return (near_z * far_z) / max(far_z - d * (far_z - near_z), 1e-4);
}

// Lightweight screen-space crevice occlusion from the 1x camera depth prepass.
fn compute_ssao(px: vec2<i32>, dims: vec2<i32>) -> f32 {
    let center_d = textureLoad(depth_tex, px, 0);
    if (center_d >= 0.9999) {
        return 1.0;
    }
    let n = post.ssao_params.y;
    let f = post.ssao_params.z;
    let cz = linear_depth(center_d, n, f);

    let offsets = array<vec2<i32>, 12>(
        vec2<i32>( 3,  0), vec2<i32>(-3,  0), vec2<i32>( 0,  3), vec2<i32>( 0, -3),
        vec2<i32>( 5,  5), vec2<i32>(-5,  5), vec2<i32>( 5, -5), vec2<i32>(-5, -5),
        vec2<i32>( 9,  2), vec2<i32>(-9, -2), vec2<i32>( 2, -9), vec2<i32>(-2,  9),
    );
    let max_coord = dims - vec2<i32>(1, 1);
    var occ = 0.0;
    for (var i = 0; i < 12; i = i + 1) {
        let sp = clamp(px + offsets[i], vec2<i32>(0, 0), max_coord);
        let sd = textureLoad(depth_tex, sp, 0);
        if (sd >= 0.9999) {
            continue;
        }
        let sz = linear_depth(sd, n, f);
        let diff = cz - sz;
        // Count nearby closer occluders only (ignore distant background silhouettes).
        if (diff > 0.12 && diff < 5.5) {
            let range_w = smoothstep(5.5, 0.25, diff);
            occ += range_w;
        }
    }
    let ao = 1.0 - (occ / 12.0) * post.ssao_params.w;
    return clamp(ao, 0.45, 1.0);
}

fn bright_pass(c: vec3<f32>, threshold: f32) -> vec3<f32> {
    let peak = max(c.r, max(c.g, c.b));
    let knee = 0.65;
    let soft = clamp(peak - threshold + knee, 0.0, 2.0 * knee);
    let contrib = max(soft * soft / (4.0 * knee + 1e-4), peak - threshold) / max(peak, 1e-4);
    return max(c * max(contrib, 0.0), vec3<f32>(0.0));
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn dither(pos: vec2<f32>) -> f32 {
    return fract(sin(dot(pos, vec2<f32>(12.9898, 78.233))) * 43758.5453) - 0.5;
}

@fragment
fn fs_main(in: Out) -> @location(0) vec4<f32> {
    let base = textureSampleLevel(hdr_tex, samp, in.uv, 0.0);
    var color = base.rgb;

    if (post.ssao_params.x > 0.5) {
        let dims = vec2<i32>(textureDimensions(depth_tex));
        let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
        color *= compute_ssao(px, dims);
    }

    if (post.bloom_enabled > 0.5) {
        let t = post.texel_size;
        var bloom = vec3<f32>(0.0);
        var w_sum = 0.0;
        let step_px = 2.1;
        for (var dy = -2; dy <= 2; dy = dy + 1) {
            for (var dx = -2; dx <= 2; dx = dx + 1) {
                let offset = vec2<f32>(f32(dx), f32(dy));
                let w = exp(-0.34 * dot(offset, offset));
                let s = textureSampleLevel(hdr_tex, samp, in.uv + offset * t * step_px, 0.0).rgb;
                bloom += bright_pass(s, 2.05) * w;
                w_sum += w;
            }
        }
        bloom /= w_sum;

        var halo = vec3<f32>(0.0);
        var hw_sum = 0.0;
        for (var hy = -2; hy <= 2; hy = hy + 1) {
            for (var hx = -2; hx <= 2; hx = hx + 1) {
                let offset = vec2<f32>(f32(hx), f32(hy));
                let w = exp(-0.30 * dot(offset, offset));
                let s = textureSampleLevel(hdr_tex, samp, in.uv + offset * t * 4.8, 0.0).rgb;
                halo += bright_pass(s, 3.2) * w;
                hw_sum += w;
            }
        }
        halo /= hw_sum;

        color += bloom * 0.22 + halo * 0.14;
    }

    let mapped = aces_tonemap(color * post.exposure);
    var srgb = linear_to_srgb(mapped);
    srgb = clamp(srgb + dither(in.pos.xy) * (1.0 / 255.0), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(srgb, base.a);
}
"#;
