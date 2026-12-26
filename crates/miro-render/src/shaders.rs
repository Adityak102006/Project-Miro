//! WGSL shaders for Miro's PBR metal, faceted gem, ground contact-shadow, and accumulation passes.

pub const SCENE_SHADER: &str = r#"
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,        // xyz = eye, w = env_intensity
    env_params: vec4<f32>,        // x = rot_cos, y = rot_sin, z = show_bg (0/1), w = max_mip
    bg_color: vec4<f32>,          // rgb = linear background color
    floor_color: vec4<f32>,       // rgb = linear floor color, w = gem_high_quality (0/1)
};

struct MaterialUniforms {
    base_color: vec4<f32>,        // rgb = linear albedo/tint, w = metallic
    params: vec4<f32>,            // x = roughness, y = ior, z = dispersion, w = kind (0=metal, 1=gem, 2=std)
    flags: vec4<f32>,             // x = selected (0/1), y = finish (0=pol,1=matte,2=brushed,3=hammered), z = unused, w = unused
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var env_tex: texture_cube<f32>;
@group(0) @binding(2) var env_sampler: sampler;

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

fn geometry_schlick_ggx(ndv: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return ndv / max(ndv * (1.0 - k) + k, 1e-5);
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

fn finish_normal(n: vec3<f32>, world_pos: vec3<f32>, finish: f32) -> vec3<f32> {
    if (finish > 1.5 && finish < 2.5) {
        // Brushed micro-streaks
        let streak = sin(world_pos.x * 38.0 + world_pos.z * 12.0) * 0.025;
        return normalize(n + vec3<f32>(0.0, streak, streak * 0.6));
    }
    if (finish >= 2.5) {
        // Hammered dimples
        let d1 = sin(world_pos.x * 4.2 + sin(world_pos.y * 4.6));
        let d2 = cos(world_pos.y * 4.4 + cos(world_pos.z * 4.0));
        return normalize(n + vec3<f32>(d1, d2, d1 * d2) * 0.09);
    }
    return n;
}

fn shade_metal(n_in: vec3<f32>, v: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let n = finish_normal(n_in, world_pos, mat.flags.y);
    let albedo = mat.base_color.rgb;
    let metallic = clamp(mat.base_color.w, 0.0, 1.0);
    let roughness = clamp(mat.params.x, 0.02, 1.0);
    let ndv = max(dot(n, v), 0.001);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    // Direct studio key light
    let l = normalize(vec3<f32>(-0.45, 0.78, 0.44));
    let h = normalize(l + v);
    let ndl = max(dot(n, l), 0.0);
    let ndh = max(dot(n, h), 0.0);
    let d = distribution_ggx(ndh, roughness);
    let g = geometry_schlick_ggx(ndv, roughness) * geometry_schlick_ggx(ndl, roughness);
    let f = fresnel_schlick(max(dot(h, v), 0.0), f0);
    let spec_direct = (d * g * f) / max(4.0 * ndv * ndl, 1e-4);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    var color = (kd * albedo / 3.14159265 + spec_direct) * vec3<f32>(2.4, 2.32, 2.2) * ndl;

    // IBL specular + diffuse
    let refl = reflect(-v, n);
    let spec_lod = roughness * frame.env_params.w;
    let env_spec = sample_env(refl, spec_lod);
    let f_ibl = fresnel_schlick_roughness(ndv, f0, roughness);
    let env_diff = sample_env(n, frame.env_params.w);
    let brdf_approx = mix(1.0, 0.65, roughness);
    color += env_spec * f_ibl * brdf_approx;
    color += env_diff * albedo * (1.0 - metallic) * (vec3<f32>(1.0) - f_ibl) * 0.65;

    // Soft underside AO closer to floor plane so shank contact looks grounded
    let ground_ao = clamp(world_pos.y * 0.28 + 0.62, 0.62, 1.0);
    return color * ground_ao;
}

fn shade_gem(n_in: vec3<f32>, v: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let n = normalize(n_in);
    let ior = max(mat.params.y, 1.1);
    let disp = mat.params.z;
    let tint = clamp(mat.base_color.rgb, vec3<f32>(0.02), vec3<f32>(1.0));
    let high_q = frame.floor_color.w > 0.5;

    let cos_i = clamp(dot(n, v), 0.0, 1.0);
    let f0_scalar = pow((ior - 1.0) / (ior + 1.0), 2.0);
    let fresnel = f0_scalar + (1.0 - f0_scalar) * pow(1.0 - cos_i, 5.0);

    // Crisp outer specular reflection off the facet
    let outer_refl = reflect(-v, n);
    let reflection = sample_env(outer_refl, 0.0);

    var refracted = vec3<f32>(0.0);
    if (high_q) {
        // Chromatic RGB refraction + 2 internal facet bounces for diamond fire
        let ior_r = max(ior - disp * 1.65, 1.05);
        let ior_g = ior;
        let ior_b = ior + disp * 1.95;

        var d_r = refract(-v, n, 1.0 / ior_r);
        var d_g = refract(-v, n, 1.0 / ior_g);
        var d_b = refract(-v, n, 1.0 / ior_b);

        if (length(d_r) < 0.01) { d_r = outer_refl; }
        if (length(d_g) < 0.01) { d_g = outer_refl; }
        if (length(d_b) < 0.01) { d_b = outer_refl; }

        let fn1 = normalize(vec3<f32>(-n.z * 0.72 + world_pos.x * 0.08, 0.64, n.x * 0.72 + world_pos.z * 0.08));
        let fn2 = normalize(vec3<f32>(n.z * 0.68 - world_pos.z * 0.06, -0.58, -n.x * 0.68 + world_pos.x * 0.06));

        let b1_r = reflect(d_r, fn1);
        let b1_g = reflect(d_g, fn1);
        let b1_b = reflect(d_b, fn1);

        let b2_r = reflect(b1_r, fn2);
        let b2_g = reflect(b1_g, fn2);
        let b2_b = reflect(b1_b, fn2);

        let s1 = vec3<f32>(sample_env(b1_r, 0.0).r, sample_env(b1_g, 0.0).g, sample_env(b1_b, 0.0).b);
        let s2 = vec3<f32>(sample_env(b2_r, 0.0).r, sample_env(b2_g, 0.0).g, sample_env(b2_b, 0.0).b);
        let deep = vec3<f32>(sample_env(d_r, 0.25).r, sample_env(d_g, 0.25).g, sample_env(d_b, 0.25).b);

        let absorb = pow(tint, vec3<f32>(1.45));
        refracted = (s1 * 0.62 + s2 * 0.92 + deep * 0.28) * absorb;
        // Sharp chromatic scintillation boost on bright facet flashes
        let chroma = abs(s2 - vec3<f32>((s2.r + s2.g + s2.b) / 3.0));
        refracted += chroma * 1.15 * absorb;
        let peak = max(refracted.r, max(refracted.g, refracted.b));
        refracted += pow(max(peak - 1.35, 0.0), 1.35) * vec3<f32>(0.26, 0.25, 0.28) * tint;
    } else {
        // Low-quality fast fallback
        let d_g = refract(-v, n, 1.0 / ior);
        let dir = select(outer_refl, d_g, length(d_g) > 0.01);
        refracted = sample_env(dir, 0.3) * tint;
    }

    return mix(refracted, reflection, clamp(fresnel * 1.15, 0.14, 0.92));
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

    // Subtle cyan rim indicator for the selected mesh (3D selection accent #38BDF8)
    if (mat.flags.x > 0.5) {
        let rim = pow(clamp(1.0 - max(dot(n, v), 0.0), 0.0, 1.0), 3.0);
        color = mix(color, vec3<f32>(0.04, 0.52, 0.94), rim * 0.55);
    }

    let mapped = aces_tonemap(color);
    return vec4<f32>(linear_to_srgb(mapped), 1.0);
}

// ---------- Fullscreen studio backdrop & contact-shadow floor ----------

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
        color = sample_env(rd, 1.2) * 0.55;
    } else {
        // Gentle horizon vignette matching the neutral studio tone
        let h = clamp(1.0 - abs(rd.y) * 1.4, 0.0, 1.0);
        color = color * (0.85 + 0.35 * h);
    }

    // Soft studio floor plane at y = 0 with analytical contact shadow under the ring
    if (rd.y < -0.002) {
        let t = -ro.y / rd.y;
        if (t > 0.0 && t < 300.0) {
            let hit = ro + rd * t;
            let dist = length(hit.xz);
            let fade = exp(-dist * dist * 0.0016);
            // Elliptical contact shadow hugging the ring shank footprint
            let sh_d = length(vec2<f32>(hit.x * 0.14, hit.z * 0.42));
            let core_shadow = exp(-sh_d * sh_d * 2.4) * 0.66;
            let wide_shadow = exp(-(hit.x * hit.x * 0.008 + hit.z * hit.z * 0.032)) * 0.30;
            let shadow = clamp(1.0 - core_shadow - wide_shadow, 0.16, 1.0);

            // Smooth diffuse ambient bounce only (no hard rectangular softbox edges on floor)
            let floor_col = frame.floor_color.rgb * (1.0 + 0.18 * exp(-dist * dist * 0.0028)) * shadow;
            color = mix(color, floor_col, fade);
        }
    }

    let mapped = aces_tonemap(color);
    return vec4<f32>(linear_to_srgb(mapped), 1.0);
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
