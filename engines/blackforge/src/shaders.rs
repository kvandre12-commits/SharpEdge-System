//! WGSL shader sources (split from render.rs for file-size discipline).
//!
//! v0.3 main shader adds, vs v0.2:
//! - 6 localized point lights (ceiling fixtures) with distance falloff
//! - normal mapping (tangent-space perturb from a repeat normal texture;
//!   warehouse uses a procedural normal tile, props use their real maps)
//! - baked-AO from ORM R channel (props) / contact darkening (warehouse
//!   via shadow map + a height-based cavity term)
//! - exponential height fog (atmospheric depth)
//! - ACES tone mapping + exposure + saturation/vignette grade (in-shader)
//! - `legacy_mode` uniform: 1 reproduces v0.2 lighting (no points, no
//!   normals, no fog/post) for the before/after evidence pair.

pub const MAIN_SHADER: &str = r#"
struct Camera {
    view_proj: mat4x4<f32>,
    light_vp: mat4x4<f32>,
    light_dir: vec4<f32>,
    cam_pos: vec4<f32>,
    // x: legacy_mode (1=v0.2), y: exposure, z: fog_density, w: time
    params: vec4<f32>,
    // 6 point lights: xyz=pos, w=range; rgb=intensity color in light_col[]
    light_pos0: vec4<f32>, light_pos1: vec4<f32>, light_pos2: vec4<f32>,
    light_pos3: vec4<f32>, light_pos4: vec4<f32>, light_pos5: vec4<f32>,
    light_col0: vec4<f32>, light_col1: vec4<f32>, light_col2: vec4<f32>,
    light_col3: vec4<f32>, light_col4: vec4<f32>, light_col5: vec4<f32>,
}
@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var albedo_tex: texture_2d<f32>;
@group(0) @binding(2) var albedo_smp: sampler;
@group(0) @binding(3) var shadow_map: texture_depth_2d;
@group(0) @binding(4) var shadow_smp: sampler_comparison;
@group(0) @binding(5) var normal_tex: texture_2d<f32>;
@group(0) @binding(6) var orm_tex: texture_2d<f32>;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uvdata: vec4<f32>,
};
struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uvrep: vec2<f32>,
    @location(3) tile0: vec2<f32>,
};
@vertex
fn vs(in: VsIn) -> VsOut {
    var o: VsOut;
    o.clip = cam.view_proj * vec4<f32>(in.pos, 1.0);
    o.world = in.pos;
    o.normal = in.normal;
    o.uvrep = in.uvdata.xy;
    o.tile0 = in.uvdata.zw;
    return o;
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn point_at(idx: i32) -> vec4<f32> {
    switch idx {
        case 0: { return cam.light_pos0; }
        case 1: { return cam.light_pos1; }
        case 2: { return cam.light_pos2; }
        case 3: { return cam.light_pos3; }
        case 4: { return cam.light_pos4; }
        default: { return cam.light_pos5; }
    }
}
fn point_col(idx: i32) -> vec4<f32> {
    switch idx {
        case 0: { return cam.light_col0; }
        case 1: { return cam.light_col1; }
        case 2: { return cam.light_col2; }
        case 3: { return cam.light_col3; }
        case 4: { return cam.light_col4; }
        default: { return cam.light_col5; }
    }
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let legacy = cam.params.x > 0.5;
    let n0 = normalize(in.normal);
    let rep = fract(in.uvrep);
    let tuv = in.tile0 + rep * 0.25;
    let tex = textureSample(albedo_tex, albedo_smp, tuv);
    let albedo = tex.rgb;
    let rough = clamp(tex.a, 0.08, 1.0);
    let orm = textureSample(orm_tex, albedo_smp, tuv);
    // ORM atlas: R=ao(1.0 default), G=roughness override, B=metalness.
    // Warehouse tiles store roughness-scaled ao in G (see atlas.rs).
    let ao = orm.r;

    // Tangent frame from geometric normal + world derivatives.
    var n = n0;
    if (!legacy) {
        let ntex = textureSample(normal_tex, albedo_smp, tuv).rgb * 2.0 - 1.0;
        let t = normalize(cross(n0, vec3<f32>(0.0, 1.0, 0.001)));
        let b = normalize(cross(n0, t));
        n = normalize(t * ntex.x + b * ntex.y + n0 * ntex.z);
    }

    let l = normalize(cam.light_dir.xyz);
    let v = normalize(cam.cam_pos.xyz - in.world);

    // Emissive ceiling fixtures (LIGHT_PANEL tile): bypass lighting.
    if (in.tile0.y > 0.49) { // LIGHT_PANEL is the only tile in atlas row 2
        let e = albedo * 4.5 + vec3<f32>(0.45, 0.42, 0.32);
        if (legacy) { return vec4<f32>(e * 0.55, 1.0); }
        var c = aces(e * cam.params.y);
        return vec4<f32>(c, 1.0);
    }

    // Directional shadow (PCF 3x3).
    let lp = cam.light_vp * vec4<f32>(in.world, 1.0);
    let ndc = lp.xyz / lp.w;
    let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));
    var shadow = 1.0;
    if (ndc.z >= 0.0 && ndc.z <= 1.0 && all(suv >= vec2<f32>(0.0)) && all(suv <= vec2<f32>(1.0))) {
        let texel = vec2<f32>(1.0 / 2048.0);
        var s = textureSampleCompare(shadow_map, shadow_smp, suv, ndc.z - 0.0009);
        s += textureSampleCompare(shadow_map, shadow_smp, suv + vec2<f32>(texel.x, 0.0), ndc.z - 0.0009);
        s += textureSampleCompare(shadow_map, shadow_smp, suv + vec2<f32>(-texel.x, 0.0), ndc.z - 0.0009);
        s += textureSampleCompare(shadow_map, shadow_smp, suv + vec2<f32>(0.0, texel.y), ndc.z - 0.0009);
        s += textureSampleCompare(shadow_map, shadow_smp, suv + vec2<f32>(0.0, -texel.y), ndc.z - 0.0009);
        shadow = s * 0.2;
    }

    // (Contact grounding lives in props' baked AO + shadow map; a
    // height-based term darkened the whole floor uniformly — removed.)
    var contact = 1.0;
    let ndl = max(dot(n, l), 0.0);
    let hemi = 0.5 + 0.5 * n.y;
    var ambient = mix(vec3<f32>(0.30, 0.28, 0.25), vec3<f32>(0.62, 0.65, 0.68), hemi);
    if (!legacy) {
        ambient *= (0.35 + 0.65 * ao);
    }
    // GGX direct (sun).
    let h = normalize(l + v);
    let ndh = max(dot(n, h), 0.0);
    let alpha = rough * rough;
    let alpha2 = alpha * alpha;
    let denom = ndh * ndh * (alpha2 - 1.0) + 1.0;
    let ggx = alpha2 / (3.14159 * denom * denom);
    let fres = pow(1.0 - max(dot(h, v), 0.0), 5.0);
    let spec = ggx * (0.02 + 0.98 * fres) * ndl * shadow;
    var col = albedo * (ambient + vec3<f32>(2.1) * ndl * shadow) * contact;
    col += vec3<f32>(spec) * (0.4 + 0.6 * (1.0 - rough));

    if (!legacy) {
        // Localized ceiling point lights with inverse-square-ish falloff.
        for (var i = 0; i < 6; i = i + 1) {
            let lp4 = point_at(i);
            let lc4 = point_col(i);
            let lvec = lp4.xyz - in.world;
            let dist = length(lvec);
            let dir = lvec / max(dist, 0.001);
            let atten = clamp(1.0 - dist / max(lp4.w, 0.001), 0.0, 1.0);
            let att = atten * atten * lc4.a;
            let ndlp = max(dot(n, dir), 0.0);
            col += albedo * lc4.rgb * ndlp * att * 2.2;
        }
        // Dusty atmosphere: exponential height fog.
        let dist_cam = length(cam.cam_pos.xyz - in.world);
        let fog_f = 1.0 - exp(-dist_cam * cam.params.z);
        let fog_col = vec3<f32>(0.32, 0.30, 0.27);
        col = mix(col, fog_col, clamp(fog_f, 0.0, 0.85));
        // ACES + exposure + gentle saturation lift.
        col = aces(col * cam.params.y);
        let lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
        col = mix(vec3<f32>(lum), col, 1.12);
    }
    return vec4<f32>(col, 1.0);
}
"#;

pub const SHADOW_SHADER: &str = r#"
struct Camera { light_vp: mat4x4<f32>, };
@group(0) @binding(0) var<uniform> cam: Camera;
@vertex
fn vs(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    return cam.light_vp * vec4<f32>(pos, 1.0);
}
"#;

pub const PROP_SHADER: &str = r#"
struct Camera {
    view_proj: mat4x4<f32>,
    light_vp: mat4x4<f32>,
    light_dir: vec4<f32>,
    cam_pos: vec4<f32>,
    params: vec4<f32>,
    light_pos0: vec4<f32>, light_pos1: vec4<f32>, light_pos2: vec4<f32>,
    light_pos3: vec4<f32>, light_pos4: vec4<f32>, light_pos5: vec4<f32>,
    light_col0: vec4<f32>, light_col1: vec4<f32>, light_col2: vec4<f32>,
    light_col3: vec4<f32>, light_col4: vec4<f32>, light_col5: vec4<f32>,
}
struct Model { m: mat4x4<f32>, tint: vec4<f32>, };
@group(0) @binding(0) var<uniform> cam: Camera;
@group(1) @binding(0) var<uniform> model: Model;
@group(1) @binding(1) var tex: texture_2d<f32>;
@group(1) @binding(2) var nrm: texture_2d<f32>;
@group(1) @binding(3) var orm: texture_2d<f32>;
@group(1) @binding(4) var smp: sampler;
@group(1) @binding(5) var shadow_map: texture_depth_2d;
@group(1) @binding(6) var shadow_smp: sampler_comparison;
struct VsIn { @location(0) pos: vec3<f32>, @location(1) normal: vec3<f32>, @location(2) uv: vec2<f32>, };
struct VsOut { @builtin(position) clip: vec4<f32>, @location(0) world: vec3<f32>, @location(1) normal: vec3<f32>, @location(2) uv: vec2<f32>, };
@vertex
fn vs(in: VsIn) -> VsOut {
    var o: VsOut;
    let w = model.m * vec4<f32>(in.pos, 1.0);
    o.clip = cam.view_proj * w;
    o.world = w.xyz;
    o.normal = normalize((model.m * vec4<f32>(in.normal, 0.0)).xyz);
    o.uv = in.uv;
    return o;
}
fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}
@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let legacy = cam.params.x > 0.5;
    let tex = textureSample(tex, smp, in.uv);
    let albedo = tex.rgb * model.tint.rgb;
    let o = textureSample(orm, smp, in.uv);
    let ao = o.r;
    let rough = clamp(o.g, 0.08, 1.0);
    let metal = o.b;
    var n0 = normalize(in.normal);
    if (!legacy) {
        let nt = textureSample(nrm, smp, in.uv).rgb * 2.0 - 1.0;
        var t = normalize(cross(n0, vec3<f32>(0.0, 1.0, 0.001)));
        if (length(t) < 0.1) { t = vec3<f32>(1.0, 0.0, 0.0); }
        let b = normalize(cross(n0, t));
        n0 = normalize(t * nt.x + b * nt.y + n0 * nt.z);
    }
    let l = normalize(cam.light_dir.xyz);
    let v = normalize(cam.cam_pos.xyz - in.world);
    // Shadow from shared map.
    let lp = cam.light_vp * vec4<f32>(in.world, 1.0);
    let ndc = lp.xyz / lp.w;
    let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));
    var shadow = 1.0;
    if (ndc.z >= 0.0 && ndc.z <= 1.0 && all(suv >= vec2<f32>(0.0)) && all(suv <= vec2<f32>(1.0))) {
        shadow = textureSampleCompare(shadow_map, shadow_smp, suv, ndc.z - 0.0009);
    }
    let ndl = max(dot(n0, l), 0.0);
    let hemi = 0.5 + 0.5 * n0.y;
    var ambient = mix(vec3<f32>(0.15, 0.14, 0.12), vec3<f32>(0.40, 0.43, 0.46), hemi);
    if (!legacy) { ambient *= (0.12 + 0.88 * ao); }
    let h = normalize(l + v);
    let ndh = max(dot(n0, h), 0.0);
    let alpha = rough * rough;
    let alpha2 = alpha * alpha;
    let denom = ndh * ndh * (alpha2 - 1.0) + 1.0;
    let ggx = alpha2 / (3.14159 * denom * denom);
    let f0 = mix(vec3<f32>(0.04), albedo, metal);
    let spec = ggx * f0 * ndl * shadow;
    var col = albedo * (ambient + vec3<f32>(2.1) * ndl * shadow) * (1.0 - metal * 0.5);
    col += spec * (0.5 + 0.5 * (1.0 - rough));
    if (!legacy) {
        let dist_cam = length(cam.cam_pos.xyz - in.world);
        let fog_f = 1.0 - exp(-dist_cam * cam.params.z);
        col = mix(col, vec3<f32>(0.32, 0.30, 0.27), clamp(fog_f, 0.0, 0.85));
        col = aces(col * cam.params.y);
        let lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
        col = mix(vec3<f32>(lum), col, 1.12);
    }
    return vec4<f32>(col, 1.0);
}
"#;
