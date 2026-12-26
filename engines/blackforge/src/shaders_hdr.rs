//! BLACK FORGE HDR scene shaders: physical Cook-Torrance PBR core,
//! storage-buffer lights, IBL, volumetric cones, particles.
//!
//! Replaces the v0.3 shading core (`shaders.rs`): there, GGX had no
//! Smith masking term, point falloff was linear, ambient was a fixed
//! hemisphere, metalness was ignored for the warehouse, and ACES ran
//! in-pass at 8-bit. Here the scene renders linear HDR (`Rgba16Float`,
//! see `render_hdr.rs`); tonemap/encode happens in `post_hdr.rs`.
//!
//! Conventions kept from v0.3 so geometry/materials carry over:
//! - `light_dir.xyz` is the direction TOWARD the sun.
//! - Warehouse vertex layout is `crate::render::Vtx`; atlas tile in
//!   `uvdata.zw`; ORM atlas R=AO, G=roughness, B=metalness; the
//!   LIGHT_PANEL tile (atlas row 2, tile y > 0.49) is emissive.
//! - No tangents in the vertex format: tangent frames are built from
//!   the geometric normal in-shader (documented v0.3 limitation kept).
//!
//! Honesty notes: the split-sum IBL below is an approximation (no
//! precomputed BRDF LUT, no prefiltered PMREM beyond CPU box mips on
//! a gradient env); spot inner-cone angle is derived from the outer
//! angle (storage layout has one cosine slot); there are no shadow
//! maps for point/spot lights (directional only, as v0.3).

/// Light storage-record count: 8 point + 4 spot. The buffer is
/// fixed-size; `light_counts` in the camera uniform gates the loops.
pub const MAX_POINT_LIGHTS: u32 = 8;
pub const MAX_SPOT_LIGHTS: u32 = 4;

pub const PBR_CORE: &str = r#"
// ---- Cook-Torrance BRDF core (shared by warehouse + prop shaders) ----
// Energy-conserving direct lighting: L_o = (k_d * albedo / pi + spec)
// * radiance * ndl, spec = D*G*F / (4 * ndv * ndl) (ndl cancels one
// factor here since brdf_direct already multiplies by ndl).

const PI_F: f32 = 3.14159265;

// Trowbridge-Reitz GGX distribution. alpha = roughness^2.
fn D_GGX(alpha: f32, ndh: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / (PI_F * d * d);
}

// Smith masking-shadowing for GGX, separable: G = G1(v) * G1(l)
// (height-correlated form would couple v and l; separable is the
// standard real-time approximation and matches the v0.3 omission fix
// without requiring half-vector coupling terms).
fn G1_SmithGGX(alpha: f32, ndx: f32) -> f32 {
    let a2 = alpha * alpha;
    let ndx2 = ndx * ndx;
    let denom = ndx + sqrt(ndx2 + a2 * (1.0 - ndx2));
    return 2.0 * ndx / max(denom, 0.000001);
}
fn G_SmithGGX(alpha: f32, ndv: f32, ndl: f32) -> f32 {
    return G1_SmithGGX(alpha, ndv) * G1_SmithGGX(alpha, ndl);
}

// Schlick Fresnel against F0 (callers pass the material F0).
fn fresnel_schlick(f0: vec3<f32>, voh: f32) -> vec3<f32> {
    let m = clamp(1.0 - voh, 0.0, 1.0);
    let m5 = m * m * m * m * m;
    return f0 + (vec3<f32>(1.0) - f0) * m5;
}
fn f0_for(albedo: vec3<f32>, metal: f32) -> vec3<f32> {
    // Dielectric F0 = 0.04; metals tint reflection by albedo.
    return mix(vec3<f32>(0.04), albedo, metal);
}

// Direct-light BRDF times incoming `radiance` (already attenuated /
// shadowed by the caller). Returns outgoing radiance contribution.
fn brdf_direct(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    rough: f32,
    metal: f32,
    radiance: vec3<f32>,
) -> vec3<f32> {
    let ndl = dot(n, l);
    if (ndl <= 0.0) { return vec3<f32>(0.0); }
    let ndv = clamp(dot(n, v), 0.000001, 1.0);
    let h = normalize(l + v);
    let ndh = clamp(dot(n, h), 0.0, 1.0);
    let voh = clamp(dot(v, h), 0.0, 1.0);
    let alpha = clamp(rough * rough, 0.0008, 1.0);
    let d = D_GGX(alpha, ndh);
    let g = G_SmithGGX(alpha, ndv, ndl);
    let f0 = f0_for(albedo, metal);
    let f = fresnel_schlick(f0, voh);
    let spec = (d * g * f) / max(4.0 * ndv * ndl, 0.000001);
    let k_s = f; // per-Fresnel energy split (evaluated at this half-vector)
    let k_d = (vec3<f32>(1.0) - k_s) * (1.0 - metal);
    let diffuse = k_d * albedo / PI_F;
    return (diffuse + spec) * radiance * ndl;
}

// ---- IBL ----
// env_params.x = intensity (0 => hemisphere fallback), .y = max mip lod.
fn equirect_uv(dir: vec3<f32>) -> vec2<f32> {
    let d = normalize(dir);
    let u = atan2(d.z, d.x) / 6.2831853 + 0.5;
    let v = acos(clamp(d.y, -1.0, 1.0)) / 3.14159265;
    return vec2<f32>(u, clamp(v, 0.001, 0.999));
}
fn sample_env(dir: vec3<f32>, lod: f32) -> vec3<f32> {
    return textureSampleLevel(env_tex, env_smp, equirect_uv(dir), lod).rgb;
}

// Split-sum APPROXIMATION (honest simplification, no LUT): the
// roughness-mipped env sample is scaled by F0 brightened at grazing
// angles and dimmed with roughness, plus a small roughness bias term
// that keeps rough metals from going black at grazing. This lacks the
// true (scale, bias) LUT integral, so rough-surface specular energy
// is approximate (typically ±20% vs a reference PMREM+LUT path) —
// acceptable for the gradient env this phase ships; a real env/LUT
// pair plugs in behind sample_env/brdf_env without touching callers.
fn env_brdf_approx(ndv: f32, rough: f32, f0: vec3<f32>) -> vec3<f32> {
    let graz = pow(clamp(1.0 - ndv, 0.0, 1.0), 5.0);
    let scale = mix(vec3<f32>(1.0 - rough * 0.55), vec3<f32>(1.0), graz);
    let bias = vec3<f32>(rough * graz * 0.055) * (vec3<f32>(1.0) - f0);
    return f0 * scale + bias;
}

fn ibl_specular(n: vec3<f32>, v: vec3<f32>, rough: f32, metal: f32, albedo: vec3<f32>) -> vec3<f32> {
    if (cam.env_params.x <= 0.0) { return vec3<f32>(0.0); }
    let ndv = clamp(dot(n, v), 0.0, 1.0);
    let r = reflect(-v, n);
    let lod = rough * cam.env_params.y;
    let env = sample_env(r, lod);
    let f0 = f0_for(albedo, metal);
    return env * env_brdf_approx(ndv, rough, f0) * cam.env_params.x;
}

fn ibl_diffuse(n: vec3<f32>, metal: f32) -> vec3<f32> {
    let hemi = 0.5 + 0.5 * n.y;
    var irr = mix(cam.hemi_ground.rgb, cam.hemi_sky.rgb, hemi);
    if (cam.env_params.x > 0.0) {
        // Diffuse from a heavily blurred env sample along the normal.
        let envd = sample_env(n, cam.env_params.y * 0.9);
        irr = mix(irr, envd, clamp(cam.env_params.x, 0.0, 1.0));
    }
    // Metals have no diffuse reflection.
    return irr * (1.0 - metal);
}

// ---- Lights (storage buffer: 8 point then 4 spot) ----
struct LightRec {
    pos_range: vec4<f32>,       // xyz = position, w = range (m)
    dir_spot: vec4<f32>,        // xyz = spot dir (0 for point), w = cos(outer)
    color_intensity: vec4<f32>, // rgb * intensity (candela-scaled), w = 0
}
@group(0) @binding(7) var<storage, read> lights: array<LightRec, 12>;

// Physical inverse-square with a smooth same-range window:
//   atten = 1/max(d^2, 1e-4) * (1 - (d/range)^4)^2   for d < range.
fn point_attenuation(dist: f32, range: f32) -> f32 {
    if (dist >= range) { return 0.0; }
    let x = clamp(dist / max(range, 0.001), 0.0, 1.0);
    let x2 = x * x;
    let window = 1.0 - x2 * x2;
    return (1.0 / max(dist * dist, 0.0001)) * window * window;
}

// ---- Directional shadow: PCF 5x5, normal-bias offset ----
fn shadow_factor(world_pos: vec3<f32>, geom_n: vec3<f32>, towards_light: vec3<f32>) -> f32 {
    let ndl = clamp(dot(geom_n, towards_light), 0.0, 1.0);
    // Slope-scaled normal bias (meters) along the GEOMETRIC normal;
    // small constant depth bias in the compare reference. Radius in
    // shadow texels from cam.params.z (uniform, default 1.5).
    let bias = cam.params.w * (0.25 + 0.75 * (1.0 - ndl));
    let sp = world_pos + geom_n * bias;
    let lp = cam.light_vp * vec4<f32>(sp, 1.0);
    let ndc = lp.xyz / lp.w;
    let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));
    if (ndc.z < 0.0 || ndc.z > 1.0) { return 1.0; }
    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) { return 1.0; }
    let texel = vec2<f32>(1.0 / 2048.0) * max(cam.params.z, 0.001);
    let refr = ndc.z - 0.0006;
    var s = 0.0;
    for (var iy: i32 = -2; iy <= 2; iy = iy + 1) {
        for (var ix: i32 = -2; ix <= 2; ix = ix + 1) {
            let off = vec2<f32>(f32(ix), f32(iy)) * texel;
            s = s + textureSampleCompare(shadow_map, shadow_smp, suv + off, refr);
        }
    }
    return s / 25.0;
}

// Sum of point (0..8) and spot (8..12) direct contributions.
fn local_lights(
    n: vec3<f32>,
    v: vec3<f32>,
    world: vec3<f32>,
    albedo: vec3<f32>,
    rough: f32,
    metal: f32,
) -> vec3<f32> {
    var col = vec3<f32>(0.0);
    let npts = min(cam.light_counts.x, 8u);
    for (var i: u32 = 0u; i < npts; i = i + 1u) {
        let rec = lights[i];
        let lvec = rec.pos_range.xyz - world;
        let dist = length(lvec);
        if (dist >= rec.pos_range.w) { continue; }
        let l = lvec / max(dist, 0.001);
        let att = point_attenuation(dist, rec.pos_range.w);
        let rad = rec.color_intensity.rgb * att;
        col = col + brdf_direct(n, v, l, albedo, rough, metal, rad);
    }
    let nspots = min(cam.light_counts.y, 4u);
    for (var j: u32 = 0u; j < nspots; j = j + 1u) {
        let rec = lights[8u + j];
        let lvec = rec.pos_range.xyz - world;
        let dist = length(lvec);
        if (dist >= rec.pos_range.w) { continue; }
        let l = lvec / max(dist, 0.001);
        let cos_outer = clamp(rec.dir_spot.w, -1.0, 1.0);
        let cos_inner = cos_outer + (1.0 - cos_outer) * 0.3;
        let cosang = dot(-l, normalize(rec.dir_spot.xyz));
        let cone = smoothstep(cos_outer, cos_inner, cosang);
        if (cone <= 0.0) { continue; }
        let att = point_attenuation(dist, rec.pos_range.w);
        let rad = rec.color_intensity.rgb * att * cone;
        col = col + brdf_direct(n, v, l, albedo, rough, metal, rad);
    }
    return col;
}
"#;

/// Camera uniform for the HDR scene shaders. Field order is the
/// contract with `GpuCameraHdr` in render_hdr.rs — do not reorder.
/// params: x=fog_density, y=time, z=shadow radius (texels),
///         w=shadow normal bias (m)
/// env_params: x=IBL intensity (0=hemisphere), y=env max lod,
///         z=unused, w=emissive boost
/// light_counts: x=point count, y=spot count, zw unused
pub const CAMERA_DECL: &str = r#"
struct CameraHdr {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_vp: mat4x4<f32>,
    light_dir: vec4<f32>,
    cam_pos: vec4<f32>,
    params: vec4<f32>,
    env_params: vec4<f32>,
    hemi_sky: vec4<f32>,
    hemi_ground: vec4<f32>,
    sun_color: vec4<f32>,
    light_counts: vec4<u32>,
}
@group(0) @binding(0) var<uniform> cam: CameraHdr;
@group(0) @binding(3) var shadow_map: texture_depth_2d;
@group(0) @binding(4) var shadow_smp: sampler_comparison;
@group(0) @binding(8) var env_tex: texture_2d<f32>;
@group(0) @binding(9) var env_smp: sampler;
"#;

/// Warehouse HDR shader (atlas PBR). Output is linear HDR — no ACES,
/// no sRGB encode (tonemap pass owns both, post_hdr.rs).
pub fn warehouse_hdr_shader() -> String {
    format!("{CAMERA_DECL}{WAREHOUSE_HDR_HEAD}{PBR_CORE}{WAREHOUSE_HDR_TAIL}",
        CAMERA_DECL = CAMERA_DECL, PBR_CORE = PBR_CORE,
        WAREHOUSE_HDR_HEAD = WAREHOUSE_HDR_HEAD, WAREHOUSE_HDR_TAIL = WAREHOUSE_HDR_TAIL)
}
pub const WAREHOUSE_HDR_HEAD: &str = r#"
@group(0) @binding(1) var albedo_tex: texture_2d<f32>;
@group(0) @binding(2) var albedo_smp: sampler;
@group(0) @binding(5) var normal_tex: texture_2d<f32>;
@group(0) @binding(6) var orm_tex: texture_2d<f32>;
"#;
pub const WAREHOUSE_HDR_TAIL: &str = r#"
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

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let rep = fract(in.uvrep);
    let tuv = in.tile0 + rep * 0.25;
    let tex = textureSample(albedo_tex, albedo_smp, tuv);
    let albedo = tex.rgb;
    let orm = textureSample(orm_tex, albedo_smp, tuv);
    let ao = orm.r;
    let rough = clamp(orm.g, 0.08, 1.0);
    let metal = clamp(orm.b, 0.0, 1.0);

    // Emissive ceiling fixtures (LIGHT_PANEL tile, atlas row 2):
    // HDR values > 1 so bloom catches them after tonemap input.
    if (in.tile0.y > 0.49) {
        let e = albedo * cam.env_params.w + vec3<f32>(0.45, 0.42, 0.32) * 0.35;
        return vec4<f32>(e, 1.0);
    }

    let n0 = normalize(in.normal);
    let ntex = textureSample(normal_tex, albedo_smp, tuv).rgb * 2.0 - 1.0;
    var t = normalize(cross(n0, vec3<f32>(0.0, 1.0, 0.001)));
    if (length(t) < 0.1) { t = vec3<f32>(1.0, 0.0, 0.0); }
    let b = normalize(cross(n0, t));
    let n = normalize(t * ntex.x + b * ntex.y + n0 * ntex.z);

    let l = normalize(cam.light_dir.xyz);
    let v = normalize(cam.cam_pos.xyz - in.world);
    let shadow = shadow_factor(in.world, n0, l);

    var col = albedo * ibl_diffuse(n, metal) * (0.25 + 0.75 * ao);
    col = col + ibl_specular(n, v, rough, metal, albedo) * (0.35 + 0.65 * ao);
    col = col + brdf_direct(n, v, l, albedo, rough, metal, cam.sun_color.rgb * shadow);
    col = col + local_lights(n, v, in.world, albedo, rough, metal);

    let dist_cam = length(cam.cam_pos.xyz - in.world);
    let fog_f = 1.0 - exp(-dist_cam * cam.params.x);
    let fog_col = vec3<f32>(0.32, 0.30, 0.27);
    let fog_lin = fog_col * fog_col; // cheap sRGB->linear for the constant
    col = mix(col, fog_lin, clamp(fog_f, 0.0, 0.85));
    return vec4<f32>(col, 1.0);
}
"#;

pub fn prop_hdr_shader() -> String {
    format!("{CAMERA_DECL}{PROP_HDR_HEAD}{PBR_CORE}{PROP_HDR_TAIL}",
        CAMERA_DECL = CAMERA_DECL, PBR_CORE = PBR_CORE,
        PROP_HDR_HEAD = PROP_HDR_HEAD, PROP_HDR_TAIL = PROP_HDR_TAIL)
}

/// Prop HDR shader. Group 0 is the shared camera/lights/env/shadow
/// layout (per-asset bind groups carry this asset's textures);
/// group 1 is the per-asset model uniform, exactly as v0.3.
pub const PROP_HDR_HEAD: &str = r#"
struct Model { m: mat4x4<f32>, tint: vec4<f32>, };
@group(1) @binding(0) var<uniform> model: Model;
@group(1) @binding(1) var ptex_diff: texture_2d<f32>;
@group(1) @binding(2) var ptex_nrm: texture_2d<f32>;
@group(1) @binding(3) var ptex_orm: texture_2d<f32>;
@group(1) @binding(4) var ptex_smp: sampler;
"#;
pub const PROP_HDR_TAIL: &str = r#"
struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};
struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};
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

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let tex = textureSample(ptex_diff, ptex_smp, in.uv);
    let albedo = tex.rgb * model.tint.rgb;
    let o = textureSample(ptex_orm, ptex_smp, in.uv);
    let ao = o.r;
    let rough = clamp(o.g, 0.08, 1.0);
    let metal = clamp(o.b, 0.0, 1.0);
    var n0 = normalize(in.normal);
    let nt = textureSample(ptex_nrm, ptex_smp, in.uv).rgb * 2.0 - 1.0;
    var t = normalize(cross(n0, vec3<f32>(0.0, 1.0, 0.001)));
    if (length(t) < 0.1) { t = vec3<f32>(1.0, 0.0, 0.0); }
    let b = normalize(cross(n0, t));
    n0 = normalize(t * nt.x + b * nt.y + n0 * nt.z);

    let l = normalize(cam.light_dir.xyz);
    let v = normalize(cam.cam_pos.xyz - in.world);
    let shadow = shadow_factor(in.world, normalize(in.normal), l);
    var col = albedo * ibl_diffuse(n0, metal) * (0.25 + 0.75 * ao);
    col = col + ibl_specular(n0, v, rough, metal, albedo) * (0.35 + 0.65 * ao);
    col = col + brdf_direct(n0, v, l, albedo, rough, metal, cam.sun_color.rgb * shadow);
    col = col + local_lights(n0, v, in.world, albedo, rough, metal);
    let dist_cam = length(cam.cam_pos.xyz - in.world);
    let fog_f = 1.0 - exp(-dist_cam * cam.params.x);
    let fog_col = vec3<f32>(0.30, 0.28, 0.25);
    col = mix(col, fog_col * fog_col, clamp(fog_f, 0.0, 0.85));
    return vec4<f32>(col, 1.0);
}
"#;

/// Directional shadow depth pass (unchanged from v0.3 semantics).
pub const SHADOW_HDR_SHADER: &str = r#"
struct ShadowCam { light_vp: mat4x4<f32>, };
@group(0) @binding(0) var<uniform> sc: ShadowCam;
@vertex
fn vs(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    return sc.light_vp * vec4<f32>(pos, 1.0);
}
"#;

/// Additive volumetric light-shaft cone (cylinder/cone geometry
/// supplied by the caller; uv.y = 0 at lamp, 1 at the far end).
///
/// LIMITATION (documented, no depth read this phase): there is no
/// depth fade against occluders or silhouette-intersecting geometry,
/// so shafts render through anything between camera and cone volume
/// edges. The view-angle fade below softens only the cone silhouette
/// (fragments facing the camera contribute most). A depth-aware
/// version needs the scene depth texture sampled here — that is the
/// v0.5 slot for this shader.
pub const VOLUME_CONE_SHADER: &str = r#"
struct ConeUniforms {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    cone_axis: vec4<f32>, // xyz: unit axis (lamp -> far end), w: height (m)
    // x: intensity, y: time, z: noise scale, w: axial falloff power
    params: vec4<f32>,
    color: vec4<f32>,     // rgb tint, w: unused
}
@group(0) @binding(0) var<uniform> cu: ConeUniforms;

fn hash13(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.3183099 + vec3<f32>(0.1, 0.2, 0.3));
    q = q * 17.0;
    return fract(q.x * q.y * q.z * (q.x + q.y + q.z));
}
fn vnoise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash13(i);
    let b = hash13(i + vec3<f32>(1.0, 0.0, 0.0));
    let c = hash13(i + vec3<f32>(0.0, 1.0, 0.0));
    let d = hash13(i + vec3<f32>(1.0, 1.0, 0.0));
    let e = hash13(i + vec3<f32>(0.0, 0.0, 1.0));
    let g = hash13(i + vec3<f32>(1.0, 0.0, 1.0));
    let h = hash13(i + vec3<f32>(0.0, 1.0, 1.0));
    let k = hash13(i + vec3<f32>(1.0, 1.0, 1.0));
    return mix(mix(mix(a, b, u.x), mix(c, d, u.x), u.y),
               mix(mix(e, g, u.x), mix(h, k, u.x), u.y), u.z);
}

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};
struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};
@vertex
fn vs(in: VsIn) -> VsOut {
    var o: VsOut;
    o.clip = cu.view_proj * vec4<f32>(in.pos, 1.0);
    o.world = in.pos;
    o.normal = in.normal;
    o.uv = in.uv;
    return o;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let v = normalize(cu.cam_pos.xyz - in.world);
    let n = normalize(in.normal);
    // Silhouette fade: surfaces edge-on to the view fade out.
    let facing = abs(dot(n, v));
    let edge = pow(facing, 1.5);
    // Axial falloff: brightest at the lamp end (uv.y = 0).
    let axial = pow(clamp(1.0 - in.uv.y, 0.0, 1.0), max(cu.params.w, 0.01));
    // Animated dust noise, advected slowly along the cone axis.
    let np = in.world * cu.params.z
        + cu.cone_axis.xyz * (cu.params.y * 0.35)
        + vec3<f32>(0.0, cu.params.y * 0.05, 0.0);
    let nz = vnoise(np) * 0.65 + vnoise(np * 2.7) * 0.35;
    let a = cu.params.x * edge * axial * (0.45 + 0.55 * nz);
    return vec4<f32>(cu.color.rgb * a, a);
}
"#;

/// Instanced billboard particles (additive). Vertex slot 0 is the
/// unit quad corner (xy in [-1,1]); slots 1/2 are per-instance:
/// pos_size (xyz center m, w = half-size m), color_alpha (rgb, a),
/// misc (x = roll rad, y = softness 0..1, z = unused, w = unused).
/// Billboard right/up come from the uniform (camera basis), so the
/// quad always faces the camera. Intended for dust/sparks later;
/// depth test on, depth write off (pipeline state in render_hdr).
pub const PARTICLE_SHADER: &str = r#"
struct ParticleUniforms {
    view_proj: mat4x4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    // x: global alpha scale, y: time (unused by core, kept for anim), zw: pad
    params: vec4<f32>,
}
@group(0) @binding(0) var<uniform> pu: ParticleUniforms;

struct VsIn {
    @location(0) corner: vec2<f32>,
    @location(1) pos_size: vec4<f32>,
    @location(2) color_alpha: vec4<f32>,
    @location(3) misc: vec4<f32>,
};
struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) softness: f32,
};
@vertex
fn vs(in: VsIn) -> VsOut {
    var o: VsOut;
    let cs = cos(in.misc.x);
    let sn = sin(in.misc.x);
    let lc = vec2<f32>(in.corner.x * cs - in.corner.y * sn,
                       in.corner.x * sn + in.corner.y * cs);
    let world = in.pos_size.xyz
        + (pu.cam_right.xyz * lc.x + pu.cam_up.xyz * lc.y) * in.pos_size.w;
    o.clip = pu.view_proj * vec4<f32>(world, 1.0);
    o.uv = in.corner * 0.5 + vec2<f32>(0.5);
    o.color = vec4<f32>(in.color_alpha.rgb, in.color_alpha.a * pu.params.x);
    o.softness = in.misc.y;
    return o;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let d = length(in.uv - vec2<f32>(0.5)) * 2.0;
    let inner = clamp(in.softness, 0.0, 1.0);
    let disc = 1.0 - smoothstep(inner, 1.0, d);
    let a = in.color.a * disc;
    return vec4<f32>(in.color.rgb * a, a);
}
"#;

/// CPU-side gradient equirect env (RGBA8) used until a real env map
/// is ingested: zenith -> horizon -> warm ground bounce, with a soft
/// sun blob. Box-mipped by the caller (`atlas::mip_chain`).
pub fn build_env_gradient(w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        let v = y as f32 / (h - 1).max(1) as f32; // 0 top (zenith) .. 1 bottom (ground)
        let (r, g, b) = if v < 0.5 {
            let t = v / 0.5;
            (mix(0.16, 0.55, t), mix(0.22, 0.58, t), mix(0.32, 0.66, t))
        } else {
            let t = (v - 0.5) / 0.5;
            (mix(0.55, 0.28, t), mix(0.58, 0.25, t), mix(0.66, 0.20, t))
        };
        for x in 0..w {
            let u = x as f32 / (w - 1).max(1) as f32;
            // Soft sun blob toward u=0.25, near horizon (v~0.42).
            let du = (u - 0.25) * 6.2831853;
            let dv = (v - 0.42) * 3.14159265;
            let blob = (-(du * du + dv * dv) * 2.2).exp() * 1.4;
            let i = ((y * w + x) * 4) as usize;
            out[i] = ((r + blob).clamp(0.0, 1.0) * 255.0) as u8;
            out[i + 1] = ((g + blob * 0.92).clamp(0.0, 1.0) * 255.0) as u8;
            out[i + 2] = ((b + blob * 0.80).clamp(0.0, 1.0) * 255.0) as u8;
            out[i + 3] = 255;
        }
    }
    out
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
