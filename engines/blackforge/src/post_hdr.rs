//! BLACK FORGE post-processing WGSL (SSAO-lite, bloom, TAA, tonemap).
//!
//! Every pass is a fullscreen triangle (`FULLSCREEN_VS`, drawn with
//! `draw(0..3)`, no vertex buffers). Full chunk strings (`*_BODY`) are
//! combined with the shared vertex chunk by the builder fns at the
//! bottom, so each body stays focused and each program is standalone.
//!
//! Pipeline order in `RendererHdr::render_frame`:
//!   scene HDR -> SSAO (depth view) -> bloom (bright + separable blur)
//!   -> TAA resolve (HDR history) -> tonemap (+bloom +AO) -> sRGB bytes.
//! AO and bloom are composited inside the tonemap pass, so neither the
//! bloom nor the AO smears temporally; only the base HDR color is
//! temporally accumulated. There is intentionally no G-buffer.

/// Shared fullscreen-triangle vertex shader. Positions (-1,-1),(3,-1),
/// (-1,3) cover the screen; uv.x runs left->right, uv.y runs
/// top->bottom (0 at the top row) to match wgpu texture addressing.
pub const FULLSCREEN_VS: &str = r#"
// Fullscreen triangle; uv.y = 0 at the top of the framebuffer.
struct FsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> FsOut {
    let p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let xy = p[vi];
    var o: FsOut;
    o.clip = vec4<f32>(xy, 0.0, 1.0);
    o.uv = vec2<f32>(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5);
    return o;
}
"#;

/// SSAO-lite (half-res target, G-buffer-free).
///
/// Depth comes from the MSAA scene depth texture sampled as
/// `texture_depth_multisampled_2d` sample 0 (see render_hdr.rs for why
/// a depth resolve is unavailable in wgpu). World positions and the
/// surface normal are reconstructed in-shader from depth neighbours
/// via the inverse view-projection; occluders are reconstructed the
/// same way at projected sample positions. Kernel: 12 fixed hemisphere
/// taps (spiral-ish, z along the normal), per-pixel rotation by an
/// integer hash of the pixel coordinate — fully deterministic across
/// devices (no sin-hash). Tap count is clamped from `params2.z`.
pub const SSAO_BODY: &str = r#"
struct SsaoParams {
    inv_view_proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    // radius (world, m), bias along normal (m), strength, contrast pow
    params: vec4<f32>,
    // full-res depth width, full-res depth height, tap count (<=12), pad
    params2: vec4<f32>,
}
@group(0) @binding(0) var<uniform> sp: SsaoParams;
@group(0) @binding(1) var depth_ms: texture_depth_multisampled_2d;

// Fixed hemisphere kernel, z along the surface normal, spread over
// azimuths with varied elevation so grazing taps exist too.
const SSAO_KERNEL: array<vec3<f32>, 12> = array<vec3<f32>, 12>(
    vec3<f32>( 0.12, -0.34, 0.93),
    vec3<f32>(-0.55,  0.21, 0.81),
    vec3<f32>( 0.71,  0.43, 0.55),
    vec3<f32>(-0.23, -0.72, 0.65),
    vec3<f32>( 0.44, -0.10, 0.89),
    vec3<f32>(-0.84, -0.37, 0.41),
    vec3<f32>( 0.06,  0.88, 0.47),
    vec3<f32>( 0.87, -0.49, 0.14),
    vec3<f32>(-0.41,  0.66, 0.63),
    vec3<f32>( 0.29,  0.57, 0.76),
    vec3<f32>(-0.68,  0.05, 0.73),
    vec3<f32>( 0.53, -0.77, 0.36),
);

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}
fn hash01(seed: u32) -> f32 {
    return f32(hash_u32(seed) & 0x00ffffffu) / 16777216.0;
}

fn load_depth(texel: vec2<i32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(depth_ms));
    let c = clamp(texel, vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(depth_ms, c, 0);
}

// NDC depth from the Depth32Float buffer goes straight into the
// inverse-projection clip z (works for both [0,1] and GL-style
// projections, since we invert exactly the matrix that produced it).
fn reconstruct(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let p = sp.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
    return p.xyz / max(p.w, 0.000001);
}

@fragment
fn fs(in: FsOut) -> @location(0) vec4<f32> {
    let full = vec2<f32>(sp.params2.x, sp.params2.y);
    let texel = vec2<i32>(floor(in.uv * full));
    let center_uv = (vec2<f32>(texel) + vec2<f32>(0.5)) / full;
    let d0 = load_depth(texel);
    if (d0 >= 0.99999) { return vec4<f32>(1.0, 1.0, 1.0, 1.0); }
    let center = reconstruct(center_uv, d0);

    // Normal from neighbouring depth reconstructions (no G-buffer).
    let wl = reconstruct((vec2<f32>(texel - vec2<i32>(1, 0)) + vec2<f32>(0.5)) / full, load_depth(texel - vec2<i32>(1, 0)));
    let wr = reconstruct((vec2<f32>(texel + vec2<i32>(1, 0)) + vec2<f32>(0.5)) / full, load_depth(texel + vec2<i32>(1, 0)));
    let wu = reconstruct((vec2<f32>(texel - vec2<i32>(0, 1)) + vec2<f32>(0.5)) / full, load_depth(texel - vec2<i32>(0, 1)));
    let wd = reconstruct((vec2<f32>(texel + vec2<i32>(0, 1)) + vec2<f32>(0.5)) / full, load_depth(texel + vec2<i32>(0, 1)));
    let cr = cross(wr - wl, wd - wu);
    let cr2 = dot(cr, cr);
    if (cr2 < 0.0000000001) { return vec4<f32>(1.0, 1.0, 1.0, 1.0); }
    var n = cr / sqrt(cr2);
    let to_cam = normalize(sp.cam_pos.xyz - center);
    if (dot(n, to_cam) < 0.0) { n = -n; }

    // Tangent basis, robust near-vertical normals, rotated per pixel
    // by the integer hash so fixed kernel taps decorrelate spatially.
    var axis = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(n.y) > 0.93) { axis = vec3<f32>(1.0, 0.0, 0.0); }
    let t0 = normalize(cross(axis, n));
    let b0 = normalize(cross(n, t0));
    let seed = u32(texel.x) * 1973u + u32(texel.y) * 9277u + 17u;
    let ang = hash01(seed) * 6.2831853;
    let cs = cos(ang);
    let sn = sin(ang);
    let t = t0 * cs + b0 * sn;
    let b = b0 * cs - t0 * sn;

    let taps = u32(clamp(sp.params2.z, 1.0, 12.0));
    var occ = 0.0;
    for (var i: u32 = 0u; i < 12u; i = i + 1u) {
        if (i >= taps) { break; }
        let k = SSAO_KERNEL[i];
        // Tap scale grows with index so near taps bias-observe contact
        // detail and far taps catch broader occlusion.
        let scale = 0.15 + 0.85 * (f32(i) + 0.5) / 12.0;
        let sample_world = center + (t * k.x + b * k.y + n * k.z) * sp.params.x * scale;
        let clip = sp.view_proj * vec4<f32>(sample_world, 1.0);
        if (clip.w <= 0.0) { continue; }
        let suv = vec2<f32>(
            clip.x / clip.w * 0.5 + 0.5,
            1.0 - (clip.y / clip.w * 0.5 + 0.5),
        );
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) { continue; }
        let stex = vec2<i32>(floor(suv * full));
        let sd = load_depth(stex);
        if (sd >= 0.99999) { continue; }
        let suv_c = (vec2<f32>(stex) + vec2<f32>(0.5)) / full;
        let occluder = reconstruct(suv_c, sd);
        let dv = occluder - center;
        let dist = length(dv);
        // Range + bias weighting. (smoothstep needs edge0 < edge1,
        // hence the 1.0 - form for the falloff.)
        let w_range = 1.0 - smoothstep(sp.params.x * 0.4, sp.params.x, dist);
        let w = w_range * step(sp.params.y, dot(dv, n));
        occ = occ + w;
    }
    var ao = 1.0 - clamp(occ / f32(taps), 0.0, 1.0) * sp.params.z;
    ao = pow(clamp(ao, 0.0, 1.0), sp.params.w);
    return vec4<f32>(ao, ao, ao, 1.0);
}
"#;

/// Bloom bright-pass: soft-threshold extraction of the HDR scene.
/// `params.x` = threshold (linear luminance), `params.y` = soft-knee
/// span above the threshold. Hard-clipped highlights stay excluded,
/// values below threshold contribute nothing.
pub const BRIGHT_BODY: &str = r#"
struct BrightParams {
    // x: threshold, y: knee span, z/w: unused
    params: vec4<f32>,
}
@group(0) @binding(0) var<uniform> bp: BrightParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_smp: sampler;

@fragment
fn fs(in: FsOut) -> @location(0) vec4<f32> {
    let c = textureSample(src_tex, src_smp, in.uv).rgb;
    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let knee = max(bp.params.y, 0.001);
    let w = smoothstep(bp.params.x, bp.params.x + knee, lum);
    return vec4<f32>(c * w, 1.0);
}
"#;

/// Separable blur, one axis per dispatch (direction in the uniform).
/// 13-tap Gaussian, sigma = 2 texels of the *target* resolution;
/// the host scales `dir_texel` for wider second-iteration taps.
/// Weights normalized (sum = 0.999966; residue is invisible).
pub const BLUR_BODY: &str = r#"
struct BlurParams {
    // xy: per-tap texel step for this axis (already scaled), zw: unused
    dir_texel: vec4<f32>,
}
@group(0) @binding(0) var<uniform> bp: BlurParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_smp: sampler;

const BLUR_W: array<f32, 7> = array<f32, 7>(
    0.19968, 0.17622, 0.12110, 0.06483, 0.02701, 0.008767, 0.002216,
);

@fragment
fn fs(in: FsOut) -> @location(0) vec4<f32> {
    var acc = textureSample(src_tex, src_smp, in.uv).rgb * BLUR_W[0];
    for (var i: u32 = 1u; i < 7u; i = i + 1u) {
        let off = bp.dir_texel.xy * f32(i);
        let a = textureSample(src_tex, src_smp, in.uv + off).rgb;
        let b = textureSample(src_tex, src_smp, in.uv - off).rgb;
        acc = acc + (a + b) * BLUR_W[i];
    }
    return vec4<f32>(acc, 1.0);
}
"#;

/// HDR temporal resolve (TAA-lite, static-camera accumulation).
///
/// No velocity buffer this phase: history is sampled at the same
/// texel plus the projection-jitter delta (prev - current, in UV),
/// so the resolve is exact for static cameras and degrades to a
/// soft accumulation (with AABB ghost rejection) for moving ones —
/// the intended use is cinematic stills/short moves where the
/// camera path is known. History is clamped to the 3x3 current-frame
/// AABB (component-wise, no variance clip) before blending.
/// `params.x` = blend factor toward current (1.0 = bypass / first
/// frame / camera cut — the host owns validity tracking).
pub const TAA_BODY: &str = r#"
struct TaaParams {
    // x: blend to current, y/z: history uv delta (prev-curr jitter), w: pad
    params: vec4<f32>,
    // xy: current-frame texel size in uv, zw: unused
    texel: vec4<f32>,
}
@group(0) @binding(0) var<uniform> tp: TaaParams;
@group(0) @binding(1) var current_tex: texture_2d<f32>;
@group(0) @binding(2) var history_tex: texture_2d<f32>;
@group(0) @binding(3) var taa_smp: sampler;

@fragment
fn fs(in: FsOut) -> @location(0) vec4<f32> {
    let c0 = textureSample(current_tex, taa_smp, in.uv).rgb;
    var cmin = c0;
    var cmax = c0;
    for (var iy: i32 = -1; iy <= 1; iy = iy + 1) {
        for (var ix: i32 = -1; ix <= 1; ix = ix + 1) {
            if (ix == 0 && iy == 0) { continue; }
            let off = vec2<f32>(f32(ix), f32(iy)) * tp.texel.xy;
            let c = textureSample(current_tex, taa_smp, in.uv + off).rgb;
            cmin = min(cmin, c);
            cmax = max(cmax, c);
        }
    }
    let hist = textureSample(history_tex, taa_smp, in.uv + tp.params.yz).rgb;
    let clamped = clamp(hist, cmin, cmax);
    let outc = mix(clamped, c0, clamp(tp.params.x, 0.0, 1.0));
    return vec4<f32>(outc, 1.0);
}
"#;

/// Tonemap + grade + encode. Input is linear HDR (the TAA resolve),
/// plus additive bloom and multiplicative half-res AO sampled here.
/// AO multiplies the scene term only (bloom is added after), so
/// bright emitters are not darkened by neighbouring occlusion —
/// a deliberate approximation of lacking an albedo G-buffer.
///
/// Encode modes (`p1.y`): 0 = raw linear (debug), 1 = pow-2.2 gamma,
/// 2 = piecewise sRGB. The destination texture is `Rgba8Unorm`
/// (NOT *Srgb) precisely because the encode happens here; writing
/// mode-2 output to an *Srgb target would double-encode.
pub const TONEMAP_BODY: &str = r#"
struct TonemapParams {
    // x: exposure, y: bloom strength, z: ao strength, w: saturation
    p0: vec4<f32>,
    // x: vignette strength, y: encode mode (0/1/2), z/w: unused
    p1: vec4<f32>,
}
@group(0) @binding(0) var<uniform> tp: TonemapParams;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var bloom_tex: texture_2d<f32>;
@group(0) @binding(3) var ao_tex: texture_2d<f32>;
@group(0) @binding(4) var tone_smp: sampler;

// ACES fitted curve (Narkowicz), same constants as the v0.3 shader.
fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs(in: FsOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(hdr_tex, tone_smp, in.uv).rgb;
    let ao = textureSample(ao_tex, tone_smp, in.uv).r;
    let bl = textureSample(bloom_tex, tone_smp, in.uv).rgb;
    let ao_mix = mix(1.0, ao, clamp(tp.p0.z, 0.0, 1.0));
    var col = (hdr * ao_mix + bl * tp.p0.y) * tp.p0.x;
    col = aces(col);
    let lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    col = mix(vec3<f32>(lum), col, tp.p0.w);
    // Vignette in display space, radial around uv center.
    let dv = in.uv - vec2<f32>(0.5);
    let d2 = dot(dv, dv);
    col = col * clamp(1.0 - tp.p1.x * d2 * 2.4, 0.0, 1.0);
    // Optional gamma / sRGB encode (shader-side; target is raw Unorm).
    var enc = col;
    if (tp.p1.y > 1.5) {
        enc = select(
            col * 12.92,
            1.055 * pow(max(col, vec3<f32>(0.0)), vec3<f32>(0.41666667)) - vec3<f32>(0.055),
            col > vec3<f32>(0.0031308),
        );
    } else if (tp.p1.y > 0.5) {
        enc = pow(max(col, vec3<f32>(0.0)), vec3<f32>(0.45454545));
    }
    return vec4<f32>(enc, 1.0);
}
"#;

pub fn ssao_shader() -> String {
    format!("{FULLSCREEN_VS}\n{SSAO_BODY}")
}

pub fn bright_pass_shader() -> String {
    format!("{FULLSCREEN_VS}\n{BRIGHT_BODY}")
}

pub fn blur_shader() -> String {
    format!("{FULLSCREEN_VS}\n{BLUR_BODY}")
}

pub fn taa_shader() -> String {
    format!("{FULLSCREEN_VS}\n{TAA_BODY}")
}

pub fn tonemap_shader() -> String {
    format!("{FULLSCREEN_VS}\n{TONEMAP_BODY}")
}
