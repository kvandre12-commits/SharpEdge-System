//! Materials & Lighting lane for Operation BLACK FORGE v0.4.
//! Pure-CPU procedural texture generation, dependency-light (glam, std only).
//! Follows atlas.rs idioms: hash2/fbm deterministic noise, ORM packing, tile pipelines.

use glam::Vec3;
use std::ops::BitAnd;

/// Material flags as plain u32 bitfield.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaterialFlags(pub u32);

impl Default for MaterialFlags {
    fn default() -> Self { MaterialFlags(0) }
}

impl MaterialFlags {
    pub const MIRROR_GLAZING: MaterialFlags = MaterialFlags(1 << 0);
    pub const EMISSIVE: MaterialFlags = MaterialFlags(1 << 1);
    pub const METALLIC: MaterialFlags = MaterialFlags(1 << 2);
    pub const ROUGHNESS_ANISOTROPIC: MaterialFlags = MaterialFlags(1 << 3);
    pub const HAZARD_STRIPE: MaterialFlags = MaterialFlags(1 << 4);
    pub const RIVETED: MaterialFlags = MaterialFlags(1 << 5);

    pub const fn bits(self) -> u32 { self.0 }
    pub const fn contains(self, other: MaterialFlags) -> bool {
        (self.0 & other.0) == other.0
    }
    pub const fn union(self, other: MaterialFlags) -> MaterialFlags {
        MaterialFlags(self.0 | other.0)
    }
}

/// Base material definition: all values are linear/physical units.
/// - base_color: linear RGB (sRGB-expanded at shader load, not here)
/// - roughness: 0.0 = mirror, 1.0 = diffuse
/// - metalness: 0.0 = dielectric, 1.0 = metal
/// - emissive: linear RGB
/// - ao_strength / normal_strength: scale factors
/// - flags: MaterialFlags bitfield
#[derive(Clone, Copy, Debug)]
pub struct ForgeMaterial {
    pub base_color: Vec3,
    pub roughness: f32,
    pub metalness: f32,
    pub emissive: Vec3,
    pub emissive_intensity: f32,
    pub ao_strength: f32,
    pub normal_strength: f32,
    pub flags: MaterialFlags,
}

/// Procedural surface maps generated from a deterministic (seed, material_id) pair.
#[derive(Clone, Debug)]
pub struct SurfaceMaps {
    /// Albedo RGBA (R=base_color_r, G=base_color_g, B=base_color_b, A=roughness*255)
    pub albedo_rgba: Vec<u8>,
    /// Tangent-space normal map RGB, from Sobel height-gradient of generated heightfield.
    pub normal_rgba: Vec<u8>,
    /// ORM packed: R=AO, G=roughness, B=metalness, A=unused/255
    pub orm_rgba: Vec<u8>,
}

/// Deterministic LCG hash2 (from atlas.rs idioms).
fn hash2(x: u32, y: u32) -> u32 {
    let mut h = x.wrapping_mul(0x9E3779B1) ^ y.wrapping_mul(0x85EBCA6B);
    h ^= h >> 13;
    h.wrapping_mul(0xC2B2AE35)
}

/// Single-octave noise value in [0,1].
fn noise(x: u32, y: u32) -> f32 {
    (hash2(x, y) % 10000) as f32 / 10000.0
}

/// Fractal Brownian Motion, 4 octaves. Same signature as atlas.rs.
fn fbm(x: u32, y: u32) -> f32 {
    let mut v = 0.0;
    let mut amp = 0.55;
    let mut fx = x;
    let mut fy = y;
    for _ in 0..4 {
        v += noise(fx, fy) * amp;
        fx *= 2;
        fy *= 2;
        amp *= 0.5;
    }
    (v * 1.6).min(1.0)
}

/// Height value at (x,y) derived from fbm. Used as heightfield for normal/Sobel generation.
fn height(x: u32, y: u32, seed: u32) -> f32 {
    // Incorporate seed so different seeds produce different heightfields.
    let h = hash2(x, y).wrapping_add(seed);
    fbm(h & 0xFFFF, (h >> 16) & 0xFFFF)
}

/// Sobel operators for heightfield gradient.
fn sobel_x(heightf: &[f32], w: u32, x: u32, y: u32) -> f32 {
    let mut s = 0.0;
    // 3x3 kernel with weights [-1, 0, 1; -2, 0, 2; -1, 0, 1]
    if x > 0 && x < w.saturating_sub(1) && y > 0 {
        s -= height(x - 1, y - 1, 0) * 1.0;
        s += height(x + 1, y - 1, 0) * 1.0;
        s -= 2.0 * height(x - 1, y, 0);
        s += 2.0 * height(x + 1, y, 0);
        s -= height(x - 1, y + 1, 0);
        s += height(x + 1, y + 1, 0);
    }
    s
}

fn sobel_y(heightf: &[f32], w: u32, x: u32, y: u32) -> f32 {
    let mut s = 0.0;
    if x > 0 && x < w.saturating_sub(1) && y > 0 {
        s -= height(x - 1, y - 1, 0) * 1.0;
        s += height(x - 1, y + 1, 0) * 1.0;
        s -= 2.0 * height(x, y - 1, 0);
        s += 2.0 * height(x, y + 1, 0);
        s -= height(x + 1, y - 1, 0);
        s += height(x + 1, y + 1, 0);
    }
    s
}

/// Pack AO (R), roughness (G), metalness (B) into [u8;4].
fn pack_orm(ao: f32, roughness: f32, metalness: f32) -> [u8; 4] {
    [
        (ao.clamp(0.0, 1.0) * 255.0) as u8,
        (roughness.clamp(0.0, 1.0) * 255.0) as u8,
        (metalness.clamp(0.0, 1.0) * 255.0) as u8,
        255,
    ]
}

/// Procedural surface generator using deterministic hash noise.
/// Same (seed, material_id, size) -> same bytes guarantee.
pub fn generate_surface(seed: u32, material_id: u32, size: u32) -> SurfaceMaps {
    let n = size.max(1) as usize;
    let (base_r, base_g, base_b, base_ao, mut rough, mut metal) = match material_id {
        0 => (0.60f32, 0.60f32, 0.55f32, 0.90f32, 0.85f32, 0.0f32), // concrete
        1 => (0.45, 0.45, 0.46, 0.95, 0.38, 0.9),                    // brushed steel
        2 => (0.30, 0.30, 0.30, 0.85, 0.55, 0.85),                   // diamond plate
        3 => (0.42, 0.26, 0.13, 0.80, 0.75, 0.45),                   // rust
        4 => (0.92, 0.72, 0.08, 0.90, 0.55, 0.0),                    // hazard
        5 => (0.40, 0.41, 0.42, 0.88, 0.45, 0.8),                    // riveted panel
        6 => (0.35, 0.45, 0.52, 1.0, 0.08, 0.9),                     // glass tint
        _ => (0.6, 0.6, 0.55, 0.9, 0.85, 0.0),
    };
    // Heightfield first (tileable-ish via modulo sampling), then albedo.
    let mut hmap = vec![0f32; n * n];
    for y in 0..n {
        for x in 0..n {
            hmap[y * n + x] = height(x as u32, y as u32, seed ^ (material_id.wrapping_mul(0x9E37)));
        }
    }
    let h_at = |x: i32, y: i32, hmap: &[f32]| -> f32 {
        let xi = x.rem_euclid(n as i32) as usize;
        let yi = y.rem_euclid(n as i32) as usize;
        hmap[yi * n + xi]
    };
    let mut albedo = vec![0u8; n * n * 4];
    let mut normal = vec![0u8; n * n * 4];
    let mut orm = vec![0u8; n * n * 4];
    for y in 0..n {
        for x in 0..n {
            let (xu, yu) = (x as u32, y as u32);
            let f1 = fbm(xu, yu);
            let f2 = fbm(xu / 3 + 237, yu / 3 + 113);
            let f3 = fbm(xu / 5 + 71, yu / 5 + 31);
            let h = hmap[y * n + x];
            let (mut r, mut g, mut b, mut ao) = (base_r, base_g, base_b, base_ao);
            match material_id {
                0 => { // concrete: aggregate + stains, height lifts AO variation
                    let v = 0.85 + f2 * 0.3 - (h * 0.1);
                    r *= v; g *= v; b *= v * 0.97;
                    if (x + y) % 32 == 0 { ao *= 0.7; }
                }
                1 => { // brushed steel: streaks stretched along x
                    let streak = 0.85 + f3 * 0.3;
                    r *= streak; g *= streak; b *= streak * 1.02;
                }
                2 => { // diamond plate: stud pattern from height peaks
                    let stud = ((x as f32 * 0.55).sin() * (y as f32 * 0.55).sin()).abs();
                    let v = 0.8 + stud * 0.45 + f2 * 0.1;
                    r *= v; g *= v; b *= v;
                    ao *= 0.75 + stud * 0.3;
                }
                3 => { // rust blotches mask metal, roughen
                    let blotch = if f1 > 0.62 { 1.0f32 } else { 0.35f32 };
                    r = r * (1.0 - blotch) + 0.62 * blotch;
                    g = g * (1.0 - blotch) + 0.30 * blotch;
                    b = b * (1.0 - blotch) + 0.12 * blotch;
                    if blotch > 0.5 { rough = (rough + 0.2).min(1.0); metal = (metal - 0.3).max(0.0); }
                }
                4 => { // hazard: diagonal worn bands
                    let d = ((x as i32 + y as i32) / 16).rem_euclid(2) == 0;
                    if d {
                        let wear = f3 > 0.7;
                        if wear { r = 0.25; g = 0.25; b = 0.24; ao *= 0.85; }
                    } else { r = 0.08; g = 0.08; b = 0.08; }
                }
                5 => { // riveted panel: seams + rivet grid darken AO
                    let seam = x % 64 < 3 || y % 64 < 3;
                    let rivet = x % 16 < 2 && y % 16 < 2;
                    if seam { ao *= 0.55; }
                    if rivet { ao *= 0.7; r *= 1.15; g *= 1.15; b *= 1.15; }
                }
                6 => { // glass: smudge roughness variation via ORM G below
                    rough = 0.06 + f2 * 0.10;
                }
                _ => {}
            }
            // Sobel gradient on heightfield (toroidal wrap).
            let xl = x as i32 - 1; let xr = x as i32 + 1;
            let yu2 = y as i32 - 1; let yd = y as i32 + 1;
            let gx = (h_at(xr, yu2, &hmap) + 2.0 * h_at(xr, y as i32, &hmap) + h_at(xr, yd, &hmap))
                - (h_at(xl, yu2, &hmap) + 2.0 * h_at(xl, y as i32, &hmap) + h_at(xl, yd, &hmap));
            let gy = (h_at(xl, yd, &hmap) + 2.0 * h_at(x as i32, yd, &hmap) + h_at(xr, yd, &hmap))
                - (h_at(xl, yu2, &hmap) + 2.0 * h_at(x as i32, yu2, &hmap) + h_at(xr, yu2, &hmap));
            let strength = 1.6;
            let (nx, ny) = (-gx * strength, gy * strength);
            let inv = 1.0 / (nx * nx + ny * ny + 1.0f32).sqrt();
            let idx = (y * n + x) * 4;
            albedo[idx] = (r.clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 1] = (g.clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 2] = (b.clamp(0.0, 1.0) * 255.0) as u8;
            albedo[idx + 3] = 255;
            normal[idx] = (nx * inv * 0.5 + 0.5).clamp(0.0, 1.0).mul_add(255.0, 0.0) as u8;
            normal[idx + 1] = (ny * inv * 0.5 + 0.5).clamp(0.0, 1.0).mul_add(255.0, 0.0) as u8;
            normal[idx + 2] = (inv * 0.5 + 0.5).clamp(0.0, 1.0).mul_add(255.0, 0.0) as u8;
            normal[idx + 3] = 255;
            orm[idx] = (ao.clamp(0.0, 1.0) * 255.0) as u8;
            orm[idx + 1] = (rough.clamp(0.0, 1.0) * 255.0) as u8;
            orm[idx + 2] = (metal.clamp(0.0, 1.0) * 255.0) as u8;
            orm[idx + 3] = 255;
        }
    }
    SurfaceMaps { albedo_rgba: albedo, normal_rgba: normal, orm_rgba: orm }
}

// ============================================================
// DynamicLight scene-script structs for ANIMATION
// ============================================================

/// Light kind for the cinematic lighting script.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightKind {
    Point,
    Spot,
    Dir,
}

/// A per-light timeline evaluated per frame (step-interpolated piecewise linear).
#[derive(Clone, Debug)]
pub struct LightScript {
    pub kind: LightKind,
    pub pos: Vec3,
    pub dir: Vec3, // directional/spot direction
    pub color: Vec3, // linear RGB
    pub base_intensity: f32,
    pub timeline: Vec<(u32, f32)>, // (frame, intensity) sorted by frame
}

impl LightScript {
    /// Evaluate intensity at the given frame. Step-interpolated piecewise linear,
    /// clamped to [0, ∞). Returns base_intensity * evaluated factor.
    pub fn eval_intensity(&self, frame: u32) -> f32 {
        if self.timeline.is_empty() {
            return self.base_intensity;
        }

        // Find the segment containing this frame
        let mut prev_frame = self.timeline[0].0;
        let mut prev_intensity = self.timeline[0].1;
        let mut next_frame: Option<(u32, f32)> = None;

        for i in 1..self.timeline.len() {
            if self.timeline[i].0 <= frame {
                // advance past entries <= frame
                prev_frame = self.timeline[i].0;
                prev_intensity = self.timeline[i].1;
            } else {
                next_frame = Some(self.timeline[i]);
                break;
            }
        }

        // If frame >= last timeline entry, use last intensity (step hold)
        let (step_frame, step_int) = if next_frame.is_some() {
            // interpolate between prev and next
            let (nf, ni) = next_frame.unwrap();
            let t = frame as f32 / ((nf as f32) - (prev_frame as f32));
            // linear interpolation (step-interpolated means we use prev for the whole interval,
            // but "piecewise linear" means we lerp at the boundary — here we lerp)
            let interped = prev_intensity + t * (ni - prev_intensity);
            (prev_frame, interped)
        } else {
            // frame >= all timeline frames, use last
            (prev_frame, prev_intensity)
        };

        // Clamp intensity to non-negative; apply base_intensity scaling
        step_int.max(0.0) * self.base_intensity
    }
}

/// Pose keyframe for door/machine cinematic animation.
#[derive(Clone, Debug)]
pub struct PoseKey {
    pub frame: u32,
    pub pos: Vec3,
    pub rot_y_deg: f32,
    pub scale: f32,
}

/// Smoothstep-interpolated pose evaluation between keyframes.
/// Returns (pos, rot_y_deg, scale) at the given frame.
pub fn eval_pose(keys: &[PoseKey], frame: u32) -> (Vec3, f32, f32) {
    if keys.is_empty() {
        return (Vec3::ZERO, 0.0, 1.0);
    }
    if keys.len() == 1 {
        return (keys[0].pos, keys[0].rot_y_deg, keys[0].scale);
    }

    // Find the interval containing frame
    let mut prev = 0usize;
    let mut next = 1usize;
    while next < keys.len() && keys[next].frame <= frame {
        prev = next;
        next = next.saturating_add(1);
    }

    if next >= keys.len() {
        // past the last key — hold final
        let k = &keys[keys.len() - 1];
        return (k.pos, k.rot_y_deg, k.scale);
    }

    if keys[next].frame == keys[prev].frame {
        // same frame, no interpolation
        let k = &keys[next];
        return (k.pos, k.rot_y_deg, k.scale);
    }

    // Smoothstep interpolation between prev and next
    let k_prev = &keys[prev];
    let k_next = &keys[next];
    let t = (frame as f32 - k_prev.frame as f32) / (k_next.frame as f32 - k_prev.frame as f32);
    let t = t * t * (3.0 - 2.0 * t); // smoothstep

    let lerp = |a: f32, b: f32| a + t * (b - a);

    let pos = Vec3::new(
        lerp(k_prev.pos.x, k_next.pos.x),
        lerp(k_prev.pos.y, k_next.pos.y),
        lerp(k_prev.pos.z, k_next.pos.z),
    );
    let rot_y = lerp(k_prev.rot_y_deg, k_next.rot_y_deg);
    let scale = lerp(k_prev.scale, k_next.scale);

    (pos, rot_y, scale)
}

/// Deterministic emissive flicker for emergency lights.
/// Returns a factor in [0.7, 1.0] that oscillates based on frame and seed.
/// Burst-like: fast rises, slower decays pseudo-random pattern.
pub fn flicker(frame: u32, seed: u32) -> f32 {
    // SplitMix64-like deterministic chaos
    let mut s = seed.wrapping_add(frame);
    s = s.wrapping_mul(0x9E3779B1);
    s ^= s >> 13;
    s = s.wrapping_mul(0x85EBCA6B);

    // Produce a pseudo-random value in [0,1] then remap to [0.7, 1.0]
    let r = (s % 10000) as f32 / 10000.0;
    // Burst pattern: sin-based oscillation with seed-dependent offset
    let burst = (s as f32 * 0.01).sin() * 0.5 + 0.5; // rough burst pattern in [0,1]
    let factor = 0.7 + burst * 0.3; // remap to [0.7, 1.0]
    factor.clamp(0.7, 1.0)
}

// ============================================================
// Material atlas: fixed-order presets
// ============================================================

/// Indices into the material atlas vector.
pub const MAT_FORGE_CONCRETE: usize = 0;
pub const MAT_FORGE_STEEL_DARK: usize = 1;
pub const MAT_FORGE_STEEL_BRUSHED: usize = 2;
pub const MAT_FORGE_GLASS_TINT: usize = 3;
pub const MAT_FORGE_SAFETY_YELLOW: usize = 4;
pub const MAT_FORGE_EMERGENCY_RED: usize = 5;
pub const MAT_FORGE_FLOOR_PLATE: usize = 6;
pub const MAT_FORGE_RUST_PANEL: usize = 7;
pub const MAT_FORGE_COPER_PIPING: usize = 8;
pub const MAT_FORGE_CERAMIC_WHITE: usize = 9;
pub const MAT_FORGE_RUBBER: usize = 10;
pub const MAT_FORGE_LAMP_HEAD: usize = 11;
pub const MAT_FORGE_STRIP_LIGHT: usize = 12;
pub const MAT_FORGE_DAWN_SKY: usize = 13;

/// Default named presets — each returns a ForgeMaterial with physically grounded values.
/// Order must match MAT_* constants above.

pub fn forge_concrete() -> ForgeMaterial {
    ForgeMaterial {
        base_color: Vec3::new(0.55, 0.53, 0.48),           // linear-ish gray
        roughness: 0.85,                                     // fairly rough
        metalness: 0.0,                                      // dielectric
        emissive: Vec3::ZERO,
        emissive_intensity: 0.0,
        ao_strength: 1.0,
        normal_strength: 1.0,
        flags: MaterialFlags::default(),
    }
}

pub fn forge_steel_dark() -> ForgeMaterial {
    ForgeMaterial {
        base_color: Vec3::new(0.18, 0.17, 0.20),            // dark steel blue-gray
        roughness: 0.65,
        metalness: 0.95,
        emissive: Vec3::ZERO,
        emissive_intensity: 0.0,
        ao_strength: 1.0,
        normal_strength: 1.0,
        flags: MaterialFlags::default(),
    }
}

pub fn forge_steel_brushed() -> ForgeMaterial {
    ForgeMaterial {
        base_color: Vec3::new(0.25, 0.25, 0.28), // muted cool-gray
        roughness: 0.45,
        metalness: 0.85,
        emissive: Vec3::ZERO,
        emissive_intensity: 0.0,
        ao_strength: 1.0,
        normal_strength: 1.0,
        flags: MaterialFlags::default(),
    }
}

pub fn forge_glass_tint() -> ForgeMaterial {
    ForgeMaterial {
        base_color: Vec3::new(0.38, 0.48, 0.58), // tinted glass
        roughness: 0.06,
        metalness: 0.90, // slightly "metallic" tint
        emissive: Vec3::ZERO,
        emissive_intensity: 0.0,
        ao_strength: 1.0,
        normal_strength: 1.0,
        flags: MaterialFlags::default(),
    }
}

pub fn forge_safety_yellow() -> ForgeMaterial {
    ForgeMaterial {
        base_color: Vec3::new(0.95, 0.85, 0.15), // safety yellow
        roughness: 0.55,
        metalness: 0.10,
        emissive: Vec3::ZERO,
        emissive_intensity: 0.0,
        ao_strength: 1.0,
        normal_strength: 1.0,
        flags: MaterialFlags::default(),
    }
}

pub fn forge_emergency_red() -> ForgeMaterial {
    ForgeMaterial {
        base_color: Vec3::new(0.85, 0.15, 0.15), // emergency red
        roughness: 0.50,
        metalness: 0.40,
        emissive: Vec3::new(0.5, 0.05, 0.05), // subtle glow hint
        emissive_intensity: 1.0,
        ao_strength: 1.0,
        normal_strength: 1.0,
        flags: MaterialFlags::default(),
    }
}

pub fn forge_floor_plate() -> ForgeMaterial {
    ForgeMaterial {
        base_color: Vec3::new(0.30, 0.30, 0.32), // dark plate gray
        roughness: 0.50,
        metalness: 0.90,
        emissive: Vec3::ZERO,
        emissive_intensity: 0.0,
        ao_strength: 1.0,
        normal_strength: 1.0,
        flags: MaterialFlags::default(),
    }
}

pub fn forge_rust_panel() -> ForgeMaterial {
    ForgeMaterial {
        base_color: Vec3::new(0.45, 0.30, 0.18), // rust orange-brown
        roughness: 0.75,
        metalness: 0.60,
        emissive: Vec3::ZERO,
        emissive_intensity: 0.0,
        ao_strength: 1.0,
        normal_strength: 1.0,
        flags: MaterialFlags::default(),
    }
}

pub fn forge_copper_piping() -> ForgeMaterial {
    ForgeMaterial {
        base_color: Vec3::new(0.78, 0.52, 0.22), // oxidized copper
        roughness: 0.55,
        metalness: 0.80,
        emissive: Vec3::ZERO,
        emissive_intensity: 0.0,
        ao_strength: 1.0,
        normal_strength: 1.0,
        flags: MaterialFlags::default(),
    }
}

pub fn forge_ceramic_white() -> ForgeMaterial {
    ForgeMaterial {
        base_color: Vec3::new(0.94, 0.95, 0.98), // cool white ceramic
        roughness: 0.60,
        metalness: 0.05,
        emissive: Vec3::ZERO,
        emissive_intensity: 0.0,
        ao_strength: 1.0,
        normal_strength: 1.0,
        flags: MaterialFlags::default(),
    }
}

pub fn forge_rubber() -> ForgeMaterial {
    ForgeMaterial {
        base_color: Vec3::new(0.15, 0.15, 0.18), // matte black rubber
        roughness: 0.85,
        metalness: 0.0,
        emissive: Vec3::ZERO,
        emissive_intensity: 0.0,
        ao_strength: 1.0,
        normal_strength: 1.0,
        flags: MaterialFlags::default(),
    }
}

pub fn forge_lamp_head() -> ForgeMaterial {
    ForgeMaterial {
        base_color: Vec3::new(0.25, 0.25, 0.30), // muted metal
        roughness: 0.40,
        metalness: 0.95,
        emissive: Vec3::new(1.0, 0.9, 0.6), // warm glow base
        emissive_intensity: 1.1, // Art Director: lamps support, never star
        ao_strength: 1.0,
        normal_strength: 1.0,
        flags: MaterialFlags::default(),
    }
}

pub fn forge_strip_light() -> ForgeMaterial {
    ForgeMaterial {
        base_color: Vec3::new(0.15, 0.15, 0.20), // cool anode base
        roughness: 0.30,
        metalness: 0.85,
        emissive: Vec3::new(0.2, 0.5, 1.0), // cool blue-white emissive
        emissive_intensity: 5.0,
        ao_strength: 1.0,
        normal_strength: 1.0,
        flags: MaterialFlags::default(),
    }
}

pub fn forge_dawn_sky() -> ForgeMaterial {
    // Emissive gradient material for backdrop panels — sky gradient baked into base_color
    // with very low roughness so it acts as a large-area light diffuser.
    ForgeMaterial {
        base_color: Vec3::new(0.45, 0.65, 0.95), // dawn blue gradient base (linear)
        roughness: 0.08,
        metalness: 0.0,
        emissive: Vec3::new(0.15, 0.35, 0.80), // faint sky glow
        emissive_intensity: 2.0,
        ao_strength: 1.0,
        normal_strength: 0.5, // slight bump for "fabric panel" texture
        flags: MaterialFlags::default(),
    }
}

/// Return the fixed-order atlas of all ForgeMaterial presets.
/// Order MUST match MAT_* constant indices.
pub fn material_atlas() -> Vec<ForgeMaterial> {
    vec![
        forge_concrete(),
        forge_steel_dark(),
        forge_steel_brushed(),
        forge_glass_tint(),
        forge_safety_yellow(),
        forge_emergency_red(),
        forge_floor_plate(),
        forge_rust_panel(),
        forge_copper_piping(),
        forge_ceramic_white(),
        forge_rubber(),
        forge_lamp_head(),
        forge_strip_light(),
        forge_dawn_sky(),
        forge_reactor_core(), // index 14 = REACTOR_CORE
    ]
}

// ============================================================
// End of materials_forge.rs
// ============================================================


/// THE HEART material (Art Director): shaped cyan emissive for the reactor
/// core/cells. LIGHT_PANEL white clipped at 1.0 — this owns the hue.
pub fn forge_reactor_core() -> ForgeMaterial {
    ForgeMaterial {
        base_color: Vec3::new(0.05, 0.10, 0.12),
        roughness: 0.35,
        metalness: 0.2,
        emissive: Vec3::new(0.30, 0.90, 1.10),
        emissive_intensity: 1.7, // shaped cyan, below clip
        ao_strength: 0.6,
        normal_strength: 0.8,
        flags: MaterialFlags::default(),
    }
}
