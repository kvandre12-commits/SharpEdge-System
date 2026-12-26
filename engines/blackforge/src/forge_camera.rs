//! BLACK FORGE 45 s camera + animation director (Operation BLACK FORGE v0.4).
//!
//! Deterministic pure function of frame index: 60 FPS, 2700 frames,
//! dt = 1/60. Same frame -> same shot, always. frame >= 2700 holds the last
//! shot (clamped). No RNG anywhere: flicker/dust use integer hashes only.
//!
//! Coordinate contract (matches forge_world.rs): hall x -60..60, z -18..18,
//! y 0..12; main doors on the EAST wall x=+60; exterior apron beyond.
//! Camera starts deep-west by the furnace, travels the central aisle east,
//! and exits through the opening doors for the dawn facade reveal.
//!
//! Beat structure: 0-3 s near-black interior · 3-8 s emergency red flicker
//! ramp · 8-15 s work lights + machines spin up, dust fades in · 15-25 s
//! doors open (door01), dawn shafts strengthen (dawn01) · 25-35 s past
//! mill/crane/catwalk zone, interior daylight mix · 35-45 s push through
//! the doorway, rise and pull back to the facade at dawn.

use glam::Vec3;

use crate::forge_world::{RAM_BOTTOM_Y, RAM_REST_Y};
use crate::materials_forge::flicker;

pub const FPS: usize = 60;
pub const FRAMES: usize = 2700; // 45 s * 60
pub const DT: f32 = 1.0 / 60.0;

/// One evaluated shot: camera + renderer lighting/animation scalars.
#[derive(Clone, Copy, Debug)]
pub struct ForgeShot {
    pub eye: Vec3,
    pub look: Vec3,
    /// Exposure multiplier keyframed ~0.25 (dark) -> ~1.15 (dawn facade).
    pub exposure: f32,
    /// Exponential fog density (thick murk/dust early -> clear at dawn).
    pub fog_density: f32,
    /// Dawn strength 0..1 (sky glow, shaft intensity) — ramps with doors.
    pub dawn01: f32,
    /// Door opening 0..1 (smoothstep 15-25 s) — feed to forge door_meshes.
    pub door01: f32,
    /// Emergency light level 0..1, flicker-modulated (materials_forge::flicker)
    /// so the renderer can drive red beacons/strips directly from it.
    pub emergency_on: f32,
    /// Machine spin-up 0..1 (smoothstep 8-15 s); gates pose cycles below.
    pub machine01: f32,
    /// Dust billboard opacity scale 0..1 (fades in with machines).
    pub dust_density: f32,
}

/// Dynamic machinery pose for the renderer (forge_world dynamic helpers).
///
/// NOTE on field names (kept from the brief): `crane_bridge_z` is the bridge
/// position along the hall's LONG axis = world X (-50..50), and `trolley_x`
/// is the trolley offset across the hall = world Z (-12..12). The brief's
/// axis labels predate the final hall orientation (doors east, camera flies
/// the long axis). Feed: forge_crane_meshes(bridge_x=crane_bridge_z,
/// trolley_z=trolley_x, hook_y=HOOK_Y or own slow cycle).
#[derive(Clone, Copy, Debug)]
pub struct MachinePose {
    /// Press ram block-centre world Y (RAM_REST_Y .. RAM_BOTTOM_Y).
    pub ram_y: f32,
    /// Trolley offset across hall, world Z (period 900f).
    pub trolley_x: f32,
    /// Mill roller spin phase, radians (360f per revolution).
    pub roller_phase: f32,
    /// Crane bridge position along hall, world X (period 1200f).
    pub crane_bridge_z: f32,
}

// ---- Camera spline keys (every 75 frames = 1.25 s, 37 keys) ----------------
// eye travels: furnace corner -> press glance -> central aisle east ->
// mill/catwalk glance-back -> doorway -> apron rise -> facade pullback.
// Positions are hand-checked against forge_world geometry (aisle z -5..5 is
// kept clear of machinery; the mill sits at z 10..16, press north-west).
const EYE_KEYS: [(f32, f32, f32); 37] = [
    (-52.0, 1.6, 1.5), (-50.0, 1.8, 3.0), (-48.0, 2.0, 4.5), (-45.0, 2.2, 6.0),
    (-42.0, 2.6, 5.0), (-40.0, 3.0, 2.0), (-38.0, 3.4, -1.0), (-34.0, 3.6, -3.0),
    (-29.0, 3.8, -4.0), (-23.0, 4.0, -3.0), (-17.0, 4.2, -2.0), (-11.0, 4.4, -1.0),
    (-5.0, 4.6, 0.0), (1.0, 4.8, 0.5), (7.0, 5.0, 1.0), (13.0, 5.2, 1.5),
    (19.0, 5.4, 2.0), (25.0, 5.4, 2.5), (31.0, 5.2, 3.0), (37.0, 5.0, 3.5),
    (42.0, 4.9, 4.0), (46.0, 5.0, 4.5), (49.0, 5.2, 5.0), (52.0, 5.4, 5.5),
    (54.0, 5.6, 6.0), (56.0, 5.8, 5.0), (58.0, 6.0, 4.0), (60.5, 6.2, 3.0),
    (64.0, 6.4, 2.0), (68.0, 6.8, 1.0), (72.0, 7.4, 0.0), (76.0, 8.2, -1.0),
    (80.0, 9.2, -2.0), (84.0, 10.4, -3.0), (88.0, 12.0, -4.0), (92.0, 13.6, -5.0),
    (96.0, 15.0, -6.0),
];
const LOOK_KEYS: [(f32, f32, f32); 37] = [
    (-48.0, 2.2, 8.5), (-48.0, 2.2, 8.5), (-42.0, 2.2, 9.5), (-38.0, 3.0, 2.0),
    (-36.0, 3.5, -6.0), (-36.0, 3.2, -11.0), (-36.0, 3.0, -11.0), (-30.0, 2.8, -11.0),
    (-20.0, 2.5, -8.0), (-10.0, 2.6, -4.0), (0.0, 2.8, -2.0), (10.0, 3.0, -2.0),
    (20.0, 3.2, 0.0), (30.0, 3.4, 0.0), (40.0, 3.6, 1.0), (48.0, 3.8, 2.0),
    (55.0, 4.0, 2.0), (60.0, 4.2, 2.0), (62.0, 4.2, 2.0), (64.0, 4.2, 2.0),
    (20.0, 3.5, 10.0), (34.0, 3.2, 10.0), (44.0, 3.6, 8.0), (52.0, 4.0, 12.0),
    (60.0, 4.4, 6.0), (66.0, 4.6, 3.0), (74.0, 4.8, 1.0), (80.0, 5.2, 0.0),
    (84.0, 5.6, -1.0), (86.0, 6.0, -2.0), (88.0, 6.5, -3.0), (90.0, 7.0, -4.0),
    (92.0, 7.5, -4.0), (70.0, 7.0, -2.0), (62.0, 7.5, -1.0), (60.0, 8.0, 0.0),
    (60.0, 8.5, 0.0),
];

fn catmull_rom(keys: &[(f32, f32, f32)], frame: usize) -> Vec3 {
    let seg = (frame / 75).min(keys.len() - 2);
    let t = ((frame - seg * 75) as f32 / 75.0).clamp(0.0, 1.0);
    let get = |i: i32| -> Vec3 {
        let k = keys[i.clamp(0, keys.len() as i32 - 1) as usize];
        Vec3::new(k.0, k.1, k.2)
    };
    let (p0, p1, p2, p3) = (get(seg as i32 - 1), get(seg as i32), get(seg as i32 + 1), get(seg as i32 + 2));
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1) + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smoothstep ramp between frames a..b (0 before a, 1 after b).
fn ramp(frame: usize, a: usize, b: usize) -> f32 {
    if frame <= a {
        0.0
    } else if frame >= b {
        1.0
    } else {
        smooth01((frame - a) as f32 / (b - a) as f32)
    }
}

/// Piecewise smoothstep-interpolated scalar keyframes (clamped at both ends).
fn eval_keys(keys: &[(u32, f32)], frame: usize) -> f32 {
    let f = frame as u32;
    if f <= keys[0].0 {
        return keys[0].1;
    }
    for w in keys.windows(2) {
        if f <= w[1].0 {
            let t = smooth01((f - w[0].0) as f32 / (w[1].0 - w[0].0).max(1) as f32);
            return w[0].1 + t * (w[1].1 - w[0].1);
        }
    }
    keys[keys.len() - 1].1
}

/// The shot at `frame` (0-based). frame >= 2700 returns the final shot.
pub fn forge_shot_at(frame: usize) -> ForgeShot {
    let f = frame.min(FRAMES - 1);
    // Emergency: ramps on 3-5 s, then flickers via materials_forge::flicker
    // (burst pattern ~0.7..1.0) — strobe-ish but never fully black.
    let emergency_on = ramp(f, 180, 300) * flicker(f as u32, 0xE22E11);
    ForgeShot {
        eye: catmull_rom(&EYE_KEYS, f),
        look: catmull_rom(&LOOK_KEYS, f),
        exposure: eval_keys(
            &[(0, 0.25), (180, 0.30), (300, 0.55), (480, 0.70), (900, 0.85),
              (1500, 0.95), (2100, 1.05), (2699, 1.15)], f),
        fog_density: eval_keys(
            &[(0, 0.045), (480, 0.030), (900, 0.028), (1500, 0.016),
              (2100, 0.010), (2699, 0.006)], f),
        dawn01: ramp(f, 900, 2100),
        door01: ramp(f, 900, 1500),
        emergency_on,
        machine01: ramp(f, 480, 900),
        dust_density: eval_keys(
            &[(0, 0.10), (480, 0.15), (900, 0.90), (1500, 1.0),
              (2100, 0.50), (2699, 0.25)], f),
    }
}

/// Machinery pose at `frame`. Pure and periodic after spin-up (f >= 480):
/// press ram period 240f (dwell/stroke/strike/rise), crane bridge period
/// 1200f (cosine traverse with end dwell), trolley period 900f, rollers
/// 360f/rev. Before 480 (machine01 = 0) everything rests: ram up on a
/// stamped billet, bridge parked west, trolley south, rollers at phase 0.
pub fn forge_machine_pose(frame: usize) -> MachinePose {
    let eff = frame.saturating_sub(480);
    // Ram stroke fraction s: dwell -> smoothstep down -> strike dwell -> rise.
    let ram_y = if eff == 0 {
        RAM_REST_Y
    } else {
        let ph = (eff % 240) as f32 / 240.0;
        let s = if ph < 0.35 {
            0.0
        } else if ph < 0.50 {
            smooth01((ph - 0.35) / 0.15)
        } else if ph < 0.62 {
            1.0
        } else if ph < 0.80 {
            1.0 - smooth01((ph - 0.62) / 0.18)
        } else {
            0.0
        };
        RAM_REST_Y + (RAM_BOTTOM_Y - RAM_REST_Y) * s
    };
    let cyc = |period: f32| -> f32 {
        (eff as f32 % period) / period * std::f32::consts::TAU
    };
    MachinePose {
        ram_y,
        trolley_x: 12.0 * cyc(900.0).cos(),
        roller_phase: cyc(360.0),
        crane_bridge_z: -50.0 + 50.0 * (1.0 - cyc(1200.0).cos()),
    }
}

// ---- Dust particle field (instanced billboards, renderer-side) -------------

pub const DUST_COUNT: usize = 4000;

/// SplitMix32-style hash, deterministic per index (no RNG state).
fn hash01(n: u32) -> f32 {
    let mut h = n.wrapping_mul(0x9E3779B1).wrapping_add(0x85EBCA6B);
    h ^= h >> 16;
    h = h.wrapping_mul(0xC2B2AE35);
    h ^= h >> 13;
    (h as f32) / 4294967296.0
}

/// Deterministic dust seed for particle `i` -> [x, y, z, seed] with x in
/// -58..58, y in 0.3..11.0, z in -17..17 (hall volume, inside the walls).
/// Derive per-particle size/alpha from `seed` via `dust_size_alpha` (or
/// re-hash it in the shader); alpha is additionally scaled per-frame by
/// ForgeShot.dust_density. Slow drift is a shader-side function of
/// (seed, frame) — this lane only supplies the static field.
pub fn dust_seed(i: usize) -> [f32; 4] {
    let b = (i as u32).wrapping_mul(4).wrapping_add(0xD057);
    [
        -58.0 + 116.0 * hash01(b),
        0.3 + 10.7 * hash01(b + 1),
        -17.0 + 34.0 * hash01(b + 2),
        hash01(b + 3),
    ]
}

pub fn dust_size_alpha(seed: f32) -> (f32, f32) {
    let bits = (seed.clamp(0.0, 1.0) * 4294967295.0) as u32;
    let size = 0.012 + 0.028 * hash01(bits); // metres, billboard quad (small motes, not snow)
    let alpha = 0.10 + 0.38 * hash01(bits.wrapping_add(0xA17F));
    (size, alpha)
}
