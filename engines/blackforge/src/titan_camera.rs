//! THE TITAN PROTOCOL director: 75 s, 30 FPS, 2250 frames at capture dt.
//!
//! Native engine timing is 60 FPS; this director evaluates poses in
//! SECONDS so the same code conforms cleanly at any capture rate.
//! titan_shot_at(t) / titan_pose_at(t) are pure functions of t — the
//! renderer samples them at its own dt (frame i -> t = i/30). Frame
//! indices in output files remain global [0,2250).
//!
//! Acts (seconds):
//!   0-15   HEARTBEAT  dormant dark -> crimson emergency -> first reactor pulse
//!   15-35  ASSEMBLY   machinery energizes, Titan straightens, umbilicals shed
//!   35-55  REVEAL     full silhouette, reactor ignition, camera cranes up
//!   55-75  RELEASE    clamps disengage, doors open, first monumental step
//!   75     black (final frame rendered black by the exposure ramp tail)

use glam::Vec3;

use crate::materials_forge::flicker;
use crate::titan::TitanPose;

pub const TITAN_FPS: usize = 30;
pub const TITAN_FRAMES: usize = 2250; // 75 s * 30
pub const TITAN_DT: f32 = 1.0 / 30.0;

#[derive(Clone, Copy, Debug)]
pub struct TitanShot {
    pub eye: Vec3,
    pub look: Vec3,
    pub exposure: f32,
    pub fog_density: f32,
    /// Reactor output 0..1 (also in pose; duplicated for lighting lane).
    pub reactor01: f32,
    /// Emergency crimson level (flicker-modulated).
    pub emergency_on: f32,
    /// Amber manufacturing light level (assembly welding glow lanes).
    pub amber01: f32,
    /// Dawn/door exterior light (Release).
    pub dawn01: f32,
    /// Main doors 0..1 (Release act).
    pub door01: f32,
    /// Dust/steam particle density.
    pub dust_density: f32,
    /// Welding spark intensity (assembly act pulses).
    pub spark01: f32,
}

fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn ramp_t(t: f32, a: f32, b: f32) -> f32 {
    smooth01((t - a) / (b - a).max(0.001))
}

fn eval_keys(keys: &[(f32, f32)], t: f32) -> f32 {
    if t <= keys[0].0 {
        return keys[0].1;
    }
    for w in keys.windows(2) {
        if t <= w[1].0 {
            let u = smooth01((t - w[0].0) / (w[1].0 - w[0].0).max(0.001));
            return w[0].1 + u * (w[1].1 - w[0].1);
        }
    }
    keys[keys.len() - 1].1
}

fn catmull(keys: &[(f32, f32, f32)], t: f32, span: f32) -> Vec3 {
    let seg = ((t / span) as i32).clamp(0, keys.len() as i32 - 2);
    let t0 = seg as f32 * span;
    let u = ((t - t0) / span).clamp(0.0, 1.0);
    let get = |i: i32| -> Vec3 {
        let k = keys[i.clamp(0, keys.len() as i32 - 1) as usize];
        Vec3::new(k.0, k.1, k.2)
    };
    let (p0, p1, p2, p3) = (get(seg - 1), get(seg), get(seg + 1), get(seg + 2));
    let u2 = u * u;
    let u3 = u2 * u;
    0.5 * ((2.0 * p1) + (-p0 + p2) * u + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3)
}

/// Camera (ART DIRECTOR redesign 2026-12-26):
///   HEART (0-10s): macro east-face on the reactor, ignition close.
///   pull-back (10-20) -> low leg dolly (20-35) -> GOD crane (35-55):
///     low SW monumental full-body, hero >=50% frame height.
///   FIRST STEP (60-70): ground level at the stepping foot.
///   fade to black (74-75).
const EYE_KEYS: [(f32, f32, f32); 16] = [
    (12.6, 5.3, 1.6),   // 0s HEART macro wider: collar+core+spine
    (12.2, 5.25, 1.3),  // 5s ignition drift
    (11.6, 5.5, 2.4),   // 10s macro hold (ignition peak)
    (2.0, 4.6, 8.5),    // 15s pull-back west
    (11.0, 2.0, 7.5),   // 20s low SE leg dolly
    (9.5, 1.6, 6.2),    // 25s shin tracking
    (8.0, 2.2, 6.0),    // 30s knee pass
    (10.0, 3.2, 8.5),   // 35s rise
    (14.5, 2.6, -4.5),  // 40s crane arc east face
    (15.5, 1.4, -8.5),  // 45s GOD NE monumental: close+low
    (15.0, 1.8, -8.0),  // 50s GOD hold
    (14.5, 2.0, -7.5),  // 55s hold before release
    (12.8, 1.7, 5.2),   // 60s drop low for the step
    (12.2, 0.95, 4.0),  // 65s FIRST STEP: airborne foot centre
    (13.5, 1.3, 4.6),   // 70s plant moment
    (20.0, 3.2, 7.0),   // 75s final, fade to black
];
const LOOK_KEYS: [(f32, f32, f32); 16] = [
    (8.28, 5.35, 0.25), // reactor core dead centre (HEART)
    (8.28, 5.35, 0.25),
    (8.28, 5.4, 0.35),
    (6.5, 5.6, 0.0),
    (7.2, 2.8, 0.9),    // shin (SE leg)
    (7.4, 2.6, 0.95),
    (7.2, 3.6, 0.9),    // knee
    (6.2, 5.4, 0.3),
    (6.0, 5.6, 0.0),
    (6.0, 5.6, 0.0),    // GOD aim: centre mass
    (6.0, 5.6, 0.0),
    (6.0, 5.5, 0.0),
    (8.0, 3.2, 0.8),    // anticipation
    (7.4, 1.3, 0.95),   // airborne foot (65s)
    (9.4, 0.8, 0.95),   // plant point (70s)
    (9.0, 4.2, 0.3),
];

pub fn titan_shot_at(t: f32) -> TitanShot {
    let t = t.max(0.0);
    // Heartbeat pulse: twin thump rhythm (lub-dub) in act 1, steady later.
    let beat = if t < 15.0 {
        let ph = t % 1.6;
        let lub = (-((ph - 0.18) * 6.0).powi(2)).exp();
        let dub = 0.7 * (-((ph - 0.52) * 6.0).powi(2)).exp();
        (lub + dub).clamp(0.0, 1.0)
    } else {
        0.55 + 0.1 * (t * 0.9).sin()
    };
    let reactor = eval_keys(&[(0.0, 0.04), (8.0, 0.14), (12.0, 0.55), (15.0, 0.78),
                              (25.0, 0.7), (35.0, 0.9), (45.0, 1.0), (75.0, 1.0)], t)
        * (0.82 + 0.18 * beat);
    TitanShot {
        eye: catmull(&EYE_KEYS, t.min(75.0), 5.0),
        look: catmull(&LOOK_KEYS, t.min(75.0), 5.0),
        exposure: eval_keys(&[(0.0, 0.15), (5.0, 0.20), (15.0, 0.38), (25.0, 0.55),
                              (35.0, 0.58), (55.0, 0.68), (70.0, 0.85), (74.2, 0.4), (75.0, 0.02)], t),
        fog_density: eval_keys(&[(0.0, 0.05), (15.0, 0.04), (35.0, 0.026), (55.0, 0.016), (75.0, 0.01)], t),
        reactor01: reactor,
        emergency_on: ramp_t(t, 3.0, 7.0) * (1.0 - ramp_t(t, 14.0, 20.0)) * flicker((t * 30.0) as u32, 0xE22E11),
        amber01: ramp_t(t, 15.0, 22.0) * (1.0 - ramp_t(t, 38.0, 48.0)), // dies before REVEAL: silhouette, not warehouse
        dawn01: ramp_t(t, 55.0, 68.0),
        door01: ramp_t(t, 56.0, 66.0),
        dust_density: eval_keys(&[(0.0, 0.08), (15.0, 0.35), (35.0, 0.9), (55.0, 0.7), (75.0, 0.4)], t),
        spark01: welding_pulse(t),
    }
}

/// Welding bursts: deterministic irregular pulses across the Assembly act.
pub fn welding_pulse(t: f32) -> f32 {
    if !(15.0..48.0).contains(&t) {
        return 0.0;
    }
    let slot = (t * 2.0) as u32;
    let h = ((slot.wrapping_mul(2654435761)) >> 12) as f32 / 1048576.0;
    if h < 0.45 {
        0.0
    } else {
        let ph = (t * 2.0) % 1.0;
        (1.0 - ph) * (0.5 + h)
    }
}

pub fn titan_pose_at(t: f32) -> TitanPose {
    let t = t.max(0.0);
    let awaken = ramp_t(t, 18.0, 42.0);
    let reactor = titan_shot_at(t).reactor01;
    // Step: anticipation crouch (55-60), lift+plant (60-70), settle.
    let step01 = if t < 60.0 { 0.0 } else { smooth01((t - 60.0) / 10.0).clamp(0.0, 1.0) };
    let crouch01 = if t < 55.0 { 0.0 }
        else if t < 60.0 { smooth01((t - 55.0) / 5.0) }
        else if t < 70.0 { (1.0 - smooth01((t - 60.0) / 10.0)) * 0.7 }
        else { 0.0 };
    TitanPose {
        awaken01: awaken,
        reactor01: reactor,
        step01,
        crouch01,
        head_lift: ramp_t(t, 12.0, 30.0) * 0.85,
        arm_raise: ramp_t(t, 20.0, 45.0),
        umbilical01: ramp_t(t, 30.0, 44.0),
        clamp01: 1.0 - ramp_t(t, 55.0, 60.0),
    }
}
