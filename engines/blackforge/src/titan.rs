//! THE TITAN — colossal armored mech, hierarchical procedural geometry.
//!
//! All boxes are axis-aligned (engine contract: BoxMesh has NO rotation).
//! Articulation is faked the house way: stepped segments whose offsets are
//! pure functions of frame index, so the Titan reads as jointed machinery:
//!   - torso: layered armor slabs, waist ring, reactor housing + core glow
//!   - head: crown helmet, visor slit (emissive when awake), antennae
//!   - arms: shoulder pauldrons -> upper arm -> elbow piston -> forearm
//!     gauntlet -> fist block; hydraulic oct-columns at every joint
//!   - legs: hip actuators -> thigh armor -> knee disc -> shin guard ->
//!     foot slab with toe blocks (the monumental step lands here)
//!   - back: spinal cooling fins, shoulder exhaust stacks, umbilical
//!     cables down to the cradle (release = cables detach upward)
//! Pose is `TitanPose` from titan_camera::titan_pose_at(frame): every
//! joint offset is a smoothstepped function of the 75 s act structure.
//! Deterministic: same frame -> same boxes, always (range-safe).

use glam::Vec3;

use crate::atlas;
use crate::warehouse::BoxMesh;

/// Titan root placement: centre of the assembly bay, facing +X (east doors).
pub const TITAN_X: f32 = 6.0;
pub const TITAN_Z: f32 = 0.0;
pub const TITAN_FLOOR_Y: f32 = 0.0;

/// Pose scalars produced by the director (all pure functions of frame).
#[derive(Clone, Copy, Debug)]
pub struct TitanPose {
    /// 0 = dormant cradle pose, 1 = fully upright/awake.
    pub awaken01: f32,
    /// Reactor output 0..1 (drives emissive core intensity read by renderer
    /// via the dedicated reactor light; geometry carries the glow tiles).
    pub reactor01: f32,
    /// Left leg step cycle 0..1 over the Release act (0 = planted).
    pub step01: f32,
    /// Anticipation crouch 0..1 (pre-load dip before the step).
    pub crouch01: f32,
    /// Head pitch offset in metres of visor drop (dormant bow -> level).
    pub head_lift: f32,
    /// Arm hang -> ready offset (metres of shoulder drop recovered).
    pub arm_raise: f32,
    /// Umbilical detach 0..1 (cables peel away during Assembly end).
    pub umbilical01: f32,
    /// Containment clamps 0..1 (1 = locked, 0 = released in Release act).
    pub clamp01: f32,
}

fn p(v: &mut Vec<BoxMesh>, c: Vec3, h: Vec3, m: u32, uv: f32) {
    v.push(BoxMesh { center: c, half: h, material: m, uv_scale: uv });
}

/// Fake cylinder column (3 stacked boxes, octagonal read) — house style.
fn oct_col(v: &mut Vec<BoxMesh>, c: Vec3, r: f32, hh: f32, m: u32, uv: f32) {
    p(v, c, Vec3::new(r, hh, r * 0.62), m, uv);
    p(v, c, Vec3::new(r * 0.62, hh, r), m, uv);
    p(v, c, Vec3::new(r * 0.82, hh, r * 0.82), m, uv);
}

/// Vertical fake pipe along Y at (x,z) between y0..y1.
fn pipe_y(v: &mut Vec<BoxMesh>, x: f32, z: f32, y0: f32, y1: f32, r: f32, m: u32, uv: f32) {
    oct_col(v, Vec3::new(x, (y0 + y1) * 0.5, z), r, (y1 - y0) * 0.5, m, uv);
}

/// Armoured limb segment chain from shoulder (sx,sy,sz) hanging down.
/// Reach direction is -Y (dormant) rotating toward ready pose via arm_raise
/// (offset in +Y at the fist: segments stepped like a stair descending).
fn build_arm(v: &mut Vec<BoxMesh>, side: f32, sx: f32, sy: f32, sz: f32, pose: &TitanPose, mats: (u32, u32, u32, u32)) {
    let (ds, mt, sy_m, lp) = mats;
    let raise = pose.arm_raise;
    // Pauldron: layered slab stack (3 plates, stepped outward).
    p(v, Vec3::new(sx, sy + 0.35, sz), Vec3::new(1.35, 0.5, 1.5), ds, 0.45);
    p(v, Vec3::new(sx, sy + 0.85, sz), Vec3::new(1.15, 0.45, 1.3), mt, 0.45);
    p(v, Vec3::new(sx, sy + 1.3, sz), Vec3::new(0.9, 0.4, 1.05), ds, 0.45);
    p(v, Vec3::new(sx, sy + 1.62, sz + side * 0.35), Vec3::new(0.55, 0.28, 0.55), sy_m, 0.4);
    // Shoulder joint drum (oct column along Z faked by 3 boxes).
    for (ox, oz, hx, hz) in [(0.0, 0.0, 0.95, 0.62), (0.0, 0.0, 0.62, 0.95), (0.0, 0.0, 0.8, 0.8)] {
        p(v, Vec3::new(sx + ox, sy - 0.25, sz + oz), Vec3::new(hx, 0.75, hz), mt, 0.45);
    }
    // Upper arm: main beam + outer armor plate + inner piston pair.
    let ua_y = sy - 1.55 + raise * 0.3;
    p(v, Vec3::new(sx, ua_y, sz), Vec3::new(0.66, 1.2, 0.82), ds, 0.45);
    p(v, Vec3::new(sx, ua_y, sz + side * 0.88), Vec3::new(0.52, 1.05, 0.22), mt, 0.45);
    pipe_y(v, sx - 0.58, sz - side * 0.35, ua_y - 1.05, ua_y + 1.05, 0.17, mt, 0.45);
    pipe_y(v, sx + 0.58, sz - side * 0.35, ua_y - 1.05, ua_y + 1.05, 0.17, mt, 0.45);
    // Elbow disc + piston housing.
    let el_y = ua_y - 1.45 + raise * 0.25;
    oct_col(v, Vec3::new(sx, el_y, sz), 0.62, 0.5, mt, 0.45);
    p(v, Vec3::new(sx, el_y + 0.55, sz), Vec3::new(0.42, 0.55, 0.42), ds, 0.45);
    // Forearm gauntlet: tapered stepped stack (3 shrinking slabs).
    let fa_y = el_y - 1.25 + raise * 0.45;
    p(v, Vec3::new(sx, fa_y + 0.62, sz), Vec3::new(0.74, 0.68, 0.9), ds, 0.45);
    p(v, Vec3::new(sx, fa_y, sz), Vec3::new(0.64, 0.62, 0.8), mt, 0.45);
    p(v, Vec3::new(sx, fa_y - 0.58, sz), Vec3::new(0.56, 0.55, 0.7), ds, 0.45);
    // Wrist ring + status tile (emissive when awake).
    pipe_y(v, sx, sz, fa_y - 1.12, fa_y - 0.95, 0.5, mt, 0.45);
    p(v, Vec3::new(sx + side * 0.0, fa_y - 0.4, sz + side * 0.82), Vec3::new(0.3, 0.22, 0.06), lp, 0.3);
    // Fist: knuckle block + finger slabs (closed fist, monumentally heavy).
    let fi_y = fa_y - 1.62 + raise * 0.65;
    p(v, Vec3::new(sx, fi_y, sz), Vec3::new(0.68, 0.5, 0.72), ds, 0.45);
    for k in 0..4 {
        let kz = sz - 0.45 + 0.3 * k as f32;
        p(v, Vec3::new(sx + 0.1, fi_y - 0.62, kz), Vec3::new(0.28, 0.22, 0.2), mt, 0.45);
    }
    p(v, Vec3::new(sx, fi_y - 0.35, sz + side * 0.78), Vec3::new(0.3, 0.45, 0.28), mt, 0.45); // thumb
}

/// Leg chain from hip (hx,hy,hz) to foot. step01 lifts the stepping leg
/// (right, side=+1) through an arc faked by vertical offsets + knee bend
/// step (shin tucks back/up mid-step). Planted leg stays planted.
fn build_leg(v: &mut Vec<BoxMesh>, side: f32, hx: f32, hy: f32, hz: f32, pose: &TitanPose, mats: (u32, u32, u32, u32)) {
    let (ds, mt, sy_m, _lp) = mats;
    let stepping = side > 0.0;
    let s = if stepping { pose.step01 } else { 0.0 };
    let crouch = pose.crouch01;
    let lift = if stepping { (s * std::f32::consts::PI).sin() * 1.05 } else { 0.0 };
    let fwd = if stepping { s * 2.8 } else { 0.0 };
    // Joints: hip H (given), knee K (forward when crouched/dormant, rises
    // mid-step), ankle A (planted at floor height, lifts/tucks when stepping).
    let hpos = Vec3::new(hx, hy, hz);
    let knee = Vec3::new(
        hx + fwd * 0.45 + (1.0 - pose.awaken01) * 0.55 + crouch * 0.4,
        hy * 0.52 + lift * 0.55,
        hz,
    );
    let ankle = Vec3::new(
        hx + fwd - lift * 0.55,
        (0.5 + lift * 0.9).max(0.42),
        hz,
    );
    let seg = |a: Vec3, b: Vec3, hx_: f32, hz_: f32| -> (Vec3, Vec3) {
        let c = (a + b) * 0.5;
        (Vec3::new(c.x, c.y, c.z), Vec3::new(hx_, ((a.y - b.y) * 0.5).abs() + 0.28, hz_))
    };
    // Hip actuator drum + side pistons.
    oct_col(v, hpos, 0.82, 0.8, ds, 0.45);
    pipe_y(v, hx - 0.9, hz, ankle.y + 0.4, hy + 0.3, 0.2, mt, 0.45);
    pipe_y(v, hx + 0.9, hz, ankle.y + 0.4, hy + 0.3, 0.2, mt, 0.45);
    // Thigh H->K + front armor plate (east face) + hazard block.
    let (tc, th) = seg(hpos, knee, 0.8, 0.98);
    p(v, tc, th, ds, 0.45);
    p(v, Vec3::new(tc.x + 0.88, tc.y, hz), Vec3::new(0.24, th.y * 0.85, 0.82), mt, 0.45);
    p(v, Vec3::new(tc.x - 0.82, tc.y + th.y * 0.4, hz), Vec3::new(0.2, 0.55, 0.5), sy_m, 0.4);
    pipe_y(v, tc.x - 0.78, hz + side * 0.5, knee.y + 0.3, hy - 0.2, 0.18, mt, 0.45);
    // Knee disc + guard.
    oct_col(v, knee, 0.68, 0.5, mt, 0.45);
    p(v, Vec3::new(knee.x + 0.72, knee.y, hz), Vec3::new(0.22, 0.6, 0.72), ds, 0.45);
    // Shin K->A + front guard + piston.
    let (sc, sh) = seg(knee, ankle, 0.64, 0.82);
    p(v, sc, sh, ds, 0.45);
    p(v, Vec3::new(sc.x + 0.7, sc.y, hz), Vec3::new(0.2, sh.y * 0.85, 0.68), mt, 0.45);
    pipe_y(v, sc.x - 0.62, hz - side * 0.4, ankle.y + 0.3, knee.y - 0.2, 0.16, mt, 0.45);
    // Ankle drum, foot slab + toes + heel. Planted foot bottom ~= y0.
    oct_col(v, ankle, 0.52, 0.42, mt, 0.45);
    let fy = (ankle.y - 0.18).max(0.32);
    p(v, Vec3::new(ankle.x + 0.55, fy, hz), Vec3::new(1.3, 0.34, 0.88), ds, 0.45);
    for tz in [-0.55f32, 0.0, 0.55] {
        p(v, Vec3::new(ankle.x + 1.9, fy - 0.08, hz + tz), Vec3::new(0.34, 0.3, 0.44), mt, 0.45);
    }
    p(v, Vec3::new(ankle.x - 0.6, fy, hz), Vec3::new(0.5, 0.3, 0.7), ds, 0.45);
}

/// All Titan boxes for one pose. Dormant pose reads seated in the cradle;
/// awaken01 straightens the spine (torso rises/levels), head lifts,
/// arms recover from hang, reactor core scales with reactor01.
pub fn titan_meshes(pose: &TitanPose) -> Vec<BoxMesh> {
    let mut v: Vec<BoxMesh> = Vec::with_capacity(420);
    let ds = atlas::DARK_STEEL;
    let mt = atlas::METAL;
    let sy = atlas::SAFETY_YELLOW;
    let lp = atlas::LIGHT_PANEL;
    let mats = (ds, mt, sy, lp);
    let a = pose.awaken01;
    let x = TITAN_X;
    let z = TITAN_Z;

    // ---- Pelvis / waist ring (base of the sleeping giant) ------------------
    let pelvis_y = 3.55 + a * 0.75 - pose.crouch01 * 0.38;
    p(&mut v, Vec3::new(x, pelvis_y, z), Vec3::new(1.7, 0.65, 1.35), ds, 0.45);
    p(&mut v, Vec3::new(x, pelvis_y + 0.62, z), Vec3::new(1.5, 0.4, 1.2), mt, 0.45);
    for s in [-1.0f32, 1.0] {
        pipe_y(&mut v, x, z + s * 1.25, pelvis_y - 0.5, pelvis_y + 0.5, 0.28, mt, 0.45);
    }

    // ---- Torso: layered armor chest, angled breastplates (stepped) -------- 
    let torso_y = pelvis_y + 1.55;
    let lean = (1.0 - a) * 0.55; // dormant slouch: chest pitched fwd/down
    p(&mut v, Vec3::new(x, torso_y, z), Vec3::new(1.85, 1.55, 1.5), ds, 0.45); // core block
    // Breastplates: SPLIT PECs (Art Director v7) — center window stays
    // open so the reactor reads unobstructed from the front-east arc.
    for i in 0..3 {
        let ly = torso_y + 1.15 - 0.62 * i as f32;
        let lx = x + 1.45 + lean * (0.55 - 0.15 * i as f32);
        for s2 in [-1.0f32, 1.0] {
            p(&mut v, Vec3::new(lx, ly, z + s2 * 0.95), Vec3::new(0.3, 0.4, 0.52), mt, 0.45);
        }
    }
    // Abdomen baffle plates.
    for i in 0..3 {
        p(&mut v, Vec3::new(x + 1.5, torso_y - 1.05 - 0.42 * i as f32, z), Vec3::new(0.22, 0.2, 1.1), ds, 0.45);
    }
    // Collar ring + neck drum.
    p(&mut v, Vec3::new(x, torso_y + 1.62, z), Vec3::new(1.35, 0.36, 1.15), mt, 0.45);
    oct_col(&mut v, Vec3::new(x, torso_y + 2.02, z), 0.62, 0.45, ds, 0.45);

    // ---- Reactor housing (chest core) -------------------------------------
    // THE HEART (Art Director redesign): a reactor worth photographing.
    // Octagonal collar housing proud of the chest, stepped vent slits,
    // sternum spine of emissive cells core->visor, SE wrap glow.
    let ry = torso_y + 0.35;
    oct_col(&mut v, Vec3::new(x + 1.78, ry, z), 1.05, 1.0, ds, 0.45);
    for k in 0..8 {
        let ang = k as f32 * std::f32::consts::FRAC_PI_4;
        let (oy, oz) = (ang.sin() * 1.02, ang.cos() * 1.02);
        p(&mut v, Vec3::new(x + 1.95, ry + oy, z + oz), Vec3::new(0.34, 0.34, 0.34), mt, 0.45);
    }
    for s2 in [-1.0f32, 1.0] {
        for vi in 0..3 {
            p(&mut v, Vec3::new(x + 1.98, ry - 0.55 + 0.55 * vi as f32, z + s2 * 0.92),
              Vec3::new(0.1, 0.16, 0.5), ds, 0.45);
        }
    }
    let core = 0.3 + 0.6 * pose.reactor01;
    p(&mut v, Vec3::new(x + 2.24, ry, z), Vec3::new(0.18, core, core * 0.82), atlas::REACTOR_CORE, 0.3);
    p(&mut v, Vec3::new(x + 2.26, ry, z), Vec3::new(0.1, core * 0.58, core * 0.48), atlas::REACTOR_CORE, 0.3);
    p(&mut v, Vec3::new(x + 2.0, ry, z + 1.32), Vec3::new(0.36, core * 0.82, 0.16), atlas::REACTOR_CORE, 0.3);
    for i in 0..4 {
        let cy = ry + 0.85 + 0.62 * i as f32;
        let lit = (pose.reactor01 * 4.2) as i32 > i;
        p(&mut v, Vec3::new(x + 2.02, cy, z), Vec3::new(0.14, 0.2, 0.3), if lit { atlas::REACTOR_CORE } else { ds }, 0.3);
    }
    // Reactor conduit pipes running down the spine.
    pipe_y(&mut v, x - 1.55, z - 0.7, pelvis_y, ry + 0.4, 0.16, mt, 0.45);
    pipe_y(&mut v, x - 1.55, z + 0.7, pelvis_y, ry + 0.4, 0.16, mt, 0.45);

    // ---- Head: crown helmet, visor, antennae -------------------------------
    let hy = torso_y + 2.62 + pose.head_lift;
    p(&mut v, Vec3::new(x, hy, z), Vec3::new(0.98, 0.58, 0.88), ds, 0.45); // skull block
    p(&mut v, Vec3::new(x + 0.3, hy + 0.52, z), Vec3::new(0.85, 0.3, 1.0), mt, 0.45); // crown plate
    p(&mut v, Vec3::new(x - 0.1, hy + 0.82, z), Vec3::new(1.05, 0.22, 0.14), ds, 0.45); // crest fin
    p(&mut v, Vec3::new(x + 0.95, hy + 0.1, z), Vec3::new(0.2, 0.5, 0.95), mt, 0.45); // face plate
    // Visor slit telescopes with reactor (narrow dark -> lit band).
    let visor_h = 0.1 + 0.16 * pose.reactor01;
    p(&mut v, Vec3::new(x + 1.06, hy + 0.28, z), Vec3::new(0.06, visor_h, 0.66), lp, 0.3);
    p(&mut v, Vec3::new(x + 0.4, hy - 0.45, z), Vec3::new(0.6, 0.3, 0.6), ds, 0.45); // jaw
    for s in [-1.0f32, 1.0] {
        pipe_y(&mut v, x - 0.3, z + s * 0.72, hy + 0.45, hy + 1.25, 0.07, mt, 0.45); // antennae
        p(&mut v, Vec3::new(x - 0.3, hy + 1.32, z + s * 0.72), Vec3::new(0.09, 0.09, 0.09), lp, 0.3);
    }
    // Head side pods (sensor ears).
    for s in [-1.0f32, 1.0] {
        p(&mut v, Vec3::new(x, hy + 0.1, z + s * 0.98), Vec3::new(0.55, 0.45, 0.22), ds, 0.45);
        p(&mut v, Vec3::new(x + 0.2, hy + 0.35, z + s * 1.0), Vec3::new(0.3, 0.18, 0.08), lp, 0.3);
    }

    // ---- Backpack: spinal fins + exhaust stacks + tanks --------------------
    for i in 0..5 {
        let fy = torso_y + 1.55 - 0.62 * i as f32;
        p(&mut v, Vec3::new(x - 1.85, fy, z), Vec3::new(0.4, 0.3, 1.5), ds, 0.45);
        p(&mut v, Vec3::new(x - 2.15, fy, z), Vec3::new(0.2, 0.5, 1.1), mt, 0.45);
    }
    for s in [-1.0f32, 1.0] {
        pipe_y(&mut v, x - 1.7, z + s * 0.95, torso_y + 0.2, torso_y + 2.0, 0.3, mt, 0.45); // exhausts
        p(&mut v, Vec3::new(x - 1.7, torso_y + 2.12, z + s * 0.95), Vec3::new(0.4, 0.16, 0.4), ds, 0.45);
        oct_col(&mut v, Vec3::new(x - 1.55, torso_y - 0.9, z + s * 0.8), 0.42, 0.85, mt, 0.45);
    }

    // ---- Arms (shoulder at torso top sides) --------------------------------
    let sh_y = torso_y + 1.35;
    build_arm(&mut v, -1.0, x, sh_y, z - 2.35, pose, mats);
    build_arm(&mut v, 1.0, x, sh_y, z + 2.35, pose, mats);

    // ---- Legs ----------------------------------------------------------------
    let hip_y = pelvis_y - 0.45;
    build_leg(&mut v, -1.0, x, hip_y, z - 0.95, pose, mats);
    build_leg(&mut v, 1.0, x, hip_y, z + 0.95, pose, mats);

    // ---- Umbilical cables (detach upward as umbilical01 -> 1) -------------
    let u = pose.umbilical01;
    for (i, &(s, _)) in [(-1.0f32, -1.0f32), (1.0, 1.0), (0.0, -1.0)].iter().enumerate() {
        let bx = x - 1.6 + 0.35 * s;
        let bz = z + s * 1.1;
        let top_y = 10.9 - u * 1.6; // cables retract toward ceiling rig
        let bot_y = torso_y - 0.55;
        let mid = (top_y + bot_y) * 0.5;
        p(&mut v, Vec3::new(bx, mid, bz), Vec3::new(0.13, (top_y - bot_y) * 0.5, 0.13), ds, 0.45);
        // Connector head at the Titan end (slides off along -x as u rises).
        p(&mut v, Vec3::new(bx - u * 1.4, bot_y + u * 0.8, bz), Vec3::new(0.3, 0.3, 0.3), mt, 0.45);
        let _ = i;
    }

    v
}

/// Cradle/containment frame the Titan sleeps in (static-ish, clamps pose
/// with pose.clamp01). Built as dynamic meshes so clamps can retract.
pub fn cradle_meshes(pose: &TitanPose) -> Vec<BoxMesh> {
    let mut v: Vec<BoxMesh> = Vec::with_capacity(90);
    let ds = atlas::DARK_STEEL;
    let mt = atlas::METAL;
    let sy = atlas::SAFETY_YELLOW;
    let x = TITAN_X;
    let z = TITAN_Z;
    // Bay floor plinth + rails.
    p(&mut v, Vec3::new(x, 0.18, z), Vec3::new(5.0, 0.18, 4.6), ds, 0.4);
    for s in [-1.0f32, 1.0] {
        p(&mut v, Vec3::new(x, 0.42, z + s * 3.4), Vec3::new(4.6, 0.14, 0.3), sy, 0.35);
    }
    // Twin gantry towers (the "cathedral" the Titan is built inside).
    for s in [-1.0f32, 1.0] {
        let tz = z + s * 5.6;
        p(&mut v, Vec3::new(x - 3.4, 4.4, tz), Vec3::new(0.32, 4.4, 0.32), ds, 0.45);
        p(&mut v, Vec3::new(x + 3.4, 4.4, tz), Vec3::new(0.32, 4.4, 0.32), ds, 0.45);
        p(&mut v, Vec3::new(x - 3.1, 8.95, tz), Vec3::new(0.55, 0.35, 0.55), mt, 0.45);
        p(&mut v, Vec3::new(x + 3.1, 8.95, tz), Vec3::new(0.55, 0.35, 0.55), mt, 0.45);
        // Cross braces (stepped).
        for i in 0..4 {
            let by = 2.2 + 2.1 * i as f32;
            p(&mut v, Vec3::new(x - 1.3 + 0.85 * i as f32, by, tz), Vec3::new(0.85, 0.18, 0.18), mt, 0.45);
        }
    }
    // Overhead bridge BEHIND the head (west), umbilicals hang from it.
    p(&mut v, Vec3::new(x - 2.4, 11.3, z), Vec3::new(0.9, 0.35, 8.6), ds, 0.45);
    p(&mut v, Vec3::new(x - 2.4, 11.65, z), Vec3::new(1.0, 0.2, 8.8), mt, 0.45);
    // Containment clamps: arms from towers toward the Titan; retract = slide
    // outward along Z as clamp01 -> 0 (Release act).
    let cl = pose.clamp01;
    for s in [-1.0f32, 1.0] {
        let cz = z + s * (4.55 - cl * 2.0);
        p(&mut v, Vec3::new(x, 4.6, cz), Vec3::new(1.0, 0.45, 0.5), mt, 0.45);
        p(&mut v, Vec3::new(x, 4.6, cz - s * 0.5), Vec3::new(0.8, 0.3, 0.3), sy, 0.4);
        // Ankle clamps low and tight.
        p(&mut v, Vec3::new(x, 1.1, z + s * (3.4 - cl * 1.8)), Vec3::new(0.8, 0.35, 0.4), mt, 0.45);
    }
    v
}
