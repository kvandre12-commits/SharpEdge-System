//! BLACK FORGE facility: massive futuristic industrial hall from `BoxMesh`.
//!
//! Coordinate contract (shared with forge_camera.rs / render_hdr.rs):
//!   hall interior  x -60..60 (long axis), z -18..18, y 0..12 (ceiling)
//!   main entrance  EAST wall x=+60, opening z -8..8, y 0..7, two 8x7 m
//!                  sliding panels (door_meshes / forge_doors below)
//!   exterior apron x 62..110 beyond the doors (+ ground plane to x=130)
//!
//! LIMITATION (by design): BoxMesh has NO rotation — every box is
//! axis-aligned. Cylinders/diagonals are FAKED with stepped/stacked boxes:
//! octagonal-ish pipecross-sections (oct_col/oct_pipe_x/oct_pipe_z), stepped
//! truss diagonals and stair treads. GLASSISH clerestory is opaque atlas
//! material; dawn through it is a renderer-lighting choice, not geometry.
//!
//! Dynamic parts are NOT in `ForgeWorld.boxes` (same pattern as the doors):
//! doors via door_meshes(open01), press ram via forge_ram_meshes(ram_y),
//! crane bridge/trolley/hook via forge_crane_meshes(...). Mill roller cores
//! are static; roller_phase (forge_camera) is a shader/spin cue.
//! Estimated static box count: ~1250 (limit 4000). Deterministic: the only
//! variation is a seeded LCG used for crate-cluster jitter.

use glam::Vec3;

use crate::atlas;
use crate::materials_forge::{eval_pose, PoseKey};
use crate::warehouse::BoxMesh;

/// Hall / door dimensions shared across lanes.
pub const HALL_HALF_X: f32 = 60.0;
pub const HALL_HALF_Z: f32 = 18.0;
pub const HALL_HEIGHT: f32 = 12.0;
pub const DOOR_X: f32 = 60.0;
pub const DOOR_OPENING_HALF_Z: f32 = 8.0;
pub const DOOR_HEIGHT: f32 = 7.0;
/// Forge press placement + ram travel (ram_y = ram BLOCK centre world Y).
/// Rest 5.75 (block top meets crown underside 6.5); bottom of stroke 3.9
/// puts the die shoe (ram_y-1.4) exactly on the glowing billet (top 2.51).
pub const PRESS_X: f32 = -36.0;
pub const PRESS_Z: f32 = -11.0;
pub const RAM_REST_Y: f32 = 5.75;
pub const RAM_BOTTOM_Y: f32 = 3.9;
/// Crane nominal hook height for stills (dynamic pose supplies its own).
pub const HOOK_Y: f32 = 4.3;

#[derive(Clone, Debug)]
pub struct ForgeWorld {
    pub boxes: Vec<BoxMesh>,
    pub statics: Vec<(Vec3, Vec3)>, // (center, half) colliders, mirrors boxes + doors
}

/// Builder mirroring warehouse.rs: every visual box also emits a static.
struct Bld {
    boxes: Vec<BoxMesh>,
    statics: Vec<(Vec3, Vec3)>,
}

impl Bld {
    fn p(&mut self, cx: f32, cy: f32, cz: f32, hx: f32, hy: f32, hz: f32, m: u32, uv: f32) {
        let c = Vec3::new(cx, cy, cz);
        let h = Vec3::new(hx, hy, hz);
        self.boxes.push(BoxMesh { center: c, half: h, material: m, uv_scale: uv });
        self.statics.push((c, h));
    }

    /// Box from min/max corners (easier to reason about than centre/half).
    fn span(&mut self, x0: f32, x1: f32, y0: f32, y1: f32, z0: f32, z1: f32, m: u32, uv: f32) {
        self.p((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5,
               (x1 - x0) * 0.5, (y1 - y0) * 0.5, (z1 - z0) * 0.5, m, uv);
    }

    /// Vertical "cylinder": 3 stacked boxes (plus cross-section + core) —
    /// reads octagonal in silhouette. Fake cylinder, no rotation exists.
    fn oct_col(&mut self, x: f32, z: f32, r: f32, y0: f32, y1: f32, m: u32, uv: f32) {
        let ym = (y0 + y1) * 0.5;
        let hh = (y1 - y0) * 0.5;
        self.p(x, ym, z, r, hh, r * 0.62, m, uv);
        self.p(x, ym, z, r * 0.62, hh, r, m, uv);
        self.p(x, ym, z, r * 0.82, hh, r * 0.82, m, uv);
    }

    /// Horizontal fake pipe along X (cross-section in YZ, octagonal-ish).
    fn oct_pipe_x(&mut self, x0: f32, x1: f32, y: f32, z: f32, r: f32, m: u32, uv: f32) {
        let xm = (x0 + x1) * 0.5;
        let hl = (x1 - x0) * 0.5;
        self.p(xm, y, z, hl, r, r * 0.62, m, uv);
        self.p(xm, y, z, hl, r * 0.62, r, m, uv);
        self.p(xm, y, z, hl, r * 0.82, r * 0.82, m, uv);
    }

    /// Horizontal fake pipe/roller along Z (cross-section in XY).
    fn oct_pipe_z(&mut self, x: f32, y: f32, z0: f32, z1: f32, r: f32, m: u32, uv: f32) {
        let zm = (z0 + z1) * 0.5;
        let hl = (z1 - z0) * 0.5;
        self.p(x, y, zm, r, r * 0.62, hl, m, uv);
        self.p(x, y, zm, r * 0.62, r, hl, m, uv);
        self.p(x, y, zm, r * 0.82, r * 0.82, hl, m, uv);
    }
}

/// Deterministic LCG (crate jitter only; no RNG in layout decisions).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695049738655225);
        ((self.0 >> 40) as f32) / 16777216.0
    }
    fn range(&mut self, a: f32, b: f32) -> f32 { a + (b - a) * self.next() }
}

fn assemble() -> (Vec<BoxMesh>, Vec<(Vec3, Vec3)>) {
    let mut b = Bld { boxes: Vec::new(), statics: Vec::new() };
    let (ds, mt, wd) = (atlas::DARK_STEEL, atlas::METAL, atlas::WOOD);
    let (wp, sy, gl) = (atlas::WALL_PANEL, atlas::SAFETY_YELLOW, atlas::GLASSISH);
    let (cc, lp, rf) = (atlas::CONCRETE, atlas::LIGHT_PANEL, atlas::ROOF);

    // ---- Floor: diamond-plate dark-steel slabs (texture does the plate) ----
    for ix in 0..12 {
        for iz in 0..3 {
            b.p(-55.0 + 10.0 * ix as f32, -0.25, -12.0 + 12.0 * iz as f32,
                5.0, 0.25, 6.0, ds, 0.35);
        }
    }
    // Expansion joints (thin strips proud of the slab tops, avoid z-fight).
    for jx in [-50.0f32, -30.0, -10.0, 10.0, 30.0, 50.0] {
        b.p(jx, 0.007, 0.0, 0.07, 0.007, 18.0, cc, 0.3);
    }
    for jz in [-6.0f32, 6.0] {
        b.p(0.0, 0.007, jz, 60.0, 0.007, 0.07, cc, 0.3);
    }
    // Door threshold plate + outside apron slab and its joints.
    b.span(59.0, 61.0, 0.0, 0.05, -8.0, 8.0, mt, 0.4);
    b.p(85.0, -0.55, 0.0, 45.0, 0.25, 50.0, cc, 0.18); // exterior ground, top -0.30
    b.p(85.0, -0.28, 0.0, 25.0, 0.25, 26.0, cc, 0.22); // yard slab, top -0.03
    for jx in [70.0f32, 80.0, 90.0, 100.0] {
        b.p(jx, -0.016, 0.0, 0.07, 0.014, 26.0, ds, 0.3);
    }
    for jz in [-13.0f32, 13.0] {
        b.p(85.0, -0.016, jz, 25.0, 0.014, 0.07, ds, 0.3);
    }

    // ---- Floor markings: guide stripes, zebra at door, hazard chevrons ----
    for side in [-5.5f32, 5.5] {
        for i in 0..10 { // interior aisle lines, segmented like painted panels
            b.p(-49.5 + 11.0 * i as f32, 0.012, side, 5.2, 0.012, 0.09, sy, 0.3);
        }
        for i in 0..3 { // continuation out onto the apron
            b.p(66.0 + 9.0 * i as f32, -0.016, side, 4.0, 0.014, 0.1, sy, 0.3);
        }
    }
    for i in 0..5 { // zebra bars across the doorway approach
        b.p(57.5, 0.013, -6.0 + 3.0 * i as f32, 1.1, 0.013, 0.35, sy, 0.3);
    }
    // Chevrons: stepped diagonal hatch (axis-aligned boxes approximate / \).
    for i in 0..8 {
        let t = i as f32;
        b.p(52.8 + 0.75 * t, 0.013, -8.6 + 0.75 * t, 0.42, 0.013, 0.16, sy, 0.3);
        b.p(52.8 + 0.75 * t, 0.013, 8.6 - 0.75 * t, 0.42, 0.013, 0.16, sy, 0.3);
        b.p(63.2 + 0.75 * t, -0.016, -8.6 + 0.75 * t, 0.42, 0.014, 0.16, sy, 0.3);
        b.p(63.2 + 0.75 * t, -0.016, 8.6 - 0.75 * t, 0.42, 0.014, 0.16, sy, 0.3);
    }
    // Keep-off borders around press (x -40.5..-31.5, z -14.5..-7.5) and the
    // mill aisle edge (x 4..32 at z=8.5).
    b.p(-36.0, 0.012, -14.5, 4.5, 0.012, 0.09, sy, 0.3);
    b.p(-36.0, 0.012, -7.5, 4.5, 0.012, 0.09, sy, 0.3);
    b.p(-40.5, 0.012, -11.0, 0.09, 0.012, 3.5, sy, 0.3);
    b.p(-31.5, 0.012, -11.0, 0.09, 0.012, 3.5, sy, 0.3);
    b.p(18.0, 0.012, 8.5, 14.0, 0.012, 0.09, sy, 0.3);

    // ---- Long walls (z=+-18): recessed bays between columns, clerestory ----
    for side in [-1.0f32, 1.0] {
        let zw = 18.2 * side; // wall centre plane; interior face at |z|=18.0
        for i in 0..12 {
            let cx = -55.0 + 10.0 * i as f32;
            // Recessed bay back panel (dark, set behind the column faces).
            b.p(cx, 3.4, zw, 3.8, 3.2, 0.18, ds, 0.4);
            b.p(cx, 7.6, zw, 5.0, 1.0, 0.2, wp, 0.2); // header panel above bay
            b.p(cx, 0.35, zw, 5.0, 0.35, 0.2, wp, 0.2); // sill panel below bay
            // Clerestory GLASSISH pane (y 8.6..10.6) + proud mullions.
            b.p(cx, 9.6, zw, 4.2, 1.0, 0.08, gl, 0.3);
            b.p(cx - 4.3, 9.6, zw - 0.05 * side, 0.12, 1.15, 0.14, ds, 0.4);
            b.p(cx + 4.3, 9.6, zw - 0.05 * side, 0.12, 1.15, 0.14, ds, 0.4);
            // Low emissive strip per bay: visible in the near-black opening.
            b.p(cx, 0.35, 17.88 * side, 2.2, 0.07, 0.05, lp, 0.3);
        }
        b.p(0.0, 8.6, zw, 60.0, 0.12, 0.24, ds, 0.4); // clerestory rails
        b.p(0.0, 10.6, zw, 60.0, 0.12, 0.24, ds, 0.4);
        b.p(0.0, 11.3, zw, 60.0, 0.7, 0.2, wp, 0.2); // upper band
        b.p(0.0, 0.25, 17.95 * side, 60.0, 0.25, 0.25, ds, 0.4); // plinth
        b.p(0.0, 8.35, 17.88 * side, 60.0, 0.06, 0.06, lp, 0.3); // wall strip light
    }

    // ---- Structural columns every 10 m on both long walls ----------------
    for i in 0..13 {
        let cx = -60.0 + 10.0 * i as f32;
        for side in [-1.0f32, 1.0] {
            let cz = 17.3 * side;
            b.p(cx, 6.0, cz, 0.4, 6.0, 0.4, ds, 0.45);
            b.p(cx, 0.6, cz, 0.52, 0.6, 0.52, sy, 0.4); // safety-yellow base
            b.p(cx, 9.2, cz, 0.68, 0.22, 0.68, mt, 0.4); // capital plate
            b.p(cx, 9.7, 16.9 * side, 0.3, 0.4, 0.7, ds, 0.4); // crane-rail corbel
            if i % 2 == 0 { // emergency beacon tile (renderer keys red off HW pos)
                b.p(cx, 9.9, 16.82 * side, 0.2, 0.13, 0.1, lp, 0.3);
            }
        }
    }

    // ---- West wall (x=-60): dark forge backdrop, signage, personnel door -
    b.p(-60.2, 6.0, 0.0, 0.2, 6.0, 18.0, wp, 0.2);
    b.p(-59.88, 5.0, 0.0, 0.08, 3.0, 7.0, ds, 0.4); // recessed backdrop panel
    b.p(-59.85, 8.6, 0.0, 0.06, 0.12, 6.0, lp, 0.3); // emissive header strip
    b.p(-59.85, 7.4, 0.0, 0.06, 0.3, 12.0, sy, 0.3); // yellow signage band
    for rz in [-12.0f32, -6.0, 6.0, 12.0] {
        b.p(-59.8, 6.0, rz, 0.25, 6.0, 0.3, ds, 0.4);
    }
    b.p(-59.92, 1.1, -10.0, 0.1, 1.1, 0.55, mt, 0.45); // personnel door leaf
    b.p(-59.9, 2.3, -10.0, 0.12, 0.12, 0.7, sy, 0.3);
    b.p(-59.9, 1.1, -10.68, 0.12, 1.2, 0.12, sy, 0.3);
    b.p(-59.9, 1.1, -9.32, 0.12, 1.2, 0.12, sy, 0.3);

    // ---- East wall (x=+60): REAL 16x7 opening for the sliding doors -------
    b.p(60.2, 6.0, -13.0, 0.2, 6.0, 5.0, wp, 0.2); // side segments z beyond +-8
    b.p(60.2, 6.0, 13.0, 0.2, 6.0, 5.0, wp, 0.2);
    b.p(60.2, 9.5, 0.0, 0.2, 2.5, 8.0, wp, 0.2); // header y 7..12
    // Exterior facade dressing (finale reveal): ribs, signage, lamps.
    for fz in [-16.0f32, -12.0, 12.0, 16.0] {
        b.p(60.45, 6.0, fz, 0.25, 6.0, 0.35, ds, 0.4);
    }
    b.p(60.45, 9.6, 0.0, 0.18, 1.0, 6.5, ds, 0.35); // dark sign panel
    b.p(60.45, 8.35, 0.0, 0.18, 0.25, 8.0, sy, 0.3); // yellow band under sign
    for i in 0..5 { // header clerestory panes
        b.p(60.45, 11.2, -6.0 + 3.0 * i as f32, 0.1, 0.45, 1.1, gl, 0.3);
    }
    for fz in [-4.0f32, 0.0, 4.0] { // flood lamps over the doorway
        b.p(60.5, 6.9, fz, 0.12, 0.16, 0.7, lp, 0.3);
    }
    // Door posts, lintel, hanging rail beam, floor travel tracks (blockers).
    for side in [-1.0f32, 1.0] {
        b.p(59.8, 3.5, 8.35 * side, 0.38, 3.5, 0.38, ds, 0.45);
        b.p(59.8, 0.6, 8.35 * side, 0.46, 0.6, 0.46, sy, 0.4);
        b.p(59.55, 0.06, 8.15 * side, 0.35, 0.06, 4.4, mt, 0.4);
    }
    b.p(59.8, 7.3, 0.0, 0.35, 0.35, 8.7, ds, 0.45); // lintel
    b.p(59.5, 7.45, 0.0, 0.3, 0.28, 17.0, ds, 0.4); // door rail beam (z -17..17)

    // ---- Roof slab, parapet, trusses (stepped diagonals), purlins ---------
    for i in 0..6 {
        b.p(-50.0 + 20.0 * i as f32, 12.2, 0.0, 10.0, 0.2, 18.0, rf, 0.15);
    }
    b.p(60.1, 12.65, 0.0, 0.3, 0.45, 18.2, rf, 0.2); // parapets (facade read)
    b.p(-60.1, 12.65, 0.0, 0.3, 0.45, 18.2, rf, 0.2);
    b.p(0.0, 12.65, -18.1, 60.0, 0.45, 0.3, rf, 0.2);
    b.p(0.0, 12.65, 18.1, 60.0, 0.45, 0.3, rf, 0.2);
    for i in 0..13 {
        let tx = -60.0 + 10.0 * i as f32;
        b.p(tx, 10.9, 0.0, 0.25, 0.25, 18.0, ds, 0.45); // bottom chord
        b.p(tx, 11.75, 0.0, 0.25, 0.18, 18.0, ds, 0.45); // top chord
        for vz in [-18.0f32, -12.0, -6.0, 0.0, 6.0, 12.0, 18.0] {
            b.p(tx, 11.32, vz, 0.16, 0.43, 0.16, ds, 0.4); // verticals
        }
        // Diagonals: 3 stepped boxes per bay, alternating sense (no rotation!).
        for d in 0..6 {
            let za = -15.0 + 6.0 * d as f32; // bay centre z
            let rising = d % 2 == 0;
            for s in 0..3 {
                let f = 0.25 + 0.25 * s as f32; // 0.25 / 0.5 / 0.75 along the bay
                let (zpos, prog) = if rising {
                    (za - 3.0 + 6.0 * f, f)
                } else {
                    (za + 3.0 - 6.0 * f, 1.0 - f)
                };
                b.p(tx, 10.9 + 0.7 * prog, zpos, 0.14, 0.2, 1.5, mt, 0.4);
            }
        }
    }
    for pz in [-12.0f32, -6.0, 0.0, 6.0, 12.0] { // purlins along the hall
        b.p(0.0, 11.55, pz, 60.0, 0.14, 0.14, ds, 0.4);
    }
    // Ceiling light fixtures: housing + emissive tile (3 rows x 10).
    for i in 0..10 {
        let cx = -54.0 + 12.0 * i as f32;
        for lz in [-9.0f32, 0.0, 9.0] {
            b.p(cx, 11.05, lz, 1.9, 0.09, 0.55, ds, 0.4);
            b.p(cx, 10.95, lz, 1.7, 0.05, 0.42, lp, 0.3);
        }
    }

    // ---- Furnace / reactor block (west-south, glow mouth faces aisle) -----
    b.p(-51.0, 3.0, 12.0, 7.0, 3.0, 4.0, wp, 0.2); // main block x-58..-44 z8..16
    b.p(-54.0, 8.0, 13.0, 3.0, 2.0, 2.5, ds, 0.4); // upper block y6..10
    b.oct_col(-55.0, 13.0, 0.95, 9.8, 12.4, ds, 0.45); // chimney stack (fake cyl)
    b.p(-55.0, 12.55, 13.0, 1.2, 0.15, 1.2, mt, 0.4);
    b.p(-48.0, 1.7, 7.96, 2.3, 1.7, 0.08, ds, 0.5); // dark mouth cavity
    for gx in [-49.6f32, -48.0, -46.4] { // glowing mouth tiles (emissive)
        for gy in [1.15f32, 2.25] {
            b.p(gx, gy, 7.86, 0.55, 0.5, 0.07, lp, 0.3);
        }
    }
    b.p(-48.0, 3.55, 7.9, 2.6, 0.3, 0.15, mt, 0.4); // mouth frame
    b.p(-50.5, 1.7, 7.9, 0.25, 1.85, 0.15, mt, 0.4);
    b.p(-45.5, 1.7, 7.9, 0.25, 1.85, 0.15, mt, 0.4);
    b.p(-48.0, 0.18, 7.85, 2.6, 0.18, 0.3, mt, 0.4); // sill
    b.oct_col(-44.5, 14.8, 0.45, 0.0, 3.1, mt, 0.45); // side riser pipes
    b.oct_col(-44.5, 14.8, 0.45, 3.1, 6.2, mt, 0.45);
    b.oct_pipe_x(-56.0, -45.0, 5.4, 15.4, 0.4, mt, 0.45);
    // Furnace lectern (stepped top + upright screen panel).
    b.p(-48.0, 0.5, 5.5, 1.2, 0.5, 0.5, ds, 0.4);
    b.p(-48.0, 1.15, 5.35, 1.2, 0.18, 0.35, mt, 0.4);
    b.p(-48.0, 1.75, 5.15, 1.1, 0.55, 0.07, gl, 0.3);

    // ---- Forge press frame (west-north). Ram itself is DYNAMIC (helper). --
    b.p(PRESS_X, 0.5, PRESS_Z, 3.5, 0.5, 2.5, cc, 0.25); // base
    b.p(PRESS_X, 1.35, PRESS_Z, 2.2, 0.45, 1.8, mt, 0.45); // bed
    b.p(PRESS_X, 1.95, PRESS_Z, 1.1, 0.3, 1.1, ds, 0.4); // lower die, top 2.25
    b.p(PRESS_X, 2.38, PRESS_Z, 0.65, 0.13, 0.65, lp, 0.3); // hot billet, top 2.51
    for dx in [-2.8f32, 2.8] { // uprights
        b.p(PRESS_X + dx, 4.4, PRESS_Z, 0.7, 3.4, 1.15, ds, 0.45);
    }
    for dx in [-2.02f32, 2.02] { // inner guide rails the ram slides between
        b.p(PRESS_X + dx, 4.2, PRESS_Z, 0.12, 2.6, 1.2, mt, 0.4);
    }
    b.p(PRESS_X, 7.4, PRESS_Z, 3.6, 0.9, 1.45, mt, 0.45); // crown beam 6.5..8.3
    b.p(PRESS_X, 8.85, PRESS_Z, 2.1, 0.65, 1.15, ds, 0.4); // crown tank
    for dx in [-1.4f32, 1.4] { // hydraulic cylinders on crown (fake oct cols)
        b.oct_col(PRESS_X + dx, PRESS_Z, 0.48, 8.3, 9.7, mt, 0.45);
    }
    b.p(-31.8, 1.2, PRESS_Z, 1.1, 1.2, 1.6, ds, 0.4); // drive motor cabinet
    // Press console facing the press (screens are stepped boxes = fake tilt).
    b.p(PRESS_X, 0.55, -6.3, 1.7, 0.55, 0.55, ds, 0.4);
    b.p(PRESS_X, 1.2, -6.55, 1.7, 0.15, 0.3, mt, 0.4);
    b.p(PRESS_X, 1.75, -6.85, 1.5, 0.5, 0.06, gl, 0.3);
    b.p(PRESS_X, 2.15, -7.0, 1.5, 0.35, 0.06, gl, 0.3);
    b.p(PRESS_X, 1.35, -6.02, 1.5, 0.08, 0.05, lp, 0.3);
    b.p(-34.2, 0.8, -6.3, 0.6, 0.8, 0.6, mt, 0.4);

    // ---- Rolling mill line (south, strip travels +x through 3 stands) -----
    for sx in [8.0f32, 16.0, 24.0] {
        for cz in [10.2f32, 15.8] { // cheek housings
            b.p(sx, 2.2, cz, 1.1, 2.2, 0.8, ds, 0.45);
            b.p(sx, 0.3, cz, 1.4, 0.3, 1.1, cc, 0.25); // foot
        }
        b.p(sx, 4.85, 13.0, 1.1, 0.55, 3.6, mt, 0.45); // top beam
        // Roller pair: fake cylinders along Z (stacked octagonal-ish boxes).
        b.oct_pipe_z(sx, 2.15, 10.2, 15.8, 0.55, mt, 0.45); // lower roller
        b.oct_pipe_z(sx, 3.45, 10.2, 15.8, 0.55, mt, 0.45); // upper roller
        b.p(sx, 1.1, 16.9, 1.3, 1.1, 0.9, ds, 0.4); // drive motor behind stand
        b.oct_pipe_z(sx, 1.6, 15.6, 16.6, 0.4, mt, 0.45); // coupling shaft
    }
    b.p(18.0, 2.8, 13.0, 13.0, 0.08, 1.15, mt, 0.5); // strip sheet in the bite
    for tx in [-1.0f32, 35.0] { // entry / exit roller tables
        b.p(tx, 1.15, 13.0, 5.0, 0.15, 2.6, ds, 0.4);
        for lx in [tx - 4.0, tx + 4.0] {
            for lz in [11.9f32, 14.1] {
                b.p(lx, 0.55, lz, 0.15, 0.55, 0.15, ds, 0.4);
            }
        }
    }
    // Steel coils (fake cylinders along Z) + dark hollow cores.
    b.oct_pipe_z(0.0, 1.5, 7.6, 9.4, 1.5, mt, 0.5);
    b.p(0.0, 1.5, 8.5, 0.8, 0.8, 0.95, ds, 0.5);
    b.oct_pipe_z(30.0, 1.1, 8.2, 9.4, 1.1, mt, 0.5);
    b.p(30.0, 1.1, 8.8, 0.55, 0.55, 0.65, ds, 0.5);
    // Mill console facing the line (aisle side is -z here).
    b.p(16.0, 0.55, 7.2, 1.8, 0.55, 0.55, ds, 0.4);
    b.p(16.0, 1.2, 7.45, 1.8, 0.15, 0.3, mt, 0.4);
    b.p(16.0, 1.75, 7.75, 1.6, 0.5, 0.06, gl, 0.3);
    b.p(16.0, 2.15, 7.9, 1.6, 0.35, 0.06, gl, 0.3);
    b.p(16.0, 1.35, 6.9, 1.6, 0.08, 0.05, lp, 0.3);
    b.p(17.4, 1.05, 6.95, 0.18, 0.18, 0.1, sy, 0.3); // e-stop block

    // ---- North conveyor run (z=-13, x -20..20), crates + a barrel ride it -
    b.p(0.0, 1.05, -13.0, 20.0, 0.12, 0.95, ds, 0.4); // belt slab
    for rz in [-13.95f32, -12.05] {
        b.p(0.0, 1.28, rz, 20.0, 0.08, 0.08, mt, 0.4);
    }
    for i in 0..9 {
        b.p(-20.0 + 5.0 * i as f32, 0.5, -13.0, 0.14, 0.5, 0.8, ds, 0.4);
    }
    b.p(20.8, 0.85, -13.0, 1.0, 0.85, 1.2, mt, 0.45); // drive housing
    b.p(-20.6, 0.9, -13.0, 0.7, 0.7, 1.2, sy, 0.4); // tail guard
    for cx in [-12.0f32, -1.0, 10.0] {
        b.p(cx, 1.55, -13.0, 0.75, 0.38, 0.62, wd, 0.6);
    }
    b.p(16.0, 1.68, -13.0, 0.34, 0.51, 0.34, mt, 0.45); // barrel on belt
    b.p(16.0, 1.9, -13.0, 0.38, 0.09, 0.38, ds, 0.4);

    // ---- Gantry crane runway (bridge/trolley/hook are DYNAMIC, see helper) -
    for side in [-1.0f32, 1.0] {
        b.p(0.0, 10.25, 16.9 * side, 59.0, 0.22, 0.28, ds, 0.45); // runway rail
        b.p(0.0, 9.95, 17.4 * side, 59.0, 0.18, 0.5, mt, 0.4); // rail seat beam
        for ex in [-58.0f32, 58.0] {
            b.p(ex, 10.25, 16.9 * side, 0.3, 0.5, 0.5, sy, 0.4); // end stops
        }
    }

    // ---- Pipe rack along north wall (pipes are faked octagonal runs) -------
    for i in 0..11 {
        let px = -50.0 + 10.0 * i as f32;
        b.p(px, 1.5, -16.1, 0.18, 1.5, 0.18, ds, 0.4); // support post
        b.p(px, 2.95, -16.6, 0.18, 0.14, 1.1, ds, 0.4); // support arm
    }
    b.oct_pipe_x(-52.0, 52.0, 3.35, -16.9, 0.3, mt, 0.45);
    b.oct_pipe_x(-52.0, 52.0, 4.15, -16.45, 0.26, ds, 0.4);
    b.oct_pipe_x(-52.0, 52.0, 4.9, -16.9, 0.22, mt, 0.45);
    for dx in [-40.0f32, 0.0, 40.0] { // drops down to floor machines
        b.p(dx, 1.65, -16.9, 0.3, 1.65, 0.3, mt, 0.45);
        b.p(dx, 1.6, -16.45, 0.35, 0.35, 0.07, sy, 0.3); // flat square valve wheel
    }

    // ---- Catwalk along south wall (deck y=6, x -44..44, z ~16.3) -----------
    for i in 0..8 {
        b.p(-38.5 + 11.0 * i as f32, 5.95, 16.3, 5.5, 0.12, 1.35, ds, 0.35);
    }
    b.p(0.0, 5.72, 15.02, 44.0, 0.28, 0.12, mt, 0.4); // edge beam
    for i in 0..24 { // railing posts every 4 m
        b.p(-44.0 + 4.0 * i as f32, 6.6, 15.25, 0.05, 0.55, 0.05, mt, 0.4);
    }
    b.p(0.0, 7.18, 15.25, 44.0, 0.05, 0.05, mt, 0.4); // top rail
    b.p(0.0, 6.68, 15.25, 44.0, 0.04, 0.04, mt, 0.4); // mid rail
    for i in 0..11 { // wall brackets: 3 stepped boxes faking the diagonal
        let bx = -40.0 + 8.0 * i as f32;
        b.p(bx, 5.25, 16.6, 0.12, 0.18, 0.5, ds, 0.4);
        b.p(bx, 4.8, 17.05, 0.12, 0.18, 0.45, ds, 0.4);
        b.p(bx, 4.35, 17.5, 0.12, 0.18, 0.4, ds, 0.4);
    }
    // Stair tower at east end: solid stepped boxes (fake staircase), top y=6.
    for i in 0..12 {
        let sx = 45.5 + 0.95 * i as f32;
        let top = 0.5 + 0.5 * i as f32;
        b.p(sx, top * 0.5, 16.3, 0.5, top * 0.5, 0.95, ds, 0.4);
        b.p(sx, top + 1.0, 15.35, 0.5, 0.05, 0.05, mt, 0.4); // stepped handrail
    }
    // West access ladder against the south wall.
    b.p(-45.0, 3.0, 17.35, 0.06, 3.0, 0.06, mt, 0.4);
    b.p(-45.0, 3.0, 17.85, 0.06, 3.0, 0.06, mt, 0.4);
    for i in 0..8 {
        b.p(-45.0, 0.5 + 0.75 * i as f32, 17.6, 0.05, 0.05, 0.3, mt, 0.4);
    }

    // ---- Crate clusters (seeded LCG jitter, stacks off the camera aisle) --
    let mut lcg = Lcg(0xB1ACF04E);
    let clusters: [(f32, f32); 5] = [(-52.0, -11.0), (-16.0, -9.0), (36.0, -11.0),
                                     (43.0, 10.5), (-8.0, -15.0)];
    for (idx, &(cx, cz)) in clusters.iter().enumerate() {
        b.p(cx, 0.09, cz, 2.2, 0.09, 2.2, wd, 0.6); // pallet
        for (i, &ox) in [-1.35f32, 0.0, 1.35].iter().enumerate() {
            for (j, &oz) in [-1.35f32, 0.0, 1.35].iter().enumerate() {
                if lcg.next() < 0.15 {
                    continue; // gap in the stack pattern
                }
                let px = cx + ox + lcg.range(-0.15, 0.15);
                let pz = cz + oz + lcg.range(-0.15, 0.15);
                let hgt = 1 + ((i + 2 * j + idx) % 3);
                for lvl in 0..hgt {
                    let m = if (i + j + lvl) % 4 == 0 { mt } else { wd };
                    b.p(px, 0.72 + 1.08 * lvl as f32, pz, 0.54, 0.54, 0.54, m, 0.55);
                }
            }
        }
    }
    // Barrels (box + band) and bollards (dark shaft, yellow cap band).
    let barrels: [(f32, f32); 8] = [(50.0, -14.0), (51.0, -13.2), (49.3, -13.4),
                                    (-24.0, 15.5), (-23.2, 15.2), (24.0, -16.0),
                                    (55.0, 13.0), (12.0, 16.9)];
    for &(bx, bz) in barrels.iter() {
        b.p(bx, 0.55, bz, 0.34, 0.55, 0.34, mt, 0.45);
        b.p(bx, 0.8, bz, 0.39, 0.09, 0.39, ds, 0.4);
    }
    for &(bx, bz) in [(58.0f32, -9.5f32), (58.0, 9.5), (-40.5, -7.5), (-31.5, -7.5)].iter() {
        b.p(bx, 0.5, bz, 0.22, 0.5, 0.22, ds, 0.4);
        b.p(bx, 0.85, bz, 0.26, 0.15, 0.26, sy, 0.4);
    }

    // ---- Exterior: silos flanking the facade, fence, yard dressing ---------
    for &(sx, sz) in [(72.0f32, -30.0f32), (76.0, 30.0)].iter() {
        b.p(sx, 0.15, sz, 3.6, 0.45, 3.6, cc, 0.3); // base ring meets ground
        b.oct_col(sx, sz, 3.1, 0.3, 4.3, ds, 0.35); // tank levels (fake cyl)
        b.oct_col(sx, sz, 3.1, 4.3, 8.3, ds, 0.35);
        b.oct_col(sx, sz, 3.1, 8.3, 11.8, ds, 0.35);
        b.p(sx, 12.3, sz, 2.6, 0.5, 2.6, rf, 0.25); // stepped pyramid caps
        b.p(sx, 13.05, sz, 1.7, 0.5, 1.7, rf, 0.25);
        b.p(sx, 13.8, sz, 0.8, 0.5, 0.8, rf, 0.25);
    }
    b.p(98.0, 3.7, -20.0, 8.0, 4.0, 6.0, rf, 0.2); // distant yard buildings
    b.p(98.0, 7.85, -20.0, 8.4, 0.3, 6.4, ds, 0.3);
    b.p(92.0, 2.2, 24.0, 6.0, 2.5, 5.0, wp, 0.2);
    b.p(68.0, 1.55, -22.0, 3.2, 1.55, 1.3, mt, 0.4); // container stacks
    b.p(68.0, 4.65, -22.0, 3.2, 1.55, 1.3, wd, 0.5);
    b.p(75.5, 1.55, -22.0, 3.2, 1.55, 1.3, ds, 0.4);
    // Perimeter fence: posts + 2 rails; gate gap |z|<4 in the east run.
    for i in 0..14 {
        let fz = -26.0 + 4.0 * i as f32;
        if fz.abs() < 4.0 {
            continue;
        }
        b.p(104.0, 1.5, fz, 0.09, 1.5, 0.09, mt, 0.4);
    }
    for segz in [-15.0f32, 15.0] {
        b.p(104.0, 2.9, segz, 0.05, 0.06, 11.0, mt, 0.4);
        b.p(104.0, 1.4, segz, 0.05, 0.06, 11.0, mt, 0.4);
    }
    for side in [-26.0f32, 26.0] {
        for i in 0..6 {
            b.p(64.0 + 8.0 * i as f32, 1.5, side, 0.09, 1.5, 0.09, mt, 0.4);
        }
        b.p(84.0, 2.9, side, 20.0, 0.06, 0.05, mt, 0.4);
        b.p(84.0, 1.4, side, 20.0, 0.06, 0.05, mt, 0.4);
    }
    for &(px, pz) in [(68.0f32, -16.0f32), (68.0, 16.0), (92.0, -18.0)].iter() {
        b.oct_col(px, pz, 0.22, 0.0, 7.0, ds, 0.4); // floodlight poles
        b.p(px, 7.15, pz, 0.7, 0.18, 0.4, lp, 0.3);
    }
    // Parked forklift-ish block vehicle on the apron.
    b.p(80.0, 0.6, 6.0, 1.3, 0.6, 0.75, sy, 0.45);
    b.p(79.4, 1.5, 6.0, 0.55, 0.55, 0.65, gl, 0.35);
    b.p(81.5, 1.5, 6.0, 0.08, 1.5, 0.7, ds, 0.4);
    for fz in [-0.35f32, 0.35] {
        b.p(82.3, 0.12, 6.0 + fz, 0.8, 0.06, 0.15, mt, 0.4);
    }
    // Dawn sky-glow backdrop panels (through-door / clerestory reveal).
    b.p(118.0, 9.0, 0.0, 0.5, 9.5, 42.0, lp, 0.05); // main east backdrop
    b.p(98.0, 7.0, -48.0, 22.0, 7.0, 0.5, lp, 0.05); // side glow panels
    b.p(98.0, 7.0, 48.0, 22.0, 7.0, 0.5, lp, 0.05);

    (b.boxes, b.statics)
}

/// Build the static facility (dynamic doors/machinery excluded, see header).
pub fn build_forge() -> ForgeWorld {
    let (boxes, mut statics) = assemble();
    statics.extend(door_meshes(0.0).iter().map(|bx| (bx.center, bx.half)));
    ForgeWorld { boxes, statics }
}

/// Collision statics for a given door opening (0 = shut, 1 = fully open).
/// Includes the door panels at their posed position (travel blockers) plus
/// the static floor tracks; swap this list in when doors move.
pub fn forge_statics(open01: f32) -> Vec<(Vec3, Vec3)> {
    let (_boxes, mut statics) = assemble();
    statics.extend(door_meshes(open01).iter().map(|bx| (bx.center, bx.half)));
    statics
}

// ---- Sliding doors ---------------------------------------------------------
// Pose is evaluated with materials_forge::eval_pose (smoothstep between two
// PoseKeys at frames 0/1000; open01 maps onto that span, so displacement is
// smoothstep(open01) — compounded with the camera's own smoothstep ramp it
// stays monotonic 0->1 with eased ends). Panels slide INSIDE the east wall.

fn door_pose(open01: f32, closed_z: f32, open_z: f32) -> Vec3 {
    let f = (open01.clamp(0.0, 1.0) * 1000.0) as u32;
    let keys = [
        PoseKey { frame: 0, pos: Vec3::new(59.55, 3.5, closed_z), rot_y_deg: 0.0, scale: 1.0 },
        PoseKey { frame: 1000, pos: Vec3::new(59.55, 3.5, open_z), rot_y_deg: 0.0, scale: 1.0 },
    ];
    eval_pose(&keys, f).0
}

/// Door panel centres at `open01`: (left = -z panel, right = +z panel).
/// Closed z = -/+4.0 (panels meet at z=0); open z = -/+12.35 (clear of the
/// z -8..8 opening, parked against the side wall segments).
pub fn forge_doors(open01: f32) -> (Vec3, Vec3) {
    (
        door_pose(open01, -4.0, -12.35),
        door_pose(open01, 4.0, 12.35),
    )
}

/// (dx,dy,dz, hx,hy,hz, material, uv) per door, relative to panel centre.
/// Panel is 8 m wide (z) x 7 m tall (y) x 0.36 m thick (x).
const DOOR_TEMPLATE: [(f32, f32, f32, f32, f32, f32, u32, f32); 11] = [
    (0.0, 0.0, 0.0, 0.18, 3.5, 4.0, atlas::METAL, 0.45), // main slab
    (-0.24, 3.05, 0.0, 0.06, 0.35, 3.9, atlas::DARK_STEEL, 0.4), // inner rails
    (-0.24, -3.05, 0.0, 0.06, 0.35, 3.9, atlas::DARK_STEEL, 0.4),
    (-0.24, 0.0, 0.0, 0.06, 0.25, 3.9, atlas::DARK_STEEL, 0.4),
    (-0.24, 0.0, -2.6, 0.06, 3.3, 0.28, atlas::DARK_STEEL, 0.4), // stiffeners
    (-0.24, 0.0, 2.6, 0.06, 3.3, 0.28, atlas::DARK_STEEL, 0.4),
    (-0.26, -2.75, 0.0, 0.05, 0.55, 3.95, atlas::SAFETY_YELLOW, 0.35), // hazard base
    (0.24, -2.75, 0.0, 0.05, 0.55, 3.95, atlas::SAFETY_YELLOW, 0.35), // outer face
    (-0.2, 2.2, 0.0, 0.05, 0.35, 2.2, atlas::GLASSISH, 0.3), // vision slit
    (0.0, 3.72, -2.8, 0.3, 0.3, 0.5, atlas::DARK_STEEL, 0.4), // roller bogies
    (0.0, 3.72, 2.8, 0.3, 0.3, 0.5, atlas::DARK_STEEL, 0.4),
];

/// Both door panels (22 boxes) posed by `open01` in [0,1].
pub fn door_meshes(open01: f32) -> Vec<BoxMesh> {
    let (left, right) = forge_doors(open01);
    let mut v = Vec::with_capacity(22);
    for centre in [left, right] {
        for t in DOOR_TEMPLATE.iter() {
            v.push(BoxMesh {
                center: centre + Vec3::new(t.0, t.1, t.2),
                half: Vec3::new(t.3, t.4, t.5),
                material: t.6,
                uv_scale: t.7,
            });
        }
    }
    v
}

// ---- Dynamic machinery helpers (renderer poses these from MachinePose) -----

/// Press ram + die shoe + piston at ram block-centre height `ram_y`
/// (range RAM_BOTTOM_Y..=RAM_REST_Y; see forge_camera::forge_machine_pose).
pub fn forge_ram_meshes(ram_y: f32) -> Vec<BoxMesh> {
    let mk = |c: Vec3, h: Vec3, m: u32, uv: f32| BoxMesh { center: c, half: h, material: m, uv_scale: uv };
    let mut v = vec![
        mk(Vec3::new(PRESS_X, ram_y, PRESS_Z), Vec3::new(1.6, 0.75, 1.3), atlas::DARK_STEEL, 0.4),
        mk(Vec3::new(PRESS_X, ram_y - 1.05, PRESS_Z), Vec3::new(1.1, 0.35, 1.1), atlas::METAL, 0.45),
        mk(Vec3::new(PRESS_X - 1.75, ram_y, PRESS_Z), Vec3::new(0.18, 0.55, 1.0), atlas::METAL, 0.4),
        mk(Vec3::new(PRESS_X + 1.75, ram_y, PRESS_Z), Vec3::new(0.18, 0.55, 1.0), atlas::METAL, 0.4),
        mk(Vec3::new(PRESS_X, ram_y + 0.85, PRESS_Z), Vec3::new(0.62, 0.16, 0.62), atlas::METAL, 0.4),
    ];
    // Piston rod(s) from ram top up to the crown underside (6.5), if extended.
    let top = ram_y + 0.75;
    if 6.5 - top > 0.08 {
        let len = 6.5 - top;
        v.push(mk(Vec3::new(PRESS_X, top + len * 0.5, PRESS_Z), Vec3::new(0.45, len * 0.5, 0.45), atlas::METAL, 0.45));
        v.push(mk(Vec3::new(PRESS_X, top + len * 0.5, PRESS_Z), Vec3::new(0.3, len * 0.5, 0.3), atlas::METAL, 0.45));
    }
    v
}

/// Gantry crane bridge + trolley + hoist cable/hook/spreader.
/// `bridge_x` = bridge travel along hall long axis (world X, -50..50);
/// `trolley_z` = trolley offset across the hall width (world Z, -17..17);
/// `hook_y` = hook block centre height (cable column fakes the hoist line,
/// festoon cable is 4 stepped sag segments — no catenary curve possible).
pub fn forge_crane_meshes(bridge_x: f32, trolley_z: f32, hook_y: f32) -> Vec<BoxMesh> {
    let mk = |c: Vec3, h: Vec3, m: u32, uv: f32| BoxMesh { center: c, half: h, material: m, uv_scale: uv };
    let (ds, mt, sy) = (atlas::DARK_STEEL, atlas::METAL, atlas::SAFETY_YELLOW);
    let mut v = vec![
        mk(Vec3::new(bridge_x - 0.55, 9.9, 0.0), Vec3::new(0.35, 0.45, 17.0), mt, 0.45), // girders
        mk(Vec3::new(bridge_x + 0.55, 9.9, 0.0), Vec3::new(0.35, 0.45, 17.0), mt, 0.45),
        mk(Vec3::new(bridge_x, 10.42, 0.0), Vec3::new(0.85, 0.07, 17.0), ds, 0.4), // walkway
        mk(Vec3::new(bridge_x - 0.8, 11.05, 0.0), Vec3::new(0.04, 0.04, 17.0), mt, 0.4), // handrails
        mk(Vec3::new(bridge_x + 0.8, 11.05, 0.0), Vec3::new(0.04, 0.04, 17.0), mt, 0.4),
        mk(Vec3::new(bridge_x, 9.9, -16.9), Vec3::new(1.3, 0.5, 0.9), ds, 0.4), // end trucks
        mk(Vec3::new(bridge_x, 9.9, 16.9), Vec3::new(1.3, 0.5, 0.9), ds, 0.4),
        mk(Vec3::new(bridge_x, 9.3, trolley_z), Vec3::new(1.15, 0.5, 1.25), ds, 0.4), // trolley
        mk(Vec3::new(bridge_x, 9.3, trolley_z), Vec3::new(1.2, 0.18, 1.3), sy, 0.4), // trolley band
        mk(Vec3::new(bridge_x, 8.75, trolley_z), Vec3::new(0.6, 0.35, 0.7), mt, 0.45), // hoist drum
        mk(Vec3::new(bridge_x, hook_y, trolley_z), Vec3::new(0.38, 0.5, 0.38), sy, 0.4), // hook block
        mk(Vec3::new(bridge_x, hook_y - 0.65, trolley_z), Vec3::new(0.12, 0.3, 0.12), ds, 0.4), // hook tip
        mk(Vec3::new(bridge_x, hook_y - 0.85, trolley_z), Vec3::new(0.12, 0.12, 1.7), mt, 0.4), // spreader
    ];
    for sx in [-0.8f32, 0.8] { // walkway handrail posts
        for pz in [-16.0f32, -8.0, 0.0, 8.0, 16.0] {
            v.push(mk(Vec3::new(bridge_x + sx, 10.75, pz), Vec3::new(0.04, 0.35, 0.04), mt, 0.4));
        }
    }
    // Festoon cable: 4 stepped segments sagging from trolley to south truck.
    for i in 0..4 {
        let f = (i as f32 + 0.5) / 4.0;
        let zz = trolley_z + (16.2 - trolley_z) * f;
        let sag = (f * std::f32::consts::PI).sin() * 0.4;
        v.push(mk(Vec3::new(bridge_x, 8.95 - sag, zz), Vec3::new(0.07, 0.07, (16.2 - trolley_z) / 8.0 + 0.2), ds, 0.4));
    }
    // Hoist cable column (thin box pair reads as cable at distance).
    if 8.5 - hook_y > 0.1 {
        let len = 8.5 - hook_y;
        v.push(mk(Vec3::new(bridge_x, hook_y + 0.45 + len * 0.5, trolley_z), Vec3::new(0.06, len * 0.5, 0.06), ds, 0.4));
    }
    v
}

/// Convenience: all dynamic machinery boxes for one pose (ram + crane).
pub fn forge_machinery_meshes(ram_y: f32, bridge_x: f32, trolley_z: f32, hook_y: f32) -> Vec<BoxMesh> {
    let mut v = forge_ram_meshes(ram_y);
    v.extend(forge_crane_meshes(bridge_x, trolley_z, hook_y));
    v
}
