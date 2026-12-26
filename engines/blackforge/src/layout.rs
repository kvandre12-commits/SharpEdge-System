//! v0.3 scene composition: CC0 prop placements, their colliders, and the
//! cinematic camera poses. Warehouse boxes come from warehouse.rs; this
//! module adds the imported-asset layer on top.

use glam::Vec3;
use std::path::Path;

use crate::props::{load_prop, placement, PropAsset, Placement};

pub struct LoadedProps {
    pub assets: Vec<PropAsset>,
    pub placements: Vec<Placement>,
    /// (center, half) AABB colliders for placed props (world space).
    pub colliders: Vec<(Vec3, Vec3)>,
    pub tri_stats: Vec<(String, usize, usize)>, // id, original, shipped tris
    pub texture_sets: usize,
}

pub fn load_all_props(models_dir: &Path) -> Result<LoadedProps, String> {
    // (id, max_tris budget for CPU rasterizer)
    let specs: [(&str, usize); 8] = [
        ("Shelf_01", 800),
        ("plastic_crate_01", 6000),
        ("cardboard_box_01", 4000),
        ("Barrel_01", 1200),
        ("drill_press_01", 6000),
        ("overhead_crane", 200000),
        ("hanging_industrial_lamp", 3000),
        ("propane_tank", 1800),
    ];
    let mut assets = Vec::new();
    let mut tri_stats = Vec::new();
    let mut texture_sets = 0usize;
    for (id, budget) in specs {
        let path = models_dir.join(format!("{id}.gltf"));
        let asset = load_prop(id, &path, budget).map_err(|e| e.to_string())?;
        let orig = asset.mesh.original_tris;
        let shipped = asset.mesh.indices.len() / 3;
        tri_stats.push((id.to_string(), orig, shipped));
        if asset.textures.normal.is_some() {
            texture_sets += 1;
        }
        assets.push(asset);
    }
    let by_id = |id: &str| assets.iter().find(|a| a.id == id).expect("asset loaded");
    let mut placements: Vec<Placement> = Vec::new();
    let mut push = |pl: Placement| placements.push(pl);

    // Overhead crane spanning the hall (bridge at y≈4.4, rails at x=±19.4).
    // Model is 12.5m long; stretch X to span 38m, position bridge over center.
    {
        // Model: 12.5m long (X) bridge on 4.6m frame. Yaw 90deg puts its
        // length across Z; scale X (now along Z after yaw) 2.4x spans the
        // 30m between rails. Lifted so bridge girder sits at y~5.2.
        let a = by_id("overhead_crane");
        let pl = crate::props::placement_ex(
            a,
            Vec3::new(0.0, 5.2, -2.0),
            90.0,
            Vec3::new(1.6, 1.0, 1.0),
            [1.0, 1.0, 1.0, 1.0],
        );
        push(pl);
    }
    // Shelving units along the north wall (real CC0 shelves, 3 of them).
    for (i, x) in [(-10.0f32, -10.0), (-5.0, -5.0), (5.0, 5.0)].iter().enumerate() {
        let _ = i;
        let a = by_id("Shelf_01");
        push(placement(a, Vec3::new(x.0, 0.0, -13.5), 0.0, 2.2));
    }
    // Drill press station near the west wall.
    push(placement(by_id("drill_press_01"), Vec3::new(-17.5, 0.54, -6.0), 90.0, 1.0));
    // Hanging industrial lamps (2 of the 6 point lights get visible models).
    push(placement(by_id("hanging_industrial_lamp"), Vec3::new(0.0, 5.5, -8.0), 0.0, 1.0));
    push(placement(by_id("hanging_industrial_lamp"), Vec3::new(0.0, 5.5, 8.0), 0.0, 1.0));
    // Crates cluster (plastic crates stacked by the door + cardboard).
    let crate_spots: [(f32, f32, f32); 6] = [
        (16.5, 0.0, -3.5), (16.5, 0.26, -3.5), (17.1, 0.0, -3.4),
        (16.8, 0.0, -2.9), (16.5, 0.52, -3.5), (17.4, 0.0, -3.9),
    ];
    for (x, y, z) in crate_spots {
        push(placement(by_id("plastic_crate_01"), Vec3::new(x, y, z), 15.0, 1.0));
    }
    // Cardboard boxes mid-aisle.
    for (x, y, z) in [(-3.0f32, 0.18, 3.0), (-2.6, 0.18, 3.4), (-3.0, 0.52, 3.2)] {
        push(placement(by_id("cardboard_box_01"), Vec3::new(x, y, z), -20.0, 1.0));
    }
    // Barrels near the roll-up door + propane tanks by the drill press.
    for (x, z) in [(-13.0f32, -13.0f32), (-12.3, -12.6), (-13.2, -12.4)] {
        push(placement(by_id("Barrel_01"), Vec3::new(x, 0.01, z), 0.0, 1.0));
    }
    for (x, z) in [(-18.2f32, -4.5f32), (-18.2, -3.9)] {
        push(placement(by_id("propane_tank"), Vec3::new(x, 0.0, z), 0.0, 1.0));
    }

    let colliders = placements
        .iter()
        .map(|pl| (pl.collider_center, pl.collider_half))
        .collect();
    Ok(LoadedProps { assets, placements, colliders, tri_stats, texture_sets })
}

/// Cinematic poses: (name, eye, yaw, pitch).
pub fn cinematic_poses() -> Vec<(&'static str, Vec3, f32, f32)> {
    vec![
        // Sun shaft through the east loading door.
        ("door_shaft.png", Vec3::new(6.0, 2.6, 0.0), -1.5708, -0.10),
        // Crane vista down the hall.
        ("crane_vista.png", Vec3::new(-10.0, 2.6, 6.0), -0.895, 0.145),
        // Lamp close-up under a fixture.
        ("lamp_closeup.png", Vec3::new(1.8, 3.4, -6.2), 2.75, 0.42),
    ]
}

/// The two v0.2 camera poses, verbatim (before/after evidence).
pub fn legacy_poses() -> Vec<(&'static str, Vec3, f32, f32)> {
    vec![
        ("warehouse.png", Vec3::new(0.0, 3.0, 13.5), 0.15, -0.06),
        ("warehouse_aisle.png", Vec3::new(-8.0, 2.2, 4.0), -1.2, -0.08),
    ]
}
