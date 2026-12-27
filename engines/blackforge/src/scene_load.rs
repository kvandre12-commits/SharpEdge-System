//! Governed scene assembly: manifest -> (shell boxes, prop assets,
//! placements, colliders, lights, cameras). Replaces warehouse.rs /
//! layout.rs hardcoded builders. Every asset was hash-verified by
//! scene_manifest before decode; triangle caps enforced here.

use std::collections::BTreeMap;

use glam::{Mat4, Vec3};

use crate::gltf_load;
use crate::props::{self, Placement, PropAsset, PropMesh, PropTextures};
use crate::scene_manifest::{LoadedScene, PlacementEntry, SceneError};
use crate::warehouse::BoxMesh;

type SResult<T> = Result<T, SceneError>;

pub struct AssembledWorld {
    pub boxes: Vec<BoxMesh>,
    pub statics: Vec<(Vec3, Vec3)>,
    pub assets: Vec<PropAsset>,
    pub placements: Vec<Placement>,
    pub colliders: Vec<(Vec3, Vec3)>,
    pub tri_stats: Vec<(String, usize, usize)>,
    pub texture_sets: usize,
    pub untextured_assets: usize,
}

fn bounds(positions: &[[f32; 3]]) -> (Vec3, Vec3) {
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for p in positions {
        let v = Vec3::from_array(*p);
        mn = mn.min(v);
        mx = mx.max(v);
    }
    (mn, mx)
}

fn srgb8(c: f32) -> u8 {
    // linear factor -> sRGB byte for the 1x1 diffuse texture
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Untextured GLB -> PropAsset with generated 1x1 textures carrying the
/// file's canonical PBR factors (diffuse = baseColor sRGB, ORM packed
/// G=roughness B=metallic per glTF convention). No texture invention
/// beyond encoding the file's own factors.
fn load_untextured_glb(id: &str, path: &std::path::Path) -> SResult<PropAsset> {
    let m = gltf_load::load_glb(path).map_err(|e| SceneError::Parse(format!("{id}: {e}")))?;
    let tris = m.indices.len() / 3;
    let (mn, mx) = bounds(&m.positions);
    let diff = (1, 1, vec![
        srgb8(m.base_color_factor[0]), srgb8(m.base_color_factor[1]),
        srgb8(m.base_color_factor[2]), (m.base_color_factor[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]);
    let normal = (1, 1, vec![128, 128, 255, 255]);
    let arm = (1, 1, vec![255, (m.roughness.clamp(0.0, 1.0) * 255.0).round() as u8,
                             (m.metallic.clamp(0.0, 1.0) * 255.0).round() as u8, 255]);
    Ok(PropAsset {
        id: id.to_string(),
        mesh: PropMesh {
            positions: m.positions, normals: m.normals, uvs: m.uvs,
            indices: m.indices, original_tris: tris, bounds_min: mn, bounds_max: mx,
        },
        textures: PropTextures { diff, normal: Some(normal), arm: Some(arm), emissive: None },
        material_name: String::new(),
    })
}

fn placement_from_entry(asset: &PropAsset, pl: &PlacementEntry) -> Placement {
    let scale = Vec3::new(pl.scale[0], pl.scale[1], pl.scale[2]);
    let mut p = props::placement_ex(asset, Vec3::from_array(pl.position), pl.yaw_deg, scale, pl.tint);
    if pl.collider == "none" {
        p.collider_half = Vec3::ZERO;
    }
    p
}

pub fn assemble(scene: &LoadedScene) -> SResult<AssembledWorld> {
    let m = &scene.manifest;
    // Shell from data (identical tessellation/colliders as v0.3 builder).
    let mut boxes = Vec::new();
    let mut statics = Vec::new();
    for b in &m.shell_boxes {
        let center = Vec3::from_array(b.center);
        let half = Vec3::from_array(b.half);
        boxes.push(BoxMesh { center, half, material: b.material, uv_scale: b.uv_scale, rot: glam::Quat::IDENTITY });
        statics.push((center, half));
    }
    // Assets: decode + tri-cap enforce.
    let mut assets: Vec<PropAsset> = Vec::new();
    let mut by_id: BTreeMap<String, usize> = BTreeMap::new();
    let mut tri_stats = Vec::new();
    let mut texture_sets = 0usize;
    let mut untextured_assets = 0usize;
    for entry in &m.assets {
        let path = scene.asset_paths.get(&entry.id)
            .ok_or_else(|| SceneError::BadValue(format!("no verified path for {}", entry.id)))?;
        let asset = if entry.kind == "textured_gltf" {
            let a = props::load_prop(&entry.id, path, entry.max_tris)
                .map_err(|e| SceneError::Parse(format!("{}: {e}", entry.id)))?;
            a
        } else {
            untextured_assets += 1;
            load_untextured_glb(&entry.id, path)?
        };
        let shipped = asset.mesh.indices.len() / 3;
        scene.check_tri_cap(&entry.id, shipped)?;
        tri_stats.push((entry.id.clone(), asset.mesh.original_tris, shipped));
        if asset.textures.normal.is_some() {
            texture_sets += 1;
        }
        by_id.insert(entry.id.clone(), assets.len());
        assets.push(asset);
    }
    // Placements + colliders from data.
    let mut placements = Vec::new();
    let mut colliders = Vec::new();
    for pl in &m.placements {
        let idx = *by_id.get(&pl.asset)
            .ok_or_else(|| SceneError::BadValue(format!("placement asset {}", pl.asset)))?;
        let p = placement_from_entry(&assets[idx], pl);
        if pl.collider != "none" {
            colliders.push((p.collider_center, p.collider_half));
        }
        placements.push(p);
    }
    let _ = Mat4::IDENTITY;
    Ok(AssembledWorld {
        boxes, statics, assets, placements, colliders,
        tri_stats, texture_sets, untextured_assets,
    })
}
