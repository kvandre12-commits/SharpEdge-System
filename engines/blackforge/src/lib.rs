//! SharpEdge Engine v0.4-candidate — governed asset ingestion.
//!
//! v0.4 change (boss directive): the world is DATA. `assets/scene.json`
//! (schema `sharpedge-scene/v1`) drives shell boxes, asset pins,
//! placements, colliders, lights, and cameras. `scene_manifest` is the
//! governed ingestion boundary (containment + hash pins + size/tri caps);
//! `scene_load` assembles verified assets into render/physics inputs.
//! v0.3.1's hardcoded builders (warehouse.rs build_warehouse, layout.rs)
//! are superseded — see their modules (kept only for tessellation/debug
//! parity until cutover is verified).
//!
//! Stack (unchanged): Rapier3D kinematic character controller, wgpu
//! renderer (PBR-ish GGX + directional shadow + hemisphere ambient +
//! point lights + 4x MSAA), glTF/GLB import via the `gltf` crate.
//! Bevy ECS stays dropped (YAGNI: single-player + static world).

pub mod atlas;
pub mod benchmark;
pub mod blackforge;
pub mod certify;
pub mod character;
pub mod forge_camera;
pub mod forge_world;
pub mod hierarchy;
pub mod glb_demo;
pub mod gltf_load;
pub mod gpu_probe;
pub mod interactive;
pub mod layout;
pub mod legacy;
pub mod materials_forge;
pub mod post_hdr;
pub mod props;
pub mod render;
pub mod render_hdr;
pub mod render_draw;
pub mod scene;
pub mod scene_load;
pub mod scene_manifest;
pub mod shaders;
pub mod shaders_hdr;
pub mod titan;
pub mod titan_camera;
pub mod warehouse;
