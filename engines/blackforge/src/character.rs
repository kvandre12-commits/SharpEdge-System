//! First-person character controller on Rapier's KinematicCharacterController.
//!
//! v0.1 failure mode (frozen evidence): a dynamic rigid body pushed by
//! scripted forces rode up the wall corner and settled wedged at y=2.61,
//! face past the wall plane. A swept kinematic capsule cannot tunnel and
//! reports `grounded` explicitly — landing/collision become measurable.

use glam::{Quat, Vec3};
use rapier3d::control::{CharacterLength, KinematicCharacterController};
use rapier3d::prelude::*;
use rapier3d::prelude::nalgebra::UnitQuaternion;

pub const DT: f32 = 1.0 / 60.0;
pub const CAPSULE_RADIUS: f32 = 0.35;
/// Cylinder-section half-height; total height = 2*hh + 2r = 1.8m.
pub const CAPSULE_HALF_HEIGHT: f32 = 0.55;
pub const EYE_HEIGHT: f32 = 1.62;
pub const WALK_SPEED: f32 = 4.5;
pub const SPRINT_SPEED: f32 = 7.5;
pub const GRAVITY: f32 = -22.0;
pub const JUMP_VELOCITY: f32 = 7.5;

#[derive(Default, Clone, Copy, Debug)]
pub struct InputState {
    pub forward: bool,
    pub back: bool,
    pub left: bool,
    pub right: bool,
    pub jump: bool,
    pub sprint: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct PlayerState {
    /// Capsule center.
    pub position: Vec3,
    /// Simulated velocity (gravity/jump on Y, input wish on XZ).
    pub velocity: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub grounded: bool,
}

impl PlayerState {
    pub fn new(position: Vec3) -> Self {
        Self { position, velocity: Vec3::ZERO, yaw: 0.0, pitch: 0.0, grounded: false }
    }
    /// Eye = feet + 1.62m; feet = center - (hh + r).
    pub fn eye(&self) -> Vec3 {
        self.position + Vec3::Y * (EYE_HEIGHT - (CAPSULE_HALF_HEIGHT + CAPSULE_RADIUS))
    }
    pub fn look_dir(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(-sy * cp, sp, -cy * cp).normalize()
    }
    pub fn rotation(&self) -> Quat {
        Quat::from_euler(glam::EulerRot::YXZ, self.yaw, self.pitch, 0.0)
    }
}

pub struct CharacterWorld {
    pub bodies: RigidBodySet,
    pub colliders: ColliderSet,
    pub broad_phase: BroadPhaseBvh,
    pub narrow_phase: NarrowPhase,
    pub pipeline: PhysicsPipeline,
    pub islands: IslandManager,
    pub impulse_joints: ImpulseJointSet,
    pub multibody_joints: MultibodyJointSet,
    pub ccd: CCDSolver,
    pub params: IntegrationParameters,
    pub controller: KinematicCharacterController,
    pub shape: Capsule,
    pub character_body: RigidBodyHandle,
}

/// Static colliders from (center, half-extents) boxes + one kinematic capsule.
pub fn build_world(statics: &[(Vec3, Vec3)]) -> CharacterWorld {
    let mut bodies = RigidBodySet::new();
    let mut colliders = ColliderSet::new();
    for (center, half) in statics {
        let rb = RigidBodyBuilder::fixed()
            .pose(Isometry::from_parts(
                Translation::new(center.x, center.y, center.z),
                UnitQuaternion::identity(),
            ))
            .build();
        let h = bodies.insert(rb);
        let c = ColliderBuilder::cuboid(half.x, half.y, half.z).friction(0.8).build();
        colliders.insert_with_parent(c, h, &mut bodies);
    }
    let character_body = bodies.insert(RigidBodyBuilder::kinematic_position_based().build());
    let mut controller = KinematicCharacterController::default();
    controller.offset = CharacterLength::Absolute(0.02);
    controller.slide = true;
    controller.snap_to_ground = Some(CharacterLength::Absolute(0.25));
    let mut params = IntegrationParameters::default();
    params.dt = DT;
    CharacterWorld {
        bodies,
        colliders,
        broad_phase: BroadPhaseBvh::new(),
        narrow_phase: NarrowPhase::new(),
        pipeline: PhysicsPipeline::new(),
        islands: IslandManager::new(),
        impulse_joints: ImpulseJointSet::new(),
        multibody_joints: MultibodyJointSet::new(),
        ccd: CCDSolver::new(),
        params,
        controller,
        shape: Capsule::new_y(CAPSULE_HALF_HEIGHT, CAPSULE_RADIUS),
        character_body,
    }
}

fn isometry_at(center: Vec3) -> Isometry<Real> {
    Isometry::from_parts(
        Translation::new(center.x, center.y, center.z),
        UnitQuaternion::identity(),
    )
}

/// One fixed step: wish velocity + gravity/jump, swept move, grounded flag.
/// Returns the number of shape-cast hits this step.
pub fn step_player(
    world: &mut CharacterWorld,
    state: &mut PlayerState,
    input: &InputState,
    dt: f32,
) -> usize {
    let (sy, cy) = state.yaw.sin_cos();
    let fwd = Vec3::new(-sy, 0.0, -cy);
    let right = Vec3::new(cy, 0.0, -sy);
    let mut wish = Vec3::ZERO;
    if input.forward { wish += fwd; }
    if input.back { wish -= fwd; }
    if input.right { wish += right; }
    if input.left { wish -= right; }
    let speed = if input.sprint { SPRINT_SPEED } else { WALK_SPEED };
    if wish.length_squared() > 0.0 {
        wish = wish.normalize() * speed;
    }
    state.velocity.x = wish.x;
    state.velocity.z = wish.z;
    if state.grounded {
        state.velocity.y = 0.0;
        if input.jump {
            state.velocity.y = JUMP_VELOCITY;
            state.grounded = false;
        }
    } else {
        state.velocity.y = (state.velocity.y + GRAVITY * dt).max(-40.0);
    }

    // Advance the world one fixed step so BVH/narrow-phase see current
    // collider poses (statics never move, but the BVH needs its update pass).
    let gravity = Vector::y() * -9.81;
    world.pipeline.step(
        &gravity,
        &world.params,
        &mut world.islands,
        &mut world.broad_phase,
        &mut world.narrow_phase,
        &mut world.bodies,
        &mut world.colliders,
        &mut world.impulse_joints,
        &mut world.multibody_joints,
        &mut world.ccd,
        &(),
        &(),
    );
    let desired = state.velocity * dt;
    let pos = isometry_at(state.position);
    let filter = QueryFilter::default().exclude_rigid_body(world.character_body);
    let queries = world
        .broad_phase
        .as_query_pipeline(world.narrow_phase.query_dispatcher(), &world.bodies, &world.colliders, filter);
    let mut hits = 0usize;
    let movement = world.controller.move_shape(
        dt,
        &queries,
        &world.shape,
        &pos,
        Vector::new(desired.x, desired.y, desired.z),
        |_| hits += 1,
    );
    let t = movement.translation;
    state.position = Vec3::new(
        pos.translation.x + t.x,
        pos.translation.y + t.y,
        pos.translation.z + t.z,
    );
    state.grounded = movement.grounded;
    if state.grounded && state.velocity.y < 0.0 {
        state.velocity.y = 0.0;
    }
    if let Some(rb) = world.bodies.get_mut(world.character_body) {
        rb.set_next_kinematic_translation(Vector::new(
            state.position.x,
            state.position.y,
            state.position.z,
        ));
    }
    hits
}
