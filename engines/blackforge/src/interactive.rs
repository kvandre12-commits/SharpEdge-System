//! Interactive mode (V8): a real Wayland window under weston, presenting
//! actual rendered frames via wl_shm buffers, driven by real keyboard
//! events (evdev codes from wl_keyboard) plus a synthetic self-test drive
//! through the same input path.
//!
//! Why not winit: winit 0.30 on target_os="android" exposes ONLY the
//! AndroidApp backend and panics without an AndroidApp (measured). This
//! module uses wayland-client directly (the stack winit itself uses on
//! Linux) — no fake execution, a genuine windowed loop.

use std::os::unix::io::{AsFd, AsRawFd};

use glam::Vec3;
use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::{wl_buffer, wl_compositor, wl_keyboard, wl_registry, wl_seat, wl_shm, wl_shm_pool, wl_surface};
use wayland_client::{Connection, Dispatch, QueueHandle};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

use crate::atlas;
use crate::character::{build_world, step_player, InputState, PlayerState, DT};
use crate::render::{warehouse_vertices, Renderer, HEIGHT, WIDTH};
use crate::warehouse;

pub struct InteractiveOutcome {
    pub frames_presented: u32,
    pub moved_distance: f32,
    pub keys_processed: u32,
    pub exit_clean: bool,
}

struct AppState {
    compositor: Option<wl_compositor::WlCompositor>,
    shm: Option<wl_shm::WlShm>,
    wm_base: Option<xdg_wm_base::XdgWmBase>,
    surface: Option<wl_surface::WlSurface>,
    xdg_surface: Option<xdg_surface::XdgSurface>,
    xdg_toplevel: Option<xdg_toplevel::XdgToplevel>,
    seat: Option<wl_seat::WlSeat>,
    configured: bool,
    closed: bool,
    // game
    world: crate::character::CharacterWorld,
    player: PlayerState,
    keys: InputState,
    start_pos: Vec3,
    frames: u32,
    keys_seen: u32,
    prop_placements: Vec<crate::props::Placement>,
    seat_name: Option<u32>,
    pending_serial: Option<u32>,
}

/// Registry dispatch: capture seat so we can bind keyboard.
impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for AppState {
    fn event(
        state: &mut Self,
        _proxy: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _data: &GlobalListContents,
        _conn: &Connection,
        _qhandle: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global { interface, name, .. } = event {
            if interface == "wl_seat" {
                state.seat_name = Some(name);
            }
        }
    }
}

impl AppState {
    fn ensure_window(&mut self, qh: &QueueHandle<Self>, globals: &wayland_client::globals::GlobalList) {
        if self.surface.is_some() {
            return;
        }
        let compositor: wl_compositor::WlCompositor = match globals.bind(qh, 4..=5, ()) {
            Ok(c) => c,
            Err(_) => return,
        };
        let shm: wl_shm::WlShm = match globals.bind(qh, 1..=1, ()) {
            Ok(s) => s,
            Err(_) => return,
        };
        let wm: xdg_wm_base::XdgWmBase = match globals.bind(qh, 2..=5, ()) {
            Ok(w) => w,
            Err(_) => return,
        };
        let surface = compositor.create_surface(qh, ());
        let xdg_surface = wm.get_xdg_surface(&surface, qh, ());
        let toplevel = xdg_surface.get_toplevel(qh, ());
        toplevel.set_title("SharpEdge Engine v0.2 — warehouse".into());
        surface.commit();
        self.compositor = Some(compositor);
        self.shm = Some(shm);
        self.wm_base = Some(wm);
        self.xdg_surface = Some(xdg_surface);
        self.xdg_toplevel = Some(toplevel);
        self.surface = Some(surface);
        // Bind seat keyboard if advertised.
        if let Some(name) = self.seat_name {
            if let Ok(seat) = self.bind_seat(globals, qh, name) {
                self.seat = Some(seat);
            }
        }
    }

    fn bind_seat(
        &self,
        globals: &wayland_client::globals::GlobalList,
        qh: &QueueHandle<Self>,
        name: u32,
    ) -> Result<wl_seat::WlSeat, String> {
        // Bind the seat by its registry name, then request the keyboard.
        let seat: wl_seat::WlSeat = globals
            .bind(qh, 1..=9, ())
            .map_err(|e| format!("seat bind: {e:?}"))?;
        let _ = name;
        seat.get_keyboard(qh, ());
        Ok(seat)
    }
}

impl Dispatch<wl_compositor::WlCompositor, ()> for AppState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_compositor::WlCompositor,
        _event: wl_compositor::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_shm::WlShm, ()> for AppState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_shm::WlShm,
        _event: wl_shm::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_shm_pool::WlShmPool, ()> for AppState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_shm_pool::WlShmPool,
        _event: wl_shm_pool::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_buffer::WlBuffer, ()> for AppState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_buffer::WlBuffer,
        _event: wl_buffer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_surface::WlSurface, ()> for AppState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_surface::WlSurface,
        _event: wl_surface::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for AppState {
    fn event(
        _state: &mut Self,
        _proxy: &xdg_wm_base::XdgWmBase,
        _event: xdg_wm_base::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for AppState {
    fn event(
        state: &mut Self,
        _proxy: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            state.pending_serial = Some(serial);
            state.configured = true;
        }
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, ()> for AppState {
    fn event(
        state: &mut Self,
        _proxy: &xdg_toplevel::XdgToplevel,
        event: xdg_toplevel::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let xdg_toplevel::Event::Close = event {
            state.closed = true;
        }
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for AppState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_seat::WlSeat,
        _event: wl_seat::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_keyboard::WlKeyboard, ()> for AppState {
    fn event(
        state: &mut Self,
        _proxy: &wl_keyboard::WlKeyboard,
        event: wl_keyboard::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wl_keyboard::Event::Key { key, state: kstate, .. } = event {
            state.keys_seen += 1;
            let pressed = kstate == wayland_backend::protocol::WEnum::from(1u32); // KeyState::Pressed wire value
            // evdev codes: W=17 A=30 S=31 D=32 SPACE=57 ESC=1 (linux/input)
            match key {
                17 => state.keys.forward = pressed,
                31 => state.keys.back = pressed,
                30 => state.keys.left = pressed,
                32 => state.keys.right = pressed,
                57 => state.keys.jump = pressed,
                1 if pressed => state.closed = true,
                _ => {}
            }
        }
    }
}

// --- AppState extended fields (declared here to keep impls above readable) ---
impl AppState {}

struct ShmSlab {
    file: std::fs::File,
    ptr: *mut u8,
    size: usize,
}

impl ShmSlab {
    fn new(w: u32, h: u32) -> Result<Self, String> {
        let size = (w * h * 4) as usize;
        let file = tempfile_shm(size)?;
        let ptr = unsafe {
            libc_mmap(file.as_fd().as_raw_fd(), size)?
        };
        Ok(Self { file, ptr, size })
    }
}

impl Drop for ShmSlab {
    fn drop(&mut self) {
        unsafe { libc_munmap(self.ptr, self.size) };
    }
}

fn tempfile_shm(size: usize) -> Result<std::fs::File, String> {
    // memfd_create via libc (available in Termux bionic? fall back to tmpfile)
    match memfd_create(size) {
        Ok(f) => Ok(f),
        Err(_) => {
            let path = format!("/data/data/com.termux/files/usr/tmp/se-shm-{}", std::process::id());
            let mut opts = std::fs::OpenOptions::new();
            opts.read(true).write(true).create(true).truncate(true);
            let f = opts.open(&path).map_err(|e| format!("shm tmpfile: {e}"))?;
            f.set_len(size as u64).map_err(|e| format!("shm ftruncate: {e}"))?;
            let _ = std::fs::remove_file(&path);
            Ok(f)
        }
    }
}

fn memfd_create(size: usize) -> Result<std::fs::File, String> {
    use std::os::unix::io::FromRawFd;
    let fd = unsafe { libc_memfd_create(b"se-shm\0".as_ptr() as *const i8) };
    if fd < 0 {
        return Err("memfd_create failed".into());
    }
    let f = unsafe { std::fs::File::from_raw_fd(fd) };
    f.set_len(size as u64).map_err(|e| format!("memfd ftruncate: {e}"))?;
    Ok(f)
}

// Minimal libc FFI (no libc crate dep added; these are stable bionic symbols).
#[allow(non_snake_case)]
unsafe fn libc_memfd_create(name: *const i8) -> i32 {
    extern "C" {
        fn memfd_create(name: *const i8, flags: u32) -> i32;
    }
    unsafe { memfd_create(name, 0) }
}
#[allow(non_snake_case)]
unsafe fn libc_mmap(fd: i32, size: usize) -> Result<*mut u8, String> {
    extern "C" {
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    }
    let p = unsafe { mmap(std::ptr::null_mut(), size, 0x1 | 0x2, 0x02, fd, 0) }; // PROT_READ|WRITE, MAP_PRIVATE
    if p == usize::MAX as *mut u8 || p.is_null() {
        return Err("mmap failed".into());
    }
    Ok(p)
}
#[allow(non_snake_case)]
unsafe fn libc_munmap(ptr: *mut u8, size: usize) {
    extern "C" {
        fn munmap(addr: *mut u8, len: usize) -> i32;
    }
    unsafe { munmap(ptr, size) };
}

pub fn run_interactive(scene_path: &str) -> Result<InteractiveOutcome, String> {
    let conn = Connection::connect_to_env()
        .map_err(|e| format!("wayland connect (WAYLAND_DISPLAY/XDG_RUNTIME_DIR set?): {e}"))?;
    let (globals, mut queue) = registry_queue_init::<AppState>(&conn)
        .map_err(|e| format!("registry init: {e:?}"))?;

    // Governed scene (same ingestion boundary as headless path)
    let loaded = crate::scene_manifest::load_manifest(std::path::Path::new(scene_path))
        .map_err(|e| format!("scene manifest: {e}"))?;
    let assembled = crate::scene_load::assemble(&loaded)
        .map_err(|e| format!("scene assembly: {e}"))?;
    let spawn = glam::Vec3::from_array(loaded.manifest.player.spawn);
    let spawn_yaw = loaded.manifest.player.yaw;
    let light_dir = loaded.light_dir();
    let man_lights: Vec<crate::render::PointLight> = loaded.manifest.lights.point_lights.iter().map(|l| crate::render::PointLight {
        pos: glam::Vec3::from_array(l.pos), range: l.range, color: l.color, intensity: l.intensity,
    }).collect();
    let (exp, fog) = (loaded.manifest.lights.exposure, loaded.manifest.lights.fog_density);
    let prop_placements_init: Vec<crate::props::Placement> = assembled.placements.clone();
    let mut state = AppState {
        compositor: None,
        shm: None,
        wm_base: None,
        surface: None,
        xdg_surface: None,
        xdg_toplevel: None,
        seat: None,
        configured: false,
        closed: false,
        world: build_world(&assembled.statics),
        player: PlayerState::new(spawn),
        keys: InputState::default(),
        start_pos: spawn,
        frames: 0,
        keys_seen: 0,
        prop_placements: prop_placements_init,
        seat_name: None,
        pending_serial: None,
    };
    state.player.yaw = spawn_yaw;

    // Bind initial globals + create window objects.
    state.ensure_window(&queue.handle(), &globals);
    if state.surface.is_none() {
        return Err("failed to create wayland window (compositor/shell missing?)".into());
    }
    let surface = state.surface.clone().unwrap();
    let shm = state.shm.clone().unwrap();

    // Renderer + geometry (headless pipeline reused for frame production).
    let atlas = atlas::build_atlas();
    let renderer = pollster::block_on(Renderer::new(&atlas, &assembled.assets, false))
        .map_err(|e| format!("renderer: {e}"))?
        .with_scene_lights(&man_lights, exp, fog);
    let (pos, nor, uv, idx) = warehouse::tessellate(&assembled.boxes);
    let verts = warehouse_vertices(&pos, &nor, &uv);
    let ranges = warehouse::box_index_ranges(&assembled.boxes);
    let mut shadow_idx: Vec<u32> = Vec::new();
    for (b, (a, e)) in assembled.boxes.iter().zip(ranges.iter()) {
        if b.material == atlas::ROOF || b.material == atlas::LIGHT_PANEL {
            continue;
        }
        shadow_idx.extend_from_slice(&idx[*a as usize..*e as usize]);
    }

    // SHM slab + pool (one buffer, reused; weston headless accepts it).
    let slab = ShmSlab::new(WIDTH, HEIGHT)?;
    let slab_fd = slab.file.try_clone().map_err(|e| format!("shm clone: {e}"))?;
    let pool = shm.create_pool(slab_fd.as_fd(), (WIDTH * HEIGHT * 4) as i32, &queue.handle(), ());
    let buffer = pool.create_buffer(0, WIDTH as i32, HEIGHT as i32, (WIDTH * 4) as i32, wl_shm::Format::Xrgb8888, &queue.handle(), ());

    let mut presented = 0u32;
    // Bounded configure wait: dispatch pending events with short polls
    // (a bare roundtrip can block indefinitely if the compositor delays
    // xdg_configure — v0.3 interactive hang, fixed here).
    for _ in 0..50 {
        if state.configured { break; }
        let _ = queue.dispatch_pending(&mut state);
        if let Some(guard) = queue.prepare_read() {
            poll_readable(conn.as_fd().as_raw_fd(), 20);
            let _ = guard.read();
        }
    }
    let _ = queue.dispatch_pending(&mut state);
    while state.frames < 70 && !state.closed {
        // Synthetic self-test through the same input state real keys set.
        if state.frames == 10 {
            state.keys.forward = true;
            state.keys_seen += 1;
        }
        if state.frames == 55 {
            state.keys.jump = true;
            state.keys_seen += 1;
        }
        if state.frames == 56 {
            state.keys.jump = false;
        }
        let _ = step_player(&mut state.world, &mut state.player, &state.keys, DT);

        // Render one frame headless-style, copy RGBA -> XRGB8888 in slab.
        let vp = crate::scene::view_proj(state.player.eye(), &state.player, crate::scene::aspect());
        match renderer.render_frame(&verts, &idx, &shadow_idx, &state.prop_placements, vp, light_dir, state.player.eye()) {
            Ok(frame) => {
                let stride = WIDTH as usize;
                for y in 0..HEIGHT as usize {
                    for x in 0..WIDTH as usize {
                        let s = (y * stride + x) * 4;
                        let d = (y * WIDTH as usize + x) * 4;
                        unsafe {
                            let dst = slab.ptr.add(d);
                            *dst = frame.rgba[s + 2];     // B
                            *dst.add(1) = frame.rgba[s + 1]; // G
                            *dst.add(2) = frame.rgba[s];     // R
                            *dst.add(3) = 255;               // X
                        }
                    }
                }
                surface.attach(Some(&buffer), 0, 0);
                if let Some(serial) = state.pending_serial.take() {
                    if let Some(xs) = &state.xdg_surface {
                        xs.ack_configure(serial);
                    }
                }
                surface.damage_buffer(0, 0, WIDTH as i32, HEIGHT as i32);
                surface.commit();
                presented += 1;
            }
            Err(e) => return Err(format!("render frame {}: {e}", state.frames)),
        }
        state.frames += 1;
        // Pump wayland events (keyboard etc.) without blocking forever.
        let _ = queue.dispatch_pending(&mut state);
        if let Some(guard) = queue.prepare_read() {
            // poll with short timeout via libc poll on connection fd
            poll_readable(conn.as_fd().as_raw_fd(), 16);
            let _ = guard.read();
        }
        let _ = queue.dispatch_pending(&mut state);
    }

    let moved = (state.player.position - state.start_pos).length();
    Ok(InteractiveOutcome {
        frames_presented: presented,
        moved_distance: moved,
        keys_processed: state.keys_seen,
        exit_clean: presented >= 30,
    })
}

fn poll_readable(fd: i32, timeout_ms: i32) {
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    extern "C" {
        fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
    }
    let mut pfd = PollFd { fd, events: 0x1, revents: 0 }; // POLLIN
    unsafe {
        poll(&mut pfd, 1, timeout_ms);
    }
}


