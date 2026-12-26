# BlackForge engine (VCN-native copy)

Source mirror of ~/sharpedge-blackforge/work (v0.4.0-candidate, sealed
lineage) committed 2026-12-26 so any VCN worker — local Android, GitHub
Actions ubuntu, future machines — can build it natively via
`cargo build --release` and render frame ranges concurrently
(--blackforge --start-frame N --max-frames M).

Canonical development tree remains ~/sharpedge-blackforge/work on the
command phone; this copy is the portable distribution. Keep them in
sync by re-copying src/ + Cargo.* when the engine changes.
