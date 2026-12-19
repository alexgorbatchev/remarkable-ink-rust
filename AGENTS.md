---
created_on: 2026-12-18 12:00
last_modified: 2026-12-18 16:04
status: current
---

# remarkable-ink

Pure-Rust reMarkable native ink synthesis library producing valid v6 `.rm` scenes from declarative scenes, procedural brush dynamics, calibration swatches, and optional raster image decomposition.

## Commands

- Prepare dependencies: `just setup`
- Build: `just build`
- Test (default and `--all-features`, including doctests): `just test`
- Format: `just fmt` / `just fmt-check`
- Lint: `just lint`
- Coverage (>= 90% line coverage): `just coverage`
- Full read-only validation: `just check`
- Cleanup: `just clean`

## Contracts and boundaries

- Keep this crate pure Rust with `unsafe_code = "forbid"` and zero cloud, PDF, or async-runtime dependencies.
- Keep raster image-to-ink functionality behind the optional `raster` Cargo feature so vector-only consumers avoid image-processing dependencies.
- Emit only deterministic, valid v6 `.rm` scenes verified by round-tripping through `rmscene::parse`. Keep coordinate spaces, hardware profiles, and stroke-count budgets explicit and typed.
- Preserve empirically verified Paper Pro hardware semantics: `InkColor::Rgba` on color-profile opaque brushes emits `PenColor::Highlight` (`9`) plus `[0x84, 0x01, B, G, R, A]` with alpha clamped to `1..=254` (`SourceOver` compositing); `InkColor::Named` keeps native `PenColor` IDs with empty `extra_value_data`; `Remarkable2` stays strictly grayscale with empty `extra_value_data`. Keep `TracePreset::Painterly` on multi-scale opaque tapered brushwork (`SourceOver`) with Gallery 3 anti-lavender teal and highlight-pop calibration, rather than overlapping subtractive `Multiply` shader strokes. Clamp `sin(t * PI).max(0.0)` before fractional `powf` so endpoint taper math never emits `NaN` widths.
- Classify errors by typed variants; avoid `unwrap()`/`expect()` on caller inputs or runtime state.
- For executable behavior changes, add or update meaningful behavioral tests and apply the coverage scope and metrics in the `programming` skill.
- Never publish releases, tags, packages, or deployments without explicit authorization.
- Persist only standing project rules here; keep task progress and verification logs in `.tmp/`.
