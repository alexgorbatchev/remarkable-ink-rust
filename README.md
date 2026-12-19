`remarkable-ink` is a pure-Rust native ink synthesis library that generates editable reMarkable v6 `.rm` artwork from procedural brush physics, declarative JSON scenes, hardware calibration swatches, and optional raster image decomposition.

| Painterly portrait ([source](examples/mona-lisa.jpg)) | Painterly landscape on Paper Pro | Declarative `InkScene` ([JSON](examples/celestial-astrolabe.json) · [generator](examples/celestial-astrolabe.ts)) | Paper Pro calibration swatch |
| :---: | :---: | :---: | :---: |
| ![Mona Lisa traced to 8,757 native .rm painterly strokes](docs/assets/mona-lisa.png) | ![Native .rm painterly landscape opened on reMarkable Paper Pro](docs/assets/painterly-paper-pro.jpg) | ![Celestial astrolabe and compass rose compiled from declarative InkScene JSON](docs/assets/celestial-astrolabe.png) | ![Hardware calibration swatch showing all 10 tools and device palettes](docs/assets/calibration-swatch-grid.png) |

# What It Does

- **Hardware-aware canvases and palettes:** Targets `Remarkable2` (`1404x1872@226`, grayscale), `PaperPro` (`1620x2160@229`, color), and `PaperProMove` (`954x1696@264`, color) in portrait or landscape, encoding full 24-bit Paper Pro BGRA color extensions on both opaque and translucent brushes while keeping `Remarkable2` strictly grayscale.
- **Full-tool brush physics:** Synthesizes deterministic v6 strokes across all ten native reMarkable tools (`fineliner`, `ballpoint`, `marker`, `pencil`, `mechanical-pencil`, `paintbrush`, `calligraphy`, `highlighter`, `shader`, `eraser`) with configurable width, pressure/speed/tilt curves, taper envelopes, arc-length Bezier/polyline resampling, and seeded organic jitter.
- **Declarative JSON scene compiler:** Compiles compact `InkScene` JSON documents with named brushes, layered vector primitives (`polyline`, quadratic/cubic Bezier, Catmull-Rom `smooth-spline`, `arc`, `circle`, `ellipse`, `rect`, `polygon`), nested symmetry/grid repeat groups, and five procedural fills (`parallel-hatch`, `cross-hatch`, `contour-hatch`, `stipple`, `shader-wash`).
- **CRDT-safe layer patching and budgeting:** Patches a single recompiled layer into an existing `.rm` file without touching sibling layers or unknown blocks, merges multi-layer scenes, and enforces stroke-count, point-count, and byte-size budgets via Douglas-Peucker and curvature-adaptive simplification.
- **Calibration swatches:** Generates complete per-device brush, pressure/tilt/jitter ramp, palette, and shader-overlap test pages.
- **Raster image-to-ink tracing (`raster` feature):** Decomposes PNG, JPEG, or WebP images into ordered `washes`, `shading`, and `linework` layers across `painterly`, `pencil-sketch`, `color-wash`, and `line-art` presets, with Gallery 3 reflective color calibration for opaque Paper Pro brushwork.

# How It Works

1. Choose a hardware `CanvasProfile` and `Orientation` (`PaperPro`, `PaperProMove`, or `Remarkable2`).
2. Synthesize strokes directly with `BrushConfig`, compile a declarative `InkScene` JSON document, generate a calibration swatch with `generate_calibration_swatch`, or trace a raster image with `trace_image_bytes` / `trace_dynamic_image`.
3. Optionally enforce a `StrokeBudget` or patch a single layer into an existing `.rm` payload with `patch_rm_layer`.
4. Write the returned valid v6 `.rm` bytes to disk or push them to a reMarkable notebook.

# How it Really Works

- All synthesis, compilation, layer patching, and raster tracing run synchronously and deterministically in memory with `unsafe_code = "forbid"` and zero network, PDF, or async-runtime dependencies. Identical inputs and seeds emit byte-identical `.rm` files.
- Native `.rm` coordinates place `x = 0` at the horizontal center of the page (`[-width / 2, width / 2]`) and `y = 0` at the top edge (`[0, height]`). Declarative scenes also accept `"coordinate_space": "top-left"`.
- On color profiles (`PaperPro`, `PaperProMove`), `InkColor::Rgba` on opaque brushes (`paintbrush`, `marker`, `calligraphy`, `pencil`, `mechanical-pencil`, `ballpoint`, `fineliner`) emits `PenColor::Highlight` (`9`) plus `[0x84, 0x01, B, G, R, A]` with alpha clamped to `1..=254`, which renders as opaque `SourceOver` full color on stock Paper Pro hardware. `InkColor::Named` emits native `PenColor` IDs with no extension bytes. `Remarkable2` always maps to native grayscale IDs with empty extension bytes.
- `TracePreset::Painterly` layers six coarse-to-fine opaque tapered `Paintbrush` passes guided by a smoothed structure tensor, boundary-clearance pinching, and spatially stratified fine-detail prioritization, followed by color-matched shadow reinforcement, dark-silhouette `Calligraphy` contours, and Gallery 3 anti-lavender teal / highlight-pop calibration. Budget simplification preserves width and pressure bellies on tapered strokes while collapsing uniform lines.
- Default builds exclude image-decoding dependencies; enable `features = ["raster"]` to include PNG, JPEG, and WebP tracing. Invalid configurations or malformed inputs return typed `Error` variants without panicking.

# Installation

Vector synthesis, declarative scenes, fills, layer patching, and calibration swatches (zero image-processing dependencies):

```sh
cargo add remarkable-ink --git https://github.com/alexgorbatchev/remarkable-ink-rust.git
```

With raster image-to-ink tracing enabled:

```sh
cargo add remarkable-ink --git https://github.com/alexgorbatchev/remarkable-ink-rust.git --features raster
```

# Quick Start

Compile a declarative JSON scene with procedural fills, enforce a stroke budget, and patch a layer into an existing `.rm` scene:

```rust
use remarkable_ink::{
    BrushConfig, BrushTool, CanvasProfile, InkColor, InkLayer, InkScene, NamedColor, Orientation,
    SceneBuilder, StrokeBudget, Vec2, generate_calibration_swatch, patch_rm_layer,
};

let canvas = CanvasProfile::PaperPro.dimensions(Orientation::Portrait);
assert!(canvas.width > 0.0 && canvas.height > 0.0);

let brush = BrushConfig::preset(BrushTool::Calligraphy)
    .color(InkColor::Named(NamedColor::Blue));
let stroke = brush
    .synthesize_polyline(
        CanvasProfile::PaperPro,
        &[Vec2::new(-180.0, 200.0), Vec2::new(180.0, 260.0)],
        0,
    )
    .expect("valid polyline");

let mut layer = InkLayer::new("Sketch");
layer.push_stroke(stroke);

let mut builder = SceneBuilder::new();
builder.add_layer(layer);
let rm_bytes = builder.to_rm_bytes().expect("valid v6 scene");
assert!(!rm_bytes.is_empty());

let scene = InkScene::from_json(r#"{
    "profile": "paper-pro",
    "brushes": { "ink": { "tool": "fineliner" } },
    "layers": [{
        "name": "Badge",
        "elements": [{
            "type": "circle",
            "center": [0, 400],
            "radius": 120,
            "brush": "ink",
            "fill": {
                "pattern": { "kind": "parallel-hatch", "angle_deg": 45, "spacing": 24 },
                "brush": "ink"
            }
        }]
    }]
}"#).expect("valid declarative scene");
let compiled = scene
    .compile_with_budget(&StrokeBudget::unlimited().max_strokes(32))
    .expect("compiled scene");
assert!(compiled.report.within_budget);

let badge_layer = scene.compile_layer("Badge").expect("compiled layer");
let patched = patch_rm_layer(&rm_bytes, badge_layer).expect("patched .rm");
assert!(!patched.is_empty());

let swatch = generate_calibration_swatch(CanvasProfile::PaperPro, Orientation::Portrait)
    .expect("calibration swatch");
assert!(swatch.stroke_count > 0);
```

# API

| Export | Feature | Description |
| :--- | :--- | :--- |
| `CanvasProfile`, `Orientation`, `CanvasDimensions` | Always | Hardware dimensions, centered/top-left coordinate conversion, and bounds clamping. |
| `BrushConfig`, `BrushTool`, `ThicknessTier`, `DynamicsCurve`, `TaperEnvelope`, `JitterConfig` | Always | Tool presets, pressure/speed/tilt curves, tapering, seeded jitter, and polyline/Bezier synthesis. |
| `DevicePalette`, `InkColor`, `NamedColor`, `Rgba`, `encode_rgba_extension`, `decode_rgba_extension` | Always | Device-aware color resolution and Paper Pro `[0x84, 0x01, B, G, R, A]` extension encoding. |
| `SceneBuilder`, `InkLayer`, `SynthesizedStroke` | Always | Deterministic v6 `.rm` scene construction with root group, named layers, and CRDT-linked strokes. |
| `InkScene`, `SceneLayer`, `SceneElement`, `SymmetryRepeat`, `FillPattern`, `GradientRamp` | Always | Declarative JSON scene compiler, vector primitives, symmetry groups, and five procedural fills. |
| `patch_rm_layer`, `merge_rm_bytes`, `extract_layers`, `MergeStrategy` | Always | CRDT-preserving single-layer patching and multi-scene merging. |
| `StrokeBudget`, `SceneReport`, `apply_stroke_budget`, `simplify_polyline_rdp`, `simplify_polyline_adaptive` | Always | Stroke, point, and byte budgeting with polyline simplification. |
| `generate_calibration_swatch`, `generate_calibration_swatch_bytes` | Always | Per-device brush, dynamics, palette, and shader-overlap calibration sheets. |
| `trace_image_bytes`, `trace_image_file`, `trace_dynamic_image`, `TraceOptions`, `TracePreset`, `TraceResult` | `raster` | Layered raster image-to-ink decomposition (`painterly`, `pencil-sketch`, `color-wash`, `line-art`). |

# License

[MIT](./LICENSE), copyright 2026 Alex Gorbatchev.
