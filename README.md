# remarkable-ink

Pure-Rust reMarkable native ink synthesis library built on `rmscene`.

## Features

- Hardware canvas profiles (`Remarkable2`, `PaperPro`, `PaperProMove`) with native coordinate bounds and device-aware color palettes (grayscale mapping on reMarkable 2, native color pens plus full 24-bit BGRA encoding on opaque and translucent brushes on Paper Pro hardware).
- Procedural brush engine covering all ten native reMarkable tools with configurable base width, pressure/speed/tilt curves, taper envelopes, arc-length Bezier/polyline resampling, and deterministic seeded organic jitter.
- Compact declarative JSON/Rust scene compiler (`InkScene`) with named brush tables, ordered transformed layers, vector primitives (`polyline`, quadratic/cubic Bezier, Catmull-Rom `smooth-spline`, `arc`, `circle`, `ellipse`, `rect`, `polygon`), and nested symmetry/grid repeat groups.
- Procedural fill and shading generators for closed shapes (`parallel-hatch`, `cross-hatch`, `contour-hatch`, deterministic seeded `stipple`, and multi-pass `shader-wash` with gradient density ramps).
- Per-layer compilation, CRDT-preserving layer patching (`patch_rm_layer`), and multi-layer scene merging (`merge_rm_bytes`).
- Stroke-count, point-count, and byte-size budgeting (`StrokeBudget`, `SceneReport`) with reusable Douglas-Peucker and curvature-adaptive polyline simplification.
- Direct valid v6 `.rm` scene emission with authors, migration metadata, root group, named layers, and CRDT-linked strokes.
- Built-in hardware brush and palette calibration swatch generation (`generate_calibration_swatch`).
- Optional `raster` feature for image-to-ink decomposition.

## Usage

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

// Compile a declarative JSON scene with a stroke budget and patch a layer into an existing .rm file.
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

## License

MIT
