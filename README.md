# remarkable-ink

Pure-Rust reMarkable native ink synthesis library built on `rmscene`.

## Features

- Hardware canvas profiles (`Remarkable2`, `PaperPro`, `PaperProMove`) with native coordinate bounds and device-aware color palettes (grayscale mapping on reMarkable 2, color pens and BGRA shader/highlighter extensions on Paper Pro hardware).
- Procedural brush engine covering all ten native reMarkable tools with configurable base width, pressure/speed/tilt curves, taper envelopes, arc-length Bezier/polyline resampling, and deterministic seeded organic jitter.
- Direct valid v6 `.rm` scene emission with authors, migration metadata, root group, named layers, and CRDT-linked strokes.
- Built-in hardware brush and palette calibration swatch generation (`generate_calibration_swatch`).
- Optional `raster` feature for image-to-ink decomposition.

## Usage

```rust
use remarkable_ink::{
    BrushConfig, BrushTool, CanvasProfile, InkColor, InkLayer, NamedColor, Orientation,
    SceneBuilder, Vec2, generate_calibration_swatch,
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

let swatch = generate_calibration_swatch(CanvasProfile::PaperPro, Orientation::Portrait)
    .expect("calibration swatch");
assert!(swatch.stroke_count > 0);
```

## License

MIT
