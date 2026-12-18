# remarkable-ink

Pure-Rust reMarkable native ink synthesis library built on `rmscene`.

## Features

- Hardware canvas profiles (`Remarkable2`, `PaperPro`, `PaperProMove`) with native coordinate bounds.
- Declarative scene-to-`.rm` compilation with layered vector primitives, procedural fills, and brush pressure/tilt/taper dynamics.
- Built-in hardware brush and palette calibration swatch generation.
- Optional `raster` feature for image-to-ink decomposition into layered washes, directional hatching, and linework.

## Usage

```rust
use remarkable_ink::{CanvasProfile, Orientation};

let canvas = CanvasProfile::PaperPro.dimensions(Orientation::Portrait);
assert!(canvas.width > 0.0 && canvas.height > 0.0);
```

## License

MIT
