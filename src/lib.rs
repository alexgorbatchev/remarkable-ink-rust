//! High-level reMarkable native ink synthesis built on [`rmscene`].
#![doc = include_str!("../README.md")]

pub mod brush;
pub mod budget;
pub mod compose;
pub mod emitter;
pub mod fill;
pub mod geometry;
mod glyphs;
pub mod palette;
#[cfg(feature = "raster")]
pub mod raster;
pub mod scene;
pub mod swatch;

pub use brush::{
    BrushConfig, BrushTool, DynamicsCurve, JitterConfig, SynthesizedStroke, TaperEnvelope,
    ThicknessTier, quantize_direction, quantize_point, quantize_pressure, quantize_speed,
    quantize_width,
};
pub use budget::{
    BYTES_PER_POINT_V2, LAYER_OVERHEAD_BYTES, LayerReport, SCENE_HEADER_OVERHEAD_BYTES,
    STROKE_OVERHEAD_BYTES, SceneReport, StrokeBudget, apply_stroke_budget,
    decimate_synthesized_stroke, estimate_layer_bytes, estimate_scene_bytes, estimate_stroke_bytes,
    simplify_synthesized_stroke,
};
pub use compose::{
    MergeStrategy, extract_layers, extract_layers_from_rm, merge_rm_bytes,
    merge_rm_bytes_with_strategy, merge_scenes, merge_scenes_with_strategy, patch_rm_layer,
    patch_scene_layer,
};
pub use emitter::{DEFAULT_AUTHOR_UUID, END_MARKER, InkLayer, ROOT_GROUP_ID, SceneBuilder};
pub use fill::{
    FillPattern, GradientRamp, generate_contour_hatch, generate_cross_hatch, generate_fill_paths,
    generate_parallel_hatch, generate_shader_wash, generate_stipple,
};
pub use geometry::{
    CubicBezier, QuadraticBezier, SampledPoint, SeededRng, Transform2D, Vec2,
    perpendicular_distance, point_in_polygon, polygon_bounds, polygon_signed_area, polyline_length,
    resample_cubic_bezier, resample_polyline, resample_quadratic_bezier, sample_arc,
    sample_catmull_rom, sample_circle, sample_ellipse, sample_rect, simplify_indices_adaptive,
    simplify_indices_rdp, simplify_polyline_adaptive, simplify_polyline_rdp, validate_polygon,
};
pub use palette::{
    DevicePalette, EncodedColor, InkColor, NamedColor, RGBA_EXTENSION_TAG, Rgba,
    decode_rgba_extension, encode_rgba_extension,
};
#[cfg(feature = "raster")]
pub use raster::{
    FitMode, LAYER_LINEWORK, LAYER_SHADING, LAYER_WASHES, MappedBounds, PageMargins, TraceOptions,
    TracePreset, TraceResult, trace_dynamic_image, trace_image_bytes, trace_image_file,
};
pub use scene::{
    BrushRef, CompiledScene, CoordinateSpace, FillSpec, InkScene, SceneElement, SceneLayer,
    SymmetryRepeat,
};
pub use swatch::{
    CalibrationSwatch, generate_calibration_swatch, generate_calibration_swatch_bytes,
};

use serde::{Deserialize, Serialize};

/// Errors produced during ink synthesis and scene compilation.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Scene encoding or validation failed in `rmscene`.
    #[error("scene error: {0}")]
    Scene(#[from] rmscene::Error),
    /// Declarative scene JSON failed to parse or serialize.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// Caller supplied an invalid canvas, brush, or geometry parameter.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
    /// Scene element referenced a named brush not present in `InkScene::brushes`.
    #[error("unknown brush reference: {0}")]
    UnknownBrush(String),
    /// Requested layer name was not found in the declarative scene.
    #[error("layer not found: {0}")]
    LayerNotFound(String),
    /// Raster image decoding or processing failed.
    #[cfg(feature = "raster")]
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
}

/// Result alias for `remarkable-ink`.
pub type Result<T> = std::result::Result<T, Error>;

/// Target reMarkable tablet hardware profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CanvasProfile {
    /// reMarkable 1 / 2 (1404 x 1872 at 226 DPI, grayscale).
    Remarkable2,
    /// reMarkable Paper Pro (1620 x 2160 at 229 DPI, color).
    PaperPro,
    /// reMarkable Paper Pro Move (954 x 1696 at 264 DPI, color).
    PaperProMove,
}

/// Page orientation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Orientation {
    #[default]
    Portrait,
    Landscape,
}

impl Orientation {
    /// All supported page orientations.
    pub const ALL: &'static [Self] = &[Self::Portrait, Self::Landscape];
}

/// Hardware canvas geometry in reMarkable `.rm` native units.
///
/// In v6 `.rm` coordinates, `x = 0` is the horizontal center of the page
/// (`x` spans `[-width / 2, width / 2]`) and `y = 0` is the top edge
/// (`y` spans `[0, height]`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CanvasDimensions {
    pub width: f32,
    pub height: f32,
    pub dpi: f32,
}

impl CanvasDimensions {
    /// Minimum X coordinate on the page (`-width / 2`).
    pub fn min_x(self) -> f32 {
        -self.width / 2.0
    }

    /// Maximum X coordinate on the page (`width / 2`).
    pub fn max_x(self) -> f32 {
        self.width / 2.0
    }

    /// Converts top-left page coordinates `(0..=width, 0..=height)` into native `.rm` coordinates.
    pub fn top_left_to_native(self, x: f32, y: f32) -> Vec2 {
        Vec2::new(x - self.width / 2.0, y)
    }

    /// Converts native `.rm` coordinates into top-left page coordinates `(0..=width, 0..=height)`.
    pub fn native_to_top_left(self, point: Vec2) -> Vec2 {
        Vec2::new(point.x + self.width / 2.0, point.y)
    }

    /// Returns true if `point` lies within the page bounds `[-width/2, width/2] x [0, height]`.
    pub fn contains(self, point: Vec2) -> bool {
        point.is_finite()
            && point.x >= self.min_x()
            && point.x <= self.max_x()
            && point.y >= 0.0
            && point.y <= self.height
    }

    /// Clamps `point` to the page bounds `[-width/2, width/2] x [0, height]`.
    pub fn clamp(self, point: Vec2) -> Vec2 {
        Vec2::new(
            point.x.clamp(self.min_x(), self.max_x()),
            point.y.clamp(0.0, self.height),
        )
    }
}

impl CanvasProfile {
    /// All supported reMarkable hardware profiles.
    pub const ALL: &'static [Self] = &[Self::Remarkable2, Self::PaperPro, Self::PaperProMove];

    /// Returns whether this tablet hardware supports color ink and shaders.
    pub const fn supports_color(self) -> bool {
        match self {
            Self::Remarkable2 => false,
            Self::PaperPro | Self::PaperProMove => true,
        }
    }

    /// Returns native `.rm` canvas dimensions for the requested orientation.
    pub const fn dimensions(self, orientation: Orientation) -> CanvasDimensions {
        let (w, h, dpi) = match self {
            Self::Remarkable2 => (1404.0, 1872.0, 226.0),
            Self::PaperPro => (1620.0, 2160.0, 229.0),
            Self::PaperProMove => (954.0, 1696.0, 264.0),
        };
        match orientation {
            Orientation::Portrait => CanvasDimensions {
                width: w,
                height: h,
                dpi,
            },
            Orientation::Landscape => CanvasDimensions {
                width: h,
                height: w,
                dpi,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_dimensions_bounds_and_coordinate_transforms() {
        let portrait = CanvasProfile::Remarkable2.dimensions(Orientation::Portrait);
        assert_eq!(portrait.width, 1404.0);
        assert_eq!(portrait.height, 1872.0);
        assert_eq!(portrait.min_x(), -702.0);
        assert_eq!(portrait.max_x(), 702.0);
        assert!(!CanvasProfile::Remarkable2.supports_color());

        let native = portrait.top_left_to_native(0.0, 100.0);
        assert_eq!(native, Vec2::new(-702.0, 100.0));
        assert_eq!(portrait.native_to_top_left(native), Vec2::new(0.0, 100.0));
        assert!(portrait.contains(native));
        assert!(!portrait.contains(Vec2::new(900.0, 100.0)));
        assert_eq!(
            portrait.clamp(Vec2::new(900.0, -20.0)),
            Vec2::new(702.0, 0.0)
        );

        let landscape = CanvasProfile::PaperPro.dimensions(Orientation::Landscape);
        assert_eq!(landscape.width, 2160.0);
        assert_eq!(landscape.height, 1620.0);
        assert!(CanvasProfile::PaperPro.supports_color());

        let move_portrait = CanvasProfile::PaperProMove.dimensions(Orientation::Portrait);
        assert_eq!(move_portrait.width, 954.0);
        assert_eq!(move_portrait.height, 1696.0);
        assert!(CanvasProfile::PaperProMove.supports_color());
    }
}
