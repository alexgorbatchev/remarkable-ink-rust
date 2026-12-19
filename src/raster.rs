//! Optional raster image-to-ink decomposition pipeline (`feature = "raster"`).
//!
//! Decodes PNG, JPEG, or WebP images, frames them onto a target reMarkable canvas profile and
//! orientation, and decomposes them into ordered native ink layers:
//!
//! 1. `washes` — quantized base color or tonal washes rendered with translucent `Shader` or
//!    `Highlighter` strokes (`DevicePalette::resolve_color` emits Paper Pro BGRA extensions on
//!    color hardware and grayscale palette strokes on reMarkable 2).
//! 2. `shading` — luminance-driven directional and structure-aligned hatching / cross-hatching
//!    with deeper shadow passes and clean highlight exclusion.
//! 3. `linework` — Sobel edge extraction, non-maximum suppression, hysteresis thresholding,
//!    1-pixel centerline thinning, connected contour tracing, Douglas-Peucker / curvature-adaptive
//!    simplification, and curvature + edge-strength pressure modulation.
//!
//! # Example
//!
//! ```rust
//! use image::{DynamicImage, Rgba, RgbaImage};
//! use remarkable_ink::{
//!     CanvasProfile, FitMode, Orientation, StrokeBudget, TraceOptions, TracePreset,
//!     trace_dynamic_image,
//! };
//!
//! let mut img = RgbaImage::from_pixel(64, 64, Rgba([255, 255, 255, 255]));
//! for y in 16..48 {
//!     for x in 16..48 {
//!         img.put_pixel(x, y, Rgba([40, 110, 210, 255]));
//!     }
//! }
//! let options = TraceOptions::for_preset(CanvasProfile::PaperPro, TracePreset::ColorWash)
//!     .orientation(Orientation::Portrait)
//!     .fit_mode(FitMode::Contain)
//!     .budget(StrokeBudget::unlimited().max_strokes(250));
//!
//! let traced = trace_dynamic_image(&DynamicImage::ImageRgba8(img), &options)
//!     .expect("valid raster trace");
//! assert!(traced.report().within_budget);
//! assert!(rmscene::parse(traced.as_bytes()).is_ok());
//! ```

use crate::brush::{
    BrushConfig, BrushTool, DynamicsCurve, JitterConfig, SynthesizedStroke, TaperEnvelope,
    quantize_direction, quantize_pressure, quantize_speed, quantize_width,
};
use crate::budget::{SceneReport, StrokeBudget, apply_stroke_budget};
use crate::emitter::{DEFAULT_AUTHOR_UUID, InkLayer, SceneBuilder};
use crate::geometry::{
    SeededRng, Vec2, resample_polyline, simplify_polyline_adaptive, simplify_polyline_rdp,
};
use crate::palette::{DevicePalette, InkColor, NamedColor, Rgba};
use crate::scene::CompiledScene;
use crate::{CanvasDimensions, CanvasProfile, Error, Orientation, Result};
use image::{DynamicImage, GenericImageView, imageops::FilterType};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::f32::consts::{FRAC_PI_2, PI};
use std::path::Path;

/// Canonical layer name for base color and tonal washes.
pub const LAYER_WASHES: &str = "washes";
/// Canonical layer name for midtone and shadow hatching.
pub const LAYER_SHADING: &str = "shading";
/// Canonical layer name for crisp edge and contour linework.
pub const LAYER_LINEWORK: &str = "linework";

const DEFAULT_TRACE_SEED: u64 = 0x524D_5452_4143_4501;
const DEFAULT_MARGIN: f32 = 48.0;
const DEFAULT_MAX_WORKING_DIM: u32 = 480;
const MIN_WORKING_DIM: u32 = 16;
const MAX_WORKING_DIM: u32 = 2048;
const PAPER_RGB: [f32; 3] = [247.0, 245.0, 240.0];

/// High-level artistic decomposition preset for raster-to-ink tracing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TracePreset {
    /// Crisp edge and contour linework only.
    LineArt,
    /// Directional graphite hatching and cross-hatching with sketched contours.
    #[default]
    PencilSketch,
    /// Layered base washes, shadow hatching, and expressive variable-pressure brushwork.
    Painterly,
    /// Quantized translucent color or tonal washes paired with clean ink outlines.
    ColorWash,
}

impl TracePreset {
    /// All supported raster tracing presets.
    pub const ALL: &'static [Self] = &[
        Self::LineArt,
        Self::PencilSketch,
        Self::Painterly,
        Self::ColorWash,
    ];
}

/// Framing mode mapping a raster image into the printable canvas area.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FitMode {
    /// Preserve the entire source image inside the margin frame (letterbox/pillarbox).
    #[default]
    Contain,
    /// Fill the entire margin frame while preserving aspect ratio, center-cropping overflow.
    Cover,
}

impl FitMode {
    /// All supported image framing modes.
    pub const ALL: &'static [Self] = &[Self::Contain, Self::Cover];
}

/// Page margins in native `.rm` units reserved around the framed image.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PageMargins {
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub left: f32,
}

impl Default for PageMargins {
    fn default() -> Self {
        Self::uniform(DEFAULT_MARGIN)
    }
}

impl PageMargins {
    /// Equal margin on all four edges.
    pub const fn uniform(margin: f32) -> Self {
        Self {
            top: margin,
            right: margin,
            bottom: margin,
            left: margin,
        }
    }

    /// Symmetric horizontal (`left`/`right`) and vertical (`top`/`bottom`) margins.
    pub const fn symmetric(horizontal: f32, vertical: f32) -> Self {
        Self {
            top: vertical,
            right: horizontal,
            bottom: vertical,
            left: horizontal,
        }
    }

    /// Zero margins (full-bleed canvas).
    pub const fn none() -> Self {
        Self::uniform(0.0)
    }

    /// Validates that all margins are finite, non-negative, and leave positive printable area.
    pub fn validate(self, canvas: CanvasDimensions) -> Result<()> {
        if !self.top.is_finite()
            || !self.right.is_finite()
            || !self.bottom.is_finite()
            || !self.left.is_finite()
            || self.top < 0.0
            || self.right < 0.0
            || self.bottom < 0.0
            || self.left < 0.0
        {
            return Err(Error::InvalidParameter(
                "page margins must be finite and non-negative".into(),
            ));
        }
        if self.left + self.right >= canvas.width || self.top + self.bottom >= canvas.height {
            return Err(Error::InvalidParameter(format!(
                "page margins ({}, {}, {}, {}) leave no printable area on {}x{} canvas",
                self.top, self.right, self.bottom, self.left, canvas.width, canvas.height
            )));
        }
        Ok(())
    }
}

/// Mapped bounds of the traced raster image in native `.rm` canvas coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MappedBounds {
    /// Minimum X coordinate in native `.rm` space (`[-canvas.width/2, canvas.width/2]`).
    pub min_x: f32,
    /// Minimum Y coordinate in native `.rm` space (`[0, canvas.height]`).
    pub min_y: f32,
    /// Maximum X coordinate in native `.rm` space.
    pub max_x: f32,
    /// Maximum Y coordinate in native `.rm` space.
    pub max_y: f32,
    /// Width of the mapped image area in native `.rm` units.
    pub width: f32,
    /// Height of the mapped image area in native `.rm` units.
    pub height: f32,
}

impl MappedBounds {
    /// Returns true if `point` lies inside this mapped image rectangle (with epsilon tolerance).
    pub fn contains(self, point: Vec2) -> bool {
        point.is_finite()
            && point.x >= self.min_x - 1e-3
            && point.x <= self.max_x + 1e-3
            && point.y >= self.min_y - 1e-3
            && point.y <= self.max_y + 1e-3
    }

    fn clamp(self, point: Vec2) -> Vec2 {
        Vec2::new(
            point.x.clamp(self.min_x, self.max_x),
            point.y.clamp(self.min_y, self.max_y),
        )
    }
}

/// Complete typed configuration for raster image-to-ink decomposition.
///
/// Deserializing from JSON requires `profile`, initializes omitted fields from the selected
/// `preset` (defaulting to `pencil-sketch`), and applies any explicitly supplied overrides.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TraceOptions {
    /// Target reMarkable tablet hardware profile.
    pub profile: CanvasProfile,
    /// Target page orientation.
    pub orientation: Orientation,
    /// Artistic preset controlling default layer selection, brushes, and thresholds.
    pub preset: TracePreset,
    /// Image framing mode inside the printable margin region.
    pub fit_mode: FitMode,
    /// Page margins in native `.rm` units.
    pub margins: PageMargins,
    /// Maximum working image dimension (longest edge in pixels, `16..=2048`).
    pub max_working_dim: u32,
    /// Whether to generate the base `washes` layer.
    pub enable_washes: bool,
    /// Whether to generate the midtone/shadow `shading` layer.
    pub enable_shading: bool,
    /// Whether to generate the crisp edge `linework` layer.
    pub enable_linework: bool,
    /// Brush tool for base color/tone washes (`Shader` or `Highlighter`).
    pub wash_tool: BrushTool,
    /// Maximum quantized wash colors/tones (`1..=16`; clamped to 4 on grayscale profiles).
    pub wash_colors: usize,
    /// Spacing between wash passes in native `.rm` units.
    pub wash_spacing: f32,
    /// Number of wash passes (`1..=3`); multi-pass rotates subsequent passes.
    pub wash_passes: usize,
    /// Brush tool for tonal shading (`Pencil`, `MechanicalPencil`, `Fineliner`, etc.).
    pub shading_tool: BrushTool,
    /// Luminance cutoff in `(0.0, 1.0]` above which highlights are left unshaded.
    pub shading_highlight_cutoff: f32,
    /// Primary shading hatch spacing in native `.rm` units.
    pub shading_spacing: f32,
    /// Number of shadow hatching tiers (`1..=3`, deeper shadows add cross-hatching).
    pub shading_levels: usize,
    /// Align shading strokes with the local structure-tensor tangent field when true.
    pub structure_aligned_shading: bool,
    /// Brush tool for crisp contours (`Fineliner`, `Calligraphy`, `Paintbrush`, etc.).
    pub linework_tool: BrushTool,
    /// Optional explicit ink color for linework (`None` defaults to black ink).
    pub linework_color: Option<InkColor>,
    /// High Sobel edge magnitude threshold in `(0.0, 1.5]` for hysteresis edge detection.
    pub edge_threshold: f32,
    /// Linework simplification tolerance in native `.rm` units (`>= 0.0`).
    pub simplify_tolerance: f32,
    /// Curvature weighting for adaptive simplification (`0.0` = pure RDP, `0.0..=10.0`).
    pub curvature_weight: f32,
    /// Minimum traced contour length in working pixels (`>= 2`).
    pub min_contour_pixels: usize,
    /// Resource budget enforced on the final layered scene.
    pub budget: StrokeBudget,
    /// Deterministic PRNG seed for organic brush dynamics and hatching jitter.
    pub seed: u64,
    /// Optional custom 16-byte author UUID for the emitted v6 `.rm` scene.
    pub author_uuid: Option<[u8; 16]>,
}

#[derive(Deserialize)]
struct TraceOptionsInput {
    profile: CanvasProfile,
    #[serde(default)]
    orientation: Option<Orientation>,
    #[serde(default)]
    preset: Option<TracePreset>,
    #[serde(default)]
    fit_mode: Option<FitMode>,
    #[serde(default)]
    margins: Option<PageMargins>,
    #[serde(default)]
    max_working_dim: Option<u32>,
    #[serde(default)]
    enable_washes: Option<bool>,
    #[serde(default)]
    enable_shading: Option<bool>,
    #[serde(default)]
    enable_linework: Option<bool>,
    #[serde(default)]
    wash_tool: Option<BrushTool>,
    #[serde(default)]
    wash_colors: Option<usize>,
    #[serde(default)]
    wash_spacing: Option<f32>,
    #[serde(default)]
    wash_passes: Option<usize>,
    #[serde(default)]
    shading_tool: Option<BrushTool>,
    #[serde(default)]
    shading_highlight_cutoff: Option<f32>,
    #[serde(default)]
    shading_spacing: Option<f32>,
    #[serde(default)]
    shading_levels: Option<usize>,
    #[serde(default)]
    structure_aligned_shading: Option<bool>,
    #[serde(default)]
    linework_tool: Option<BrushTool>,
    #[serde(default)]
    linework_color: Option<Option<InkColor>>,
    #[serde(default)]
    edge_threshold: Option<f32>,
    #[serde(default)]
    simplify_tolerance: Option<f32>,
    #[serde(default)]
    curvature_weight: Option<f32>,
    #[serde(default)]
    min_contour_pixels: Option<usize>,
    #[serde(default)]
    budget: Option<StrokeBudget>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    author_uuid: Option<Option<[u8; 16]>>,
}

impl<'de> Deserialize<'de> for TraceOptions {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let input = TraceOptionsInput::deserialize(deserializer)?;
        let preset = input.preset.unwrap_or_default();
        let mut opts = Self::for_preset(input.profile, preset);
        if let Some(orientation) = input.orientation {
            opts.orientation = orientation;
        }
        if let Some(fit_mode) = input.fit_mode {
            opts.fit_mode = fit_mode;
        }
        if let Some(margins) = input.margins {
            opts.margins = margins;
        }
        if let Some(max_working_dim) = input.max_working_dim {
            opts.max_working_dim = max_working_dim;
        }
        if let Some(v) = input.enable_washes {
            opts.enable_washes = v;
        }
        if let Some(v) = input.enable_shading {
            opts.enable_shading = v;
        }
        if let Some(v) = input.enable_linework {
            opts.enable_linework = v;
        }
        if let Some(v) = input.wash_tool {
            opts.wash_tool = v;
        }
        if let Some(v) = input.wash_colors {
            opts.wash_colors = v;
        }
        if let Some(v) = input.wash_spacing {
            opts.wash_spacing = v;
        }
        if let Some(v) = input.wash_passes {
            opts.wash_passes = v;
        }
        if let Some(v) = input.shading_tool {
            opts.shading_tool = v;
        }
        if let Some(v) = input.shading_highlight_cutoff {
            opts.shading_highlight_cutoff = v;
        }
        if let Some(v) = input.shading_spacing {
            opts.shading_spacing = v;
        }
        if let Some(v) = input.shading_levels {
            opts.shading_levels = v;
        }
        if let Some(v) = input.structure_aligned_shading {
            opts.structure_aligned_shading = v;
        }
        if let Some(v) = input.linework_tool {
            opts.linework_tool = v;
        }
        if let Some(v) = input.linework_color {
            opts.linework_color = v;
        }
        if let Some(v) = input.edge_threshold {
            opts.edge_threshold = v;
        }
        if let Some(v) = input.simplify_tolerance {
            opts.simplify_tolerance = v;
        }
        if let Some(v) = input.curvature_weight {
            opts.curvature_weight = v;
        }
        if let Some(v) = input.min_contour_pixels {
            opts.min_contour_pixels = v;
        }
        if let Some(v) = input.budget {
            opts.budget = v;
        }
        if let Some(v) = input.seed {
            opts.seed = v;
        }
        if let Some(v) = input.author_uuid {
            opts.author_uuid = v;
        }
        Ok(opts)
    }
}

impl TraceOptions {
    /// Creates default tracing options (`TracePreset::PencilSketch`) for `profile`.
    pub fn new(profile: CanvasProfile) -> Self {
        Self::for_preset(profile, TracePreset::default())
    }

    /// Creates preset-calibrated tracing options for `profile` and `preset`.
    pub fn for_preset(profile: CanvasProfile, preset: TracePreset) -> Self {
        match preset {
            TracePreset::LineArt => Self {
                profile,
                orientation: Orientation::Portrait,
                preset,
                fit_mode: FitMode::Contain,
                margins: PageMargins::default(),
                max_working_dim: DEFAULT_MAX_WORKING_DIM,
                enable_washes: false,
                enable_shading: false,
                enable_linework: true,
                wash_tool: BrushTool::Shader,
                wash_colors: 6,
                wash_spacing: 18.0,
                wash_passes: 1,
                shading_tool: BrushTool::Pencil,
                shading_highlight_cutoff: 0.78,
                shading_spacing: 16.0,
                shading_levels: 2,
                structure_aligned_shading: true,
                linework_tool: BrushTool::Fineliner,
                linework_color: None,
                edge_threshold: 0.16,
                simplify_tolerance: 1.2,
                curvature_weight: 0.6,
                min_contour_pixels: 4,
                budget: StrokeBudget::unlimited()
                    .max_strokes(3_000)
                    .max_points(75_000)
                    .simplify_tolerance(0.8),
                seed: DEFAULT_TRACE_SEED,
                author_uuid: None,
            },
            TracePreset::PencilSketch => Self {
                profile,
                orientation: Orientation::Portrait,
                preset,
                fit_mode: FitMode::Contain,
                margins: PageMargins::default(),
                max_working_dim: DEFAULT_MAX_WORKING_DIM,
                enable_washes: false,
                enable_shading: true,
                enable_linework: true,
                wash_tool: BrushTool::Shader,
                wash_colors: 4,
                wash_spacing: 20.0,
                wash_passes: 1,
                shading_tool: BrushTool::Pencil,
                shading_highlight_cutoff: 0.84,
                shading_spacing: 14.0,
                shading_levels: 3,
                structure_aligned_shading: true,
                linework_tool: BrushTool::MechanicalPencil,
                linework_color: None,
                edge_threshold: 0.22,
                simplify_tolerance: 1.4,
                curvature_weight: 0.5,
                min_contour_pixels: 4,
                budget: StrokeBudget::unlimited()
                    .max_strokes(6_000)
                    .max_points(95_000)
                    .simplify_tolerance(0.8),
                seed: DEFAULT_TRACE_SEED,
                author_uuid: None,
            },
            TracePreset::Painterly => Self {
                profile,
                orientation: Orientation::Portrait,
                preset,
                fit_mode: FitMode::Contain,
                margins: PageMargins::default(),
                max_working_dim: 640,
                enable_washes: true,
                enable_shading: true,
                enable_linework: true,
                wash_tool: BrushTool::Paintbrush,
                wash_colors: 12,
                wash_spacing: 14.0,
                wash_passes: 3,
                shading_tool: BrushTool::Paintbrush,
                shading_highlight_cutoff: 0.24,
                shading_spacing: 16.0,
                shading_levels: 3,
                structure_aligned_shading: true,
                linework_tool: BrushTool::Calligraphy,
                linework_color: None,
                edge_threshold: 0.27,
                simplify_tolerance: 1.5,
                curvature_weight: 0.7,
                min_contour_pixels: 8,
                budget: StrokeBudget::unlimited()
                    .max_strokes(9_600)
                    .max_points(130_000)
                    .simplify_tolerance(0.85),
                seed: DEFAULT_TRACE_SEED,
                author_uuid: None,
            },
            TracePreset::ColorWash => Self {
                profile,
                orientation: Orientation::Portrait,
                preset,
                fit_mode: FitMode::Contain,
                margins: PageMargins::default(),
                max_working_dim: DEFAULT_MAX_WORKING_DIM,
                enable_washes: true,
                enable_shading: false,
                enable_linework: true,
                wash_tool: BrushTool::Shader,
                wash_colors: 12,
                wash_spacing: 14.0,
                wash_passes: 2,
                shading_tool: BrushTool::MechanicalPencil,
                shading_highlight_cutoff: 0.55,
                shading_spacing: 20.0,
                shading_levels: 1,
                structure_aligned_shading: true,
                linework_tool: BrushTool::Fineliner,
                linework_color: None,
                edge_threshold: 0.20,
                simplify_tolerance: 1.3,
                curvature_weight: 0.6,
                min_contour_pixels: 4,
                budget: StrokeBudget::unlimited()
                    .max_strokes(6_000)
                    .max_points(95_000)
                    .simplify_tolerance(0.8),
                seed: DEFAULT_TRACE_SEED,
                author_uuid: None,
            },
        }
    }

    /// Sets page orientation.
    pub fn orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Sets image framing mode (`Contain` or `Cover`).
    pub fn fit_mode(mut self, fit_mode: FitMode) -> Self {
        self.fit_mode = fit_mode;
        self
    }

    /// Sets uniform page margins on all four sides.
    pub fn margin(mut self, margin: f32) -> Self {
        self.margins = PageMargins::uniform(margin);
        self
    }

    /// Sets explicit per-edge page margins.
    pub fn margins(mut self, margins: PageMargins) -> Self {
        self.margins = margins;
        self
    }

    /// Sets the maximum working raster edge length in pixels (`16..=2048`).
    pub fn max_working_dim(mut self, dim: u32) -> Self {
        self.max_working_dim = dim;
        self
    }

    /// Toggles the `washes` layer.
    pub fn enable_washes(mut self, enabled: bool) -> Self {
        self.enable_washes = enabled;
        self
    }

    /// Toggles the `shading` layer.
    pub fn enable_shading(mut self, enabled: bool) -> Self {
        self.enable_shading = enabled;
        self
    }

    /// Toggles the `linework` layer.
    pub fn enable_linework(mut self, enabled: bool) -> Self {
        self.enable_linework = enabled;
        self
    }

    /// Sets the wash brush tool (`Shader` or `Highlighter`).
    pub fn wash_tool(mut self, tool: BrushTool) -> Self {
        self.wash_tool = tool;
        self
    }

    /// Sets the shading brush tool.
    pub fn shading_tool(mut self, tool: BrushTool) -> Self {
        self.shading_tool = tool;
        self
    }

    /// Sets the linework brush tool.
    pub fn linework_tool(mut self, tool: BrushTool) -> Self {
        self.linework_tool = tool;
        self
    }

    /// Sets an explicit stroke/point/byte budget.
    pub fn budget(mut self, budget: StrokeBudget) -> Self {
        self.budget = budget;
        self
    }

    /// Sets the deterministic RNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Sets a custom 16-byte author UUID for the emitted `.rm` scene.
    pub fn author_uuid(mut self, author_uuid: [u8; 16]) -> Self {
        self.author_uuid = Some(author_uuid);
        self
    }

    /// Validates all tracing options against the target canvas dimensions.
    pub fn validate(&self) -> Result<()> {
        let canvas = self.profile.dimensions(self.orientation);
        self.margins.validate(canvas)?;
        if !(MIN_WORKING_DIM..=MAX_WORKING_DIM).contains(&self.max_working_dim) {
            return Err(Error::InvalidParameter(format!(
                "max_working_dim must be within {MIN_WORKING_DIM}..={MAX_WORKING_DIM}, got {}",
                self.max_working_dim
            )));
        }
        if self.wash_tool.is_eraser()
            || self.shading_tool.is_eraser()
            || self.linework_tool.is_eraser()
        {
            return Err(Error::InvalidParameter(
                "raster tracing tools cannot be BrushTool::Eraser".into(),
            ));
        }
        if !(1..=16).contains(&self.wash_colors) {
            return Err(Error::InvalidParameter(format!(
                "wash_colors must be within 1..=16, got {}",
                self.wash_colors
            )));
        }
        if !self.wash_spacing.is_finite() || self.wash_spacing <= 0.0 {
            return Err(Error::InvalidParameter(format!(
                "wash_spacing must be finite and positive, got {}",
                self.wash_spacing
            )));
        }
        if !(1..=3).contains(&self.wash_passes) {
            return Err(Error::InvalidParameter(format!(
                "wash_passes must be within 1..=3, got {}",
                self.wash_passes
            )));
        }
        if !self.shading_highlight_cutoff.is_finite()
            || self.shading_highlight_cutoff <= 0.0
            || self.shading_highlight_cutoff > 1.0
        {
            return Err(Error::InvalidParameter(format!(
                "shading_highlight_cutoff must be within (0.0, 1.0], got {}",
                self.shading_highlight_cutoff
            )));
        }
        if !self.shading_spacing.is_finite() || self.shading_spacing <= 0.0 {
            return Err(Error::InvalidParameter(format!(
                "shading_spacing must be finite and positive, got {}",
                self.shading_spacing
            )));
        }
        if !(1..=3).contains(&self.shading_levels) {
            return Err(Error::InvalidParameter(format!(
                "shading_levels must be within 1..=3, got {}",
                self.shading_levels
            )));
        }
        if !self.edge_threshold.is_finite()
            || self.edge_threshold <= 0.0
            || self.edge_threshold > 1.5
        {
            return Err(Error::InvalidParameter(format!(
                "edge_threshold must be within (0.0, 1.5], got {}",
                self.edge_threshold
            )));
        }
        if !self.simplify_tolerance.is_finite() || self.simplify_tolerance < 0.0 {
            return Err(Error::InvalidParameter(format!(
                "simplify_tolerance must be finite and non-negative, got {}",
                self.simplify_tolerance
            )));
        }
        if !self.curvature_weight.is_finite() || !(0.0..=10.0).contains(&self.curvature_weight) {
            return Err(Error::InvalidParameter(format!(
                "curvature_weight must be within 0.0..=10.0, got {}",
                self.curvature_weight
            )));
        }
        if self.min_contour_pixels < 2 {
            return Err(Error::InvalidParameter(format!(
                "min_contour_pixels must be at least 2, got {}",
                self.min_contour_pixels
            )));
        }
        self.budget.validate()?;
        Ok(())
    }
}

/// Output of raster image-to-ink decomposition.
#[derive(Clone, Debug, PartialEq)]
pub struct TraceResult {
    /// Compiled v6 scene, ordered layers, `.rm` binary payload, and budgeting diagnostics.
    pub compiled: CompiledScene,
    /// Original decoded source image dimensions `(width, height)` in pixels.
    pub source_dimensions: (u32, u32),
    /// Working raster dimensions `(width, height)` in pixels after framing crop and scaling.
    pub working_dimensions: (u32, u32),
    /// Mapped image rectangle on the target canvas in native `.rm` coordinates.
    pub mapped_bounds: MappedBounds,
}

impl TraceResult {
    /// Borrows the encoded v6 `.rm` bytes.
    pub fn as_bytes(&self) -> &[u8] {
        self.compiled.as_bytes()
    }

    /// Consumes this result and returns its v6 `.rm` bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.compiled.into_bytes()
    }

    /// Returns the compilation and stroke-budget report.
    pub fn report(&self) -> &SceneReport {
        &self.compiled.report
    }

    /// Returns the ordered compiled ink layers.
    pub fn layers(&self) -> &[InkLayer] {
        &self.compiled.layers
    }

    /// Returns the constructed valid v6 [`rmscene::Scene`].
    pub fn scene(&self) -> &rmscene::Scene {
        &self.compiled.scene
    }
}

/// Decodes PNG, JPEG, or WebP bytes and traces them into layered native reMarkable ink.
pub fn trace_image_bytes(bytes: &[u8], options: &TraceOptions) -> Result<TraceResult> {
    options.validate()?;
    let decoded = image::load_from_memory(bytes)?;
    trace_dynamic_image(&decoded, options)
}

/// Loads a PNG, JPEG, or WebP file from disk and traces it into layered native reMarkable ink.
pub fn trace_image_file(path: impl AsRef<Path>, options: &TraceOptions) -> Result<TraceResult> {
    options.validate()?;
    let decoded = image::open(path.as_ref())?;
    trace_dynamic_image(&decoded, options)
}

/// Traces an already-decoded [`image::DynamicImage`] into layered native reMarkable ink.
pub fn trace_dynamic_image(image: &DynamicImage, options: &TraceOptions) -> Result<TraceResult> {
    options.validate()?;
    let (src_w, src_h) = image.dimensions();
    if src_w == 0 || src_h == 0 {
        return Err(Error::InvalidParameter(format!(
            "source image dimensions must be positive, got {src_w}x{src_h}"
        )));
    }

    let canvas = options.profile.dimensions(options.orientation);
    let framing = compute_framing(src_w, src_h, canvas, options.margins, options.fit_mode);
    let working = build_working_image(image, &framing, options.max_working_dim);
    let fields = compute_fields(&working);
    let mut sim_canvas = SimCanvas::new(working.width, working.height);

    let total_budget = options.budget.max_strokes.unwrap_or(10_000);
    let opaque_wash_mode = options.enable_washes && !options.wash_tool.is_translucent();
    let wash_budget = match (
        opaque_wash_mode,
        options.enable_shading,
        options.enable_linework,
    ) {
        (true, true, true) => ((total_budget as f32) * 0.82).round().max(16.0) as usize,
        (true, false, true) => ((total_budget as f32) * 0.88).round().max(16.0) as usize,
        (true, true, false) => ((total_budget as f32) * 0.90).round().max(16.0) as usize,
        (false, true, true) => ((total_budget as f32) * 0.70).round().max(16.0) as usize,
        (false, false, true) => ((total_budget as f32) * 0.82).round().max(16.0) as usize,
        (false, true, false) => ((total_budget as f32) * 0.78).round().max(16.0) as usize,
        (_, false, false) => total_budget,
    };
    let shading_budget = match (
        opaque_wash_mode,
        options.enable_washes,
        options.enable_linework,
    ) {
        (true, true, true) => ((total_budget as f32) * 0.08).round().max(16.0) as usize,
        (true, true, false) => ((total_budget as f32) * 0.10).round().max(16.0) as usize,
        (false, true, true) => ((total_budget as f32) * 0.20).round().max(16.0) as usize,
        (_, false, true) => ((total_budget as f32) * 0.74).round().max(16.0) as usize,
        (false, true, false) => ((total_budget as f32) * 0.22).round().max(16.0) as usize,
        (_, false, false) => total_budget,
    };
    let linework_budget = match (
        opaque_wash_mode,
        options.enable_washes,
        options.enable_shading,
    ) {
        (_, false, false) => total_budget,
        (true, _, _) => ((total_budget as f32) * 0.10).round().max(16.0) as usize,
        (false, _, _) => ((total_budget as f32) * 0.14).round().max(16.0) as usize,
    };

    let mut layers = Vec::new();
    let mut stroke_salt: u64 = 0;

    if options.enable_washes {
        let mut wash_layer = InkLayer::new(LAYER_WASHES);
        let strokes = generate_washes(
            &working,
            &framing,
            canvas,
            options,
            &mut sim_canvas,
            wash_budget,
            &mut stroke_salt,
        )?;
        wash_layer.extend_strokes(strokes);
        layers.push(wash_layer);
    }

    if options.enable_shading {
        let mut shading_layer = InkLayer::new(LAYER_SHADING);
        let strokes = generate_shading(
            &working,
            &fields,
            &framing,
            canvas,
            options,
            &mut sim_canvas,
            shading_budget,
            &mut stroke_salt,
        )?;
        shading_layer.extend_strokes(strokes);
        layers.push(shading_layer);
    }

    if options.enable_linework {
        let mut linework_layer = InkLayer::new(LAYER_LINEWORK);
        let strokes = generate_linework(
            &working,
            &fields,
            &framing,
            canvas,
            options,
            &mut sim_canvas,
            linework_budget,
            &mut stroke_salt,
        )?;
        linework_layer.extend_strokes(strokes);
        layers.push(linework_layer);
    }

    let mut report = apply_stroke_budget(
        &mut layers,
        &options.budget,
        options.profile,
        options.orientation,
    )?;

    let mut builder =
        SceneBuilder::new().with_author_uuid(options.author_uuid.unwrap_or(DEFAULT_AUTHOR_UUID));
    for layer in &layers {
        builder.add_layer(layer.clone());
    }

    let scene = builder.build_scene()?;
    let rm_bytes = scene.to_bytes()?;
    report.actual_bytes = Some(rm_bytes.len());
    if let Some(max_bytes) = options.budget.max_bytes
        && rm_bytes.len() > max_bytes
    {
        report.within_budget = false;
    }

    Ok(TraceResult {
        compiled: CompiledScene {
            layers,
            scene,
            rm_bytes,
            report,
        },
        source_dimensions: (src_w, src_h),
        working_dimensions: (working.width as u32, working.height as u32),
        mapped_bounds: framing.bounds,
    })
}

struct Framing {
    crop_x: u32,
    crop_y: u32,
    crop_w: u32,
    crop_h: u32,
    draw_x: f32,
    draw_y: f32,
    draw_w: f32,
    draw_h: f32,
    bounds: MappedBounds,
}

impl Framing {
    /// Converts continuous working pixel coordinates `[0..work_w] x [0..work_h]` to native `.rm` space.
    fn work_to_native(
        &self,
        fx: f32,
        fy: f32,
        work_w: usize,
        work_h: usize,
        canvas: CanvasDimensions,
    ) -> Vec2 {
        let u = (fx / work_w.max(1) as f32).clamp(0.0, 1.0);
        let v = (fy / work_h.max(1) as f32).clamp(0.0, 1.0);
        let top_left_x = self.draw_x + u * self.draw_w;
        let top_left_y = self.draw_y + v * self.draw_h;
        self.bounds
            .clamp(canvas.top_left_to_native(top_left_x, top_left_y))
    }

    /// Converts a native `.rm` coordinate back into continuous working pixel coordinates.
    fn native_to_work(&self, pt: Vec2, work_w: usize, work_h: usize) -> Option<(f32, f32)> {
        if !self.bounds.contains(pt) {
            return None;
        }
        let u = ((pt.x - self.bounds.min_x) / self.bounds.width.max(1e-5)).clamp(0.0, 1.0);
        let v = ((pt.y - self.bounds.min_y) / self.bounds.height.max(1e-5)).clamp(0.0, 1.0);
        let fx = (u * work_w as f32).clamp(0.0, (work_w.saturating_sub(1)) as f32);
        let fy = (v * work_h as f32).clamp(0.0, (work_h.saturating_sub(1)) as f32);
        Some((fx, fy))
    }
}

fn compute_framing(
    src_w: u32,
    src_h: u32,
    canvas: CanvasDimensions,
    margins: PageMargins,
    fit_mode: FitMode,
) -> Framing {
    let frame_x = margins.left;
    let frame_y = margins.top;
    let frame_w = canvas.width - margins.left - margins.right;
    let frame_h = canvas.height - margins.top - margins.bottom;

    let sw = src_w as f32;
    let sh = src_h as f32;

    let (crop_x, crop_y, crop_w, crop_h, draw_x, draw_y, draw_w, draw_h) = match fit_mode {
        FitMode::Contain => {
            let scale = (frame_w / sw).min(frame_h / sh);
            let dw = (sw * scale).min(frame_w);
            let dh = (sh * scale).min(frame_h);
            let dx = frame_x + (frame_w - dw) * 0.5;
            let dy = frame_y + (frame_h - dh) * 0.5;
            (0, 0, src_w, src_h, dx, dy, dw, dh)
        }
        FitMode::Cover => {
            let scale = (frame_w / sw).max(frame_h / sh);
            let cw = ((frame_w / scale).round() as u32).clamp(1, src_w);
            let ch = ((frame_h / scale).round() as u32).clamp(1, src_h);
            let cx = (src_w - cw) / 2;
            let cy = (src_h - ch) / 2;
            (cx, cy, cw, ch, frame_x, frame_y, frame_w, frame_h)
        }
    };

    let top_left = canvas.top_left_to_native(draw_x, draw_y);
    let bottom_right = canvas.top_left_to_native(draw_x + draw_w, draw_y + draw_h);
    let bounds = MappedBounds {
        min_x: top_left.x,
        min_y: top_left.y,
        max_x: bottom_right.x,
        max_y: bottom_right.y,
        width: draw_w,
        height: draw_h,
    };

    Framing {
        crop_x,
        crop_y,
        crop_w,
        crop_h,
        draw_x,
        draw_y,
        draw_w,
        draw_h,
        bounds,
    }
}

struct WorkingImage {
    width: usize,
    height: usize,
    rgb: Vec<[u8; 3]>,
    lum: Vec<f32>,
    smooth_lum: Vec<f32>,
}

fn build_working_image(
    image: &DynamicImage,
    framing: &Framing,
    max_working_dim: u32,
) -> WorkingImage {
    let cropped = if framing.crop_x == 0
        && framing.crop_y == 0
        && framing.crop_w == image.width()
        && framing.crop_h == image.height()
    {
        None
    } else {
        Some(image.crop_imm(
            framing.crop_x,
            framing.crop_y,
            framing.crop_w,
            framing.crop_h,
        ))
    };
    let source = cropped.as_ref().unwrap_or(image);
    let (cw, ch) = source.dimensions();

    let longest = cw.max(ch);
    let resized = if longest > max_working_dim {
        let scale = max_working_dim as f32 / longest as f32;
        let nw = ((cw as f32 * scale).round() as u32).max(1);
        let nh = ((ch as f32 * scale).round() as u32).max(1);
        Some(source.resize_exact(nw, nh, FilterType::Triangle))
    } else {
        None
    };

    let rgba = resized.as_ref().unwrap_or(source).to_rgba8();
    let width = rgba.width() as usize;
    let height = rgba.height() as usize;
    let mut rgb = Vec::with_capacity(width * height);
    let mut lum = Vec::with_capacity(width * height);

    // Composite alpha over white reMarkable paper so transparent regions stay clean paper.
    for px in rgba.pixels() {
        let a = u16::from(px[3]);
        let inv_a = 255 - a;
        let r = ((u16::from(px[0]) * a + 255 * inv_a + 127) / 255) as u8;
        let g = ((u16::from(px[1]) * a + 255 * inv_a + 127) / 255) as u8;
        let b = ((u16::from(px[2]) * a + 255 * inv_a + 127) / 255) as u8;
        rgb.push([r, g, b]);
        lum.push(Rgba::rgb(r, g, b).luminance());
    }

    let smooth_lum = separable_blur_3x3(&lum, width, height);

    WorkingImage {
        width,
        height,
        rgb,
        lum,
        smooth_lum,
    }
}

fn separable_blur_3x3(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    if w < 3 || h < 3 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0_f32; w * h];
    for y in 0..h {
        let row = y * w;
        tmp[row] = src[row];
        tmp[row + w - 1] = src[row + w - 1];
        for x in 1..(w - 1) {
            tmp[row + x] = (src[row + x - 1] + 2.0 * src[row + x] + src[row + x + 1]) * 0.25;
        }
    }
    let mut out = vec![0.0_f32; w * h];
    out[..w].copy_from_slice(&tmp[..w]);
    out[(h - 1) * w..].copy_from_slice(&tmp[(h - 1) * w..]);
    for y in 1..(h - 1) {
        let row = y * w;
        for x in 0..w {
            out[row + x] =
                (tmp[(y - 1) * w + x] + 2.0 * tmp[row + x] + tmp[(y + 1) * w + x]) * 0.25;
        }
    }
    out
}

fn sample_bilinear(field: &[f32], w: usize, h: usize, fx: f32, fy: f32) -> f32 {
    if w == 0 || h == 0 {
        return 0.0;
    }
    let x = fx.clamp(0.0, (w - 1) as f32);
    let y = fy.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = x - x0 as f32;
    let ty = y - y0 as f32;

    let v00 = field[y0 * w + x0];
    let v10 = field[y0 * w + x1];
    let v01 = field[y1 * w + x0];
    let v11 = field[y1 * w + x1];
    let top = v00 + (v10 - v00) * tx;
    let bot = v01 + (v11 - v01) * tx;
    top + (bot - top) * ty
}

struct ImageFields {
    gx: Vec<f32>,
    gy: Vec<f32>,
    mag: Vec<f32>,
}

fn compute_fields(img: &WorkingImage) -> ImageFields {
    let w = img.width;
    let h = img.height;
    let n = w * h;
    let mut gx = vec![0.0_f32; n];
    let mut gy = vec![0.0_f32; n];
    let mut mag = vec![0.0_f32; n];

    if w >= 3 && h >= 3 {
        let r_chan: Vec<f32> = img.rgb.iter().map(|c| f32::from(c[0]) / 255.0).collect();
        let g_chan: Vec<f32> = img.rgb.iter().map(|c| f32::from(c[1]) / 255.0).collect();
        let b_chan: Vec<f32> = img.rgb.iter().map(|c| f32::from(c[2]) / 255.0).collect();
        let sr = separable_blur_3x3(&r_chan, w, h);
        let sg = separable_blur_3x3(&g_chan, w, h);
        let sb = separable_blur_3x3(&b_chan, w, h);

        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let idx = y * w + x;
                let (lx, ly) = sobel_at(&img.smooth_lum, w, x, y);
                let l_mag = lx.hypot(ly);

                let (rx, ry) = sobel_at(&sr, w, x, y);
                let (gx_c, gy_c) = sobel_at(&sg, w, x, y);
                let (bx, by) = sobel_at(&sb, w, x, y);

                let mut best_x = lx;
                let mut best_y = ly;
                let mut best_m = l_mag;

                for (cx, cy) in [(rx, ry), (gx_c, gy_c), (bx, by)] {
                    let cm = cx.hypot(cy) * 0.95;
                    if cm > best_m {
                        best_x = cx * 0.95;
                        best_y = cy * 0.95;
                        best_m = cm;
                    }
                }

                gx[idx] = best_x;
                gy[idx] = best_y;
                mag[idx] = best_m;
            }
        }
    }

    ImageFields { gx, gy, mag }
}

fn sobel_at(field: &[f32], w: usize, x: usize, y: usize) -> (f32, f32) {
    let tl = field[(y - 1) * w + (x - 1)];
    let tc = field[(y - 1) * w + x];
    let tr = field[(y - 1) * w + (x + 1)];
    let ml = field[y * w + (x - 1)];
    let mr = field[y * w + (x + 1)];
    let bl = field[(y + 1) * w + (x - 1)];
    let bc = field[(y + 1) * w + x];
    let br = field[(y + 1) * w + (x + 1)];

    let gx = (-tl + tr - 2.0 * ml + 2.0 * mr - bl + br) * 0.25;
    let gy = (-tl - 2.0 * tc - tr + bl + 2.0 * bc + br) * 0.25;
    (gx, gy)
}

// ---------------------------------------------------------------------------
// Stage 1: Base color / tone washes (`washes` layer)
// ---------------------------------------------------------------------------

fn is_paper_pixel(rgb: [u8; 3], lum: f32) -> bool {
    let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
    let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
    lum > 0.92 && (max_c - min_c) < 18
}

fn color_dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let r_mean = 0.5 * (a[0] + b[0]);
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    (2.0 + r_mean / 256.0) * dr * dr + 4.0 * dg * dg + (2.0 + (255.0 - r_mean) / 256.0) * db * db
}

fn quantize_wash_regions(
    img: &WorkingImage,
    profile: CanvasProfile,
    max_colors: usize,
) -> (Vec<Rgba>, Vec<Option<usize>>) {
    let n = img.rgb.len();
    let mut non_paper = Vec::new();
    for i in 0..n {
        if !is_paper_pixel(img.rgb[i], img.lum[i]) {
            non_paper.push(i);
        }
    }
    if non_paper.is_empty() {
        return (Vec::new(), vec![None; n]);
    }

    let k = if profile.supports_color() {
        max_colors.clamp(1, 16)
    } else {
        max_colors.clamp(1, 4)
    };

    // Subsample evenly up to ~4096 pixels for fast deterministic k-means clustering.
    let stride = (non_paper.len() / 4096).max(1);
    let samples: Vec<[f32; 3]> = non_paper
        .iter()
        .step_by(stride)
        .map(|&idx| {
            if profile.supports_color() {
                let c = img.rgb[idx];
                [f32::from(c[0]), f32::from(c[1]), f32::from(c[2])]
            } else {
                let v = img.lum[idx] * 255.0;
                [v, v, v]
            }
        })
        .collect();

    // Deterministic farthest-point initialization starting from the darkest pixel.
    let mut centroids: Vec<[f32; 3]> = Vec::with_capacity(k);
    let mut first_idx = 0usize;
    let mut min_lum = f32::INFINITY;
    for (i, &c) in samples.iter().enumerate() {
        let l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        if l < min_lum {
            min_lum = l;
            first_idx = i;
        }
    }
    centroids.push(samples[first_idx]);

    let mut min_dists = vec![f32::INFINITY; samples.len()];
    for _ in 1..k {
        let last = *centroids.last().unwrap_or(&[0.0; 3]);
        let mut best_i = 0usize;
        let mut best_d = -1.0_f32;
        for (i, &s) in samples.iter().enumerate() {
            let d = color_dist_sq(s, last);
            if d < min_dists[i] {
                min_dists[i] = d;
            }
            if min_dists[i] > best_d {
                best_d = min_dists[i];
                best_i = i;
            }
        }
        // Avoid splitting visually identical regions into redundant centroids.
        if best_d < 400.0 {
            break;
        }
        centroids.push(samples[best_i]);
    }

    // Fixed-iteration deterministic Lloyd updates.
    for _ in 0..8 {
        let mut sums = vec![[0.0_f64; 3]; centroids.len()];
        let mut counts = vec![0usize; centroids.len()];
        for &s in &samples {
            let best = nearest_centroid(s, &centroids);
            sums[best][0] += f64::from(s[0]);
            sums[best][1] += f64::from(s[1]);
            sums[best][2] += f64::from(s[2]);
            counts[best] += 1;
        }
        for (ci, c) in centroids.iter_mut().enumerate() {
            if counts[ci] > 0 {
                let inv = 1.0 / counts[ci] as f64;
                c[0] = (sums[ci][0] * inv) as f32;
                c[1] = (sums[ci][1] * inv) as f32;
                c[2] = (sums[ci][2] * inv) as f32;
            }
        }
    }

    // Sort clusters from lightest to darkest (painter's layering order).
    let mut indexed: Vec<(usize, [f32; 3])> = centroids.into_iter().enumerate().collect();
    indexed.sort_by(|a, b| {
        let la = 0.2126 * a.1[0] + 0.7152 * a.1[1] + 0.0722 * a.1[2];
        let lb = 0.2126 * b.1[0] + 0.7152 * b.1[1] + 0.0722 * b.1[2];
        lb.total_cmp(&la).then_with(|| a.0.cmp(&b.0))
    });
    let ordered: Vec<[f32; 3]> = indexed.into_iter().map(|(_, c)| c).collect();

    let mut labels = vec![None; n];
    for &idx in &non_paper {
        let s = if profile.supports_color() {
            let c = img.rgb[idx];
            [f32::from(c[0]), f32::from(c[1]), f32::from(c[2])]
        } else {
            let v = img.lum[idx] * 255.0;
            [v, v, v]
        };
        labels[idx] = Some(nearest_centroid(s, &ordered));
    }

    // Light 3x3 majority despeckling keeps wash runs smooth on noisy inputs.
    if img.width >= 3 && img.height >= 3 {
        let prev = labels.clone();
        for y in 1..(img.height - 1) {
            for x in 1..(img.width - 1) {
                let idx = y * img.width + x;
                let Some(cur) = prev[idx] else {
                    continue;
                };
                let mut same = 0usize;
                let mut counts = [0usize; 16];
                let mut best_label = cur;
                let mut best_count = 0usize;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let nidx =
                            ((y as isize + dy) as usize) * img.width + ((x as isize + dx) as usize);
                        if let Some(l) = prev[nidx]
                            && l < 16
                        {
                            if l == cur {
                                same += 1;
                            }
                            counts[l] += 1;
                            if counts[l] > best_count {
                                best_count = counts[l];
                                best_label = l;
                            }
                        }
                    }
                }
                if same <= 2 && best_count >= 5 {
                    labels[idx] = Some(best_label);
                }
            }
        }
    }

    let palette: Vec<Rgba> = ordered
        .into_iter()
        .map(|c| {
            Rgba::rgb(
                c[0].round().clamp(0.0, 255.0) as u8,
                c[1].round().clamp(0.0, 255.0) as u8,
                c[2].round().clamp(0.0, 255.0) as u8,
            )
        })
        .collect();

    (palette, labels)
}

fn nearest_centroid(sample: [f32; 3], centroids: &[[f32; 3]]) -> usize {
    let mut best_idx = 0usize;
    let mut best_dist = f32::INFINITY;
    for (i, &c) in centroids.iter().enumerate() {
        let d = color_dist_sq(sample, c);
        if d < best_dist {
            best_dist = d;
            best_idx = i;
        }
    }
    best_idx
}

// ---------------------------------------------------------------------------
// Simulated canvas & multi-scale curved-brush painterly helpers
// ---------------------------------------------------------------------------

struct SimCanvas {
    width: usize,
    height: usize,
    rgb: Vec<[f32; 3]>,
    stamp_gen: u32,
    stamp_tag: Vec<u32>,
    stamp_cov: Vec<f32>,
    touched: Vec<usize>,
}

impl SimCanvas {
    fn new(width: usize, height: usize) -> Self {
        let n = width * height;
        Self {
            width,
            height,
            rgb: vec![PAPER_RGB; n],
            stamp_gen: 0,
            stamp_tag: vec![0; n],
            stamp_cov: vec![0.0; n],
            touched: Vec::with_capacity(1024),
        }
    }

    fn pixel_lum(&self, x: usize, y: usize) -> f32 {
        let c = self.rgb[y * self.width + x];
        (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255.0
    }

    /// Rasterizes a round-capped polyline with constant radius and alpha onto the simulated canvas.
    fn paint_polyline(
        &mut self,
        pts: &[(f32, f32)],
        radius_px: f32,
        color: [f32; 3],
        alpha: f32,
        multiply: bool,
    ) {
        if pts.is_empty() || alpha <= 0.0 || self.width == 0 || self.height == 0 {
            return;
        }
        let r = radius_px.max(0.5);
        let var_pts: Vec<(f32, f32, f32, f32)> =
            pts.iter().map(|&(x, y)| (x, y, r, alpha)).collect();
        self.paint_tapered_polyline(&var_pts, color, multiply);
    }

    /// Rasterizes a variable-radius, variable-alpha tapered polyline onto the simulated canvas
    /// with single-stroke max coverage so self-overlapping joints do not double-darken.
    ///
    /// Each point is `(x, y, radius_px, alpha)`. When `multiply` is true, composites with
    /// subtractive Multiply blending (`dst * (1 - a + a * src/255)`); otherwise composites with
    /// opaque/semi-opaque `SourceOver` matching Paper Pro's `Paintbrush`/`Marker`/`Calligraphy`.
    fn paint_tapered_polyline(
        &mut self,
        pts: &[(f32, f32, f32, f32)],
        color: [f32; 3],
        multiply: bool,
    ) {
        if pts.is_empty() || self.width == 0 || self.height == 0 {
            return;
        }

        self.stamp_gen = self.stamp_gen.wrapping_add(1);
        if self.stamp_gen == 0 {
            self.stamp_tag.fill(0);
            self.stamp_gen = 1;
        }
        let stamp_id = self.stamp_gen;
        self.touched.clear();

        let max_x = (self.width - 1) as isize;
        let max_y = (self.height - 1) as isize;

        let mut stamp_segment = |a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)| {
            let (ax, ay, ra_raw, aa) = a;
            let (bx, by, rb_raw, ab) = b;
            let ra = ra_raw.max(0.4);
            let rb = rb_raw.max(0.4);
            if aa <= 0.0 && ab <= 0.0 {
                return;
            }
            let max_outer = ra.max(rb) + 0.75;
            let x0 = ((ax.min(bx) - max_outer).floor() as isize).clamp(0, max_x) as usize;
            let x1 = ((ax.max(bx) + max_outer).ceil() as isize).clamp(0, max_x) as usize;
            let y0 = ((ay.min(by) - max_outer).floor() as isize).clamp(0, max_y) as usize;
            let y1 = ((ay.max(by) + max_outer).ceil() as isize).clamp(0, max_y) as usize;
            let dx = bx - ax;
            let dy = by - ay;
            let seg_len_sq = dx * dx + dy * dy;
            let max_outer_sq = max_outer * max_outer;

            for py in y0..=y1 {
                let fy = py as f32 + 0.5;
                let row = py * self.width;
                for px in x0..=x1 {
                    let fx = px as f32 + 0.5;
                    let t = if seg_len_sq > 1e-6 {
                        (((fx - ax) * dx + (fy - ay) * dy) / seg_len_sq).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let cx = ax + t * dx;
                    let cy = ay + t * dy;
                    let d_sq = (fx - cx) * (fx - cx) + (fy - cy) * (fy - cy);
                    if d_sq > max_outer_sq {
                        continue;
                    }
                    let r = ra + (rb - ra) * t;
                    let outer = r + 0.75;
                    if d_sq > outer * outer {
                        continue;
                    }
                    let dist = d_sq.sqrt();
                    let geo = (r + 0.5 - dist).clamp(0.0, 1.0);
                    if geo <= 0.0 {
                        continue;
                    }
                    let alpha_t = (aa + (ab - aa) * t).clamp(0.0, 1.0);
                    let eff = geo * alpha_t;
                    if eff <= 0.0 {
                        continue;
                    }
                    let idx = row + px;
                    if self.stamp_tag[idx] != stamp_id {
                        self.stamp_tag[idx] = stamp_id;
                        self.stamp_cov[idx] = eff;
                        self.touched.push(idx);
                    } else if eff > self.stamp_cov[idx] {
                        self.stamp_cov[idx] = eff;
                    }
                }
            }
        };

        if pts.len() == 1 {
            stamp_segment(pts[0], pts[0]);
        } else {
            for pair in pts.windows(2) {
                stamp_segment(pair[0], pair[1]);
            }
        }

        if multiply {
            let sr = color[0] / 255.0;
            let sg = color[1] / 255.0;
            let sb = color[2] / 255.0;
            for &idx in &self.touched {
                let a = self.stamp_cov[idx].clamp(0.0, 1.0);
                let inv = 1.0 - a;
                let dst = &mut self.rgb[idx];
                dst[0] *= inv + a * sr;
                dst[1] *= inv + a * sg;
                dst[2] *= inv + a * sb;
            }
        } else {
            for &idx in &self.touched {
                let a = self.stamp_cov[idx].clamp(0.0, 1.0);
                let inv = 1.0 - a;
                let dst = &mut self.rgb[idx];
                dst[0] = dst[0] * inv + color[0] * a;
                dst[1] = dst[1] * inv + color[1] * a;
                dst[2] = dst[2] * inv + color[2] * a;
            }
        }
    }
}

/// Predicts the pixel RGB after applying a subtractive Multiply glaze `(glaze_rgb, alpha)` to `cur`.
#[inline]
fn apply_multiply_rgb(cur: [f32; 3], glaze_rgb: [f32; 3], alpha: f32) -> [f32; 3] {
    let inv = 1.0 - alpha;
    [
        cur[0] * (inv + alpha * (glaze_rgb[0] / 255.0)),
        cur[1] * (inv + alpha * (glaze_rgb[1] / 255.0)),
        cur[2] * (inv + alpha * (glaze_rgb[2] / 255.0)),
    ]
}

/// Solves for the subtractive Multiply glaze `(rgb, alpha_u8)` that moves `cur` toward `target`
/// by `fraction` (`0.0..=1.0`) without darkening any channel below `target`.
///
/// Returns `None` if `cur` is already at or darker than `target` across all channels.
fn solve_subtractive_glaze(
    cur: [f32; 3],
    target: [f32; 3],
    fraction: f32,
    max_alpha_u8: u8,
) -> Option<([u8; 3], u8)> {
    // Compute exact per-channel reflectance multiplier needed: m_c = target_c / cur_c <= 1.0.
    let mut m = [1.0_f32; 3];
    for c in 0..3 {
        if cur[c] > 1.0 && target[c] < cur[c] {
            m[c] = (target[c] / cur[c]).clamp(0.0, 1.0);
        }
    }
    let strongest_drop = (1.0 - m[0]).max(1.0 - m[1]).max(1.0 - m[2]);
    if strongest_drop < 0.03 {
        return None;
    }

    // Apply `fraction` of the needed darkening per pass so overlapping brushstrokes build smooth
    // watercolor glazes without ever overshooting dark.
    let desired_drop = [
        (1.0 - m[0]) * fraction,
        (1.0 - m[1]) * fraction,
        (1.0 - m[2]) * fraction,
    ];
    let max_drop = desired_drop[0].max(desired_drop[1]).max(desired_drop[2]);
    let max_a = (f32::from(max_alpha_u8) / 255.0).clamp(0.12, 0.96);
    // Keep alpha cleanly above `max_drop` so every channel's glaze RGB sits in [0, 255],
    // while keeping alpha bounded so overlapping strokes remain soft and blendable.
    let a = max_drop.clamp(0.10, max_a);
    let alpha_u8 = (a * 255.0).round().clamp(24.0, f32::from(max_alpha_u8)) as u8;
    let eff_a = f32::from(alpha_u8) / 255.0;

    let mut rgb = [255u8; 3];
    for c in 0..3 {
        let s = (1.0 - desired_drop[c] / eff_a).clamp(0.0, 1.0);
        rgb[c] = (s * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    Some((rgb, alpha_u8))
}

/// Evaluates how much darker `cur` needs to become to reach `target` (only positive darkening
/// deficits count for subtractive Multiply ink).
#[inline]
fn subtractive_deficit(cur: [f32; 3], target: [f32; 3]) -> f32 {
    let dr = (cur[0] - target[0]).max(0.0);
    let dg = (cur[1] - target[1]).max(0.0);
    let db = (cur[2] - target[2]).max(0.0);
    (0.299 * dr * dr + 0.587 * dg * dg + 0.114 * db * db).sqrt()
}

/// Gallery 3 reflective e-ink tone and chroma calibration:
/// - Anchors deep shadows (`L < 0.14`) so dark silhouettes retain punchy contrast.
/// - Lifts compressed reflective midtones (`L in 0.20..0.85`) so skies and misty valleys stay airy.
/// - Boosts saturation (~1.36x, extra cool-hue preservation for teal/cyan/blue) to counteract
///   Gallery 3's desaturation of cool tones toward warm grey-purple.
fn calibrate_for_eink(rgb: [u8; 3]) -> [f32; 3] {
    let r = f32::from(rgb[0]) / 255.0;
    let g = f32::from(rgb[1]) / 255.0;
    let b = f32::from(rgb[2]) / 255.0;
    let lum = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);

    // Smooth S-curve midtone lift: keeps deep shadows (<0.14) dark while lifting midtones.
    let lift_window = ((lum - 0.10) / 0.82).clamp(0.0, 1.0);
    let midtone_boost = 0.14 * (lift_window * PI).sin();
    let new_lum = (lum + midtone_boost).clamp(0.0, 1.0);

    // Stronger saturation preservation on cool blue/teal hues, which Gallery 3 desaturates most.
    let coolness = ((b - r).max(0.0) + 0.5 * (g - r).max(0.0)).clamp(0.0, 1.0);
    let sat = 1.36 + 0.22 * coolness;

    let out_r = (new_lum + (r - lum) * sat).clamp(0.0, 1.0);
    let out_g = (new_lum + (g - lum) * sat).clamp(0.0, 1.0);
    let out_b = (new_lum + (b - lum) * sat).clamp(0.0, 1.0);
    [out_r * 255.0, out_g * 255.0, out_b * 255.0]
}

/// Gallery 3 reflective e-ink tone and chroma calibration for opaque `SourceOver` brushes:
/// - Keeps shadows deep and lifts bright highlights (`L > 0.78`) toward luminous paper-cream so
///   bright suns and cloud highlights pop cleanly against warm sunset skies under ambient light.
/// - Lifts compressed reflective midtones (`L in 0.14..0.72`) so misty valleys stay airy.
/// - Applies stronger cool-chroma preservation plus a subtle anti-lavender cyan-green shift on
///   cool hues (`B > R` / `G > R`) to counteract Gallery 3's magenta-heavy drift on slate-teals.
fn calibrate_opaque_for_eink(rgb: [u8; 3]) -> [f32; 3] {
    let r = f32::from(rgb[0]) / 255.0;
    let g = f32::from(rgb[1]) / 255.0;
    let b = f32::from(rgb[2]) / 255.0;
    let lum = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);

    // Smooth midtone lift strictly below highlights (`0.14..0.72`), plus a highlight shoulder
    // lift above `0.78` so glowing suns & bright mist separate cleanly from warm midtones.
    let lift_window = ((lum - 0.14) / 0.58).clamp(0.0, 1.0);
    let midtone_boost = 0.06 * (lift_window * PI).sin();
    let hi = ((lum - 0.78) / 0.18).clamp(0.0, 1.0);
    let highlight_pop = 0.085 * hi * hi;
    let new_lum = (lum + midtone_boost + highlight_pop).clamp(0.0, 1.0);

    // Identify cool hues (slate-teal, cyan, blue) gated away from pure black shadows so dark
    // silhouettes stay neutral ink while cool mountains/skies counter Gallery 3's lavender drift.
    let cool_delta = (b - r).max(0.0) + 0.8 * (g - r).max(0.0);
    let shadow_gate = ((lum - 0.08) / 0.14).clamp(0.0, 1.0);
    let cool_mask = (cool_delta / 0.22).clamp(0.0, 1.0) * shadow_gate;

    // Preserve cool teal/cyan saturation strongly; keep warm sunset saturation rich without
    // over-saturating pale luminous highlights (`hi`).
    let sat = (1.14 + 0.44 * cool_mask) * (1.0 - 0.22 * hi);

    // Pull magenta (red) slightly out and nudge green/cyan slightly up on cool hues to keep
    // Gallery 3 CMYW dithering firmly in teal/blue-green rather than warm violet-grey.
    let mut out_r = new_lum + (r - lum) * sat - 0.055 * cool_mask;
    let mut out_g = new_lum + (g - lum) * sat + 0.045 * cool_mask;
    let mut out_b = new_lum + (b - lum) * sat + 0.015 * cool_mask;

    // For luminous highlights (e.g. pale cream sun), blend slightly toward crisp warm paper-white
    // so Gallery 3's white microcapsules open up for true highlight contrast.
    if hi > 0.0 {
        let pale = 0.28 * hi * hi;
        out_r += (1.0 - out_r) * pale;
        out_g += (0.98 - out_g) * pale;
        out_b += (0.88 - out_b) * pale;
    }

    [
        out_r.clamp(0.0, 1.0) * 255.0,
        out_g.clamp(0.0, 1.0) * 255.0,
        out_b.clamp(0.0, 1.0) * 255.0,
    ]
}

/// Fast separable box blur on a scalar field (2 passes approximates Gaussian blur in O(w*h)).
fn blur_scalar(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w < 2 || h < 2 {
        return src.to_vec();
    }
    let mut cur = src.to_vec();
    let mut tmp = vec![0.0_f32; w * h];
    let r = radius.min(w.max(h));
    let win = (2 * r + 1) as f32;

    for _ in 0..2 {
        for y in 0..h {
            let row = y * w;
            let mut sum = 0.0_f32;
            for d in -(r as isize)..=(r as isize) {
                let sx = d.clamp(0, (w - 1) as isize) as usize;
                sum += cur[row + sx];
            }
            for x in 0..w {
                tmp[row + x] = sum / win;
                let old_x = (x as isize - r as isize).clamp(0, (w - 1) as isize) as usize;
                let new_x = (x as isize + r as isize + 1).clamp(0, (w - 1) as isize) as usize;
                sum += cur[row + new_x] - cur[row + old_x];
            }
        }
        for x in 0..w {
            let mut sum = 0.0_f32;
            for d in -(r as isize)..=(r as isize) {
                let sy = d.clamp(0, (h - 1) as isize) as usize;
                sum += tmp[sy * w + x];
            }
            for y in 0..h {
                cur[y * w + x] = sum / win;
                let old_y = (y as isize - r as isize).clamp(0, (h - 1) as isize) as usize;
                let new_y = (y as isize + r as isize + 1).clamp(0, (h - 1) as isize) as usize;
                sum += tmp[new_y * w + x] - tmp[old_y * w + x];
            }
        }
    }
    cur
}

/// Smoothed 2D structure-tensor orientation field.
///
/// Follows mountain ridges, tree branches, sun edges, and rock contours smoothly where edge
/// energy is present, and stabilizes to graceful horizontal atmospheric sweeps in flat sky/mist
/// regions instead of chasing pixel-level gradient noise.
struct StructureField {
    width: usize,
    height: usize,
    tx: Vec<f32>,
    ty: Vec<f32>,
    strength: Vec<f32>,
}

impl StructureField {
    fn from_rgb(rgb: &[[f32; 3]], w: usize, h: usize, smooth_rad: usize) -> Self {
        let (gx, gy) = blurred_lum_gradients(rgb, w, h);
        let n = w * h;
        let mut jxx = vec![0.0_f32; n];
        let mut jxy = vec![0.0_f32; n];
        let mut jyy = vec![0.0_f32; n];
        for i in 0..n {
            jxx[i] = gx[i] * gx[i];
            jxy[i] = gx[i] * gy[i];
            jyy[i] = gy[i] * gy[i];
        }
        let sxx = blur_scalar(&jxx, w, h, smooth_rad);
        let sxy = blur_scalar(&jxy, w, h, smooth_rad);
        let syy = blur_scalar(&jyy, w, h, smooth_rad);

        let mut tx = vec![1.0_f32; n];
        let mut ty = vec![0.0_f32; n];
        let mut strength = vec![0.0_f32; n];

        for i in 0..n {
            let a = sxx[i];
            let b = sxy[i];
            let c = syy[i];
            let trace = a + c;
            let diff = a - c;
            let disc = (diff * diff + 4.0 * b * b).sqrt();
            let lambda1 = 0.5 * (trace + disc);
            let lambda2 = (0.5 * (trace - disc)).max(0.0);
            let coh = ((lambda1 - lambda2) / (lambda1 + lambda2 + 1e-6)).clamp(0.0, 1.0);
            let energy = (lambda1.sqrt() / 0.045).clamp(0.0, 1.0);
            let conf = (energy * coh).clamp(0.0, 1.0);

            // Gradient orientation `theta`; contour tangent is perpendicular `(-sin, cos)`.
            let theta = 0.5 * (2.0 * b).atan2(diff);
            let mut ux = -theta.sin();
            let mut uy = theta.cos();
            // Keep canonical right-pointing hemisphere for stable blending with horizontal sky flow.
            if ux < 0.0 {
                ux = -ux;
                uy = -uy;
            }
            // Blend smoothly toward horizontal flow where edge energy is weak (sky, clouds, mist).
            let bx = ux * conf + (1.0 - conf);
            let by = uy * conf;
            let len = bx.hypot(by).max(1e-5);
            tx[i] = bx / len;
            ty[i] = by / len;
            strength[i] = conf;
        }

        Self {
            width: w,
            height: h,
            tx,
            ty,
            strength,
        }
    }

    fn tangent_at(&self, fx: f32, fy: f32, fallback: Vec2) -> Vec2 {
        if self.width == 0 || self.height == 0 {
            return fallback;
        }
        let ix = (fx.floor() as isize).clamp(0, (self.width - 1) as isize) as usize;
        let iy = (fy.floor() as isize).clamp(0, (self.height - 1) as isize) as usize;
        let idx = iy * self.width + ix;
        let conf = self.strength[idx];
        let t = Vec2::new(self.tx[idx], self.ty[idx]);
        if conf < 0.08 {
            let aligned = if fallback.dot(t) < 0.0 {
                t.scale(-1.0)
            } else {
                t
            };
            (fallback.scale(0.65) + aligned.scale(0.35)).normalized_or_x()
        } else {
            t
        }
    }
}

/// Smooths interior polyline points with 1-pass Chaikin-weighted averaging so brush sweeps
/// curve organically without polygonal kinks.
fn smooth_work_polyline(pts: &[(f32, f32)]) -> Vec<(f32, f32)> {
    let n = pts.len();
    if n <= 2 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    out.push(pts[0]);
    for i in 1..(n - 1) {
        let p0 = pts[i - 1];
        let p1 = pts[i];
        let p2 = pts[i + 1];
        out.push((
            0.22 * p0.0 + 0.56 * p1.0 + 0.22 * p2.0,
            0.22 * p0.1 + 0.56 * p1.1 + 0.22 * p2.1,
        ));
    }
    out.push(pts[n - 1]);
    out
}

/// Evaluates local color homogeneity perpendicular to the stroke tangent at `(fx, fy)` and returns
/// a width multiplier in `[0.42, 1.0]` so tapered brushstrokes naturally pinch near sharp color
/// boundaries (sun rim, branch edges, cliff silhouettes) instead of spilling over them.
#[allow(clippy::too_many_arguments)]
fn boundary_clearance_factor(
    target_rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    fx: f32,
    fy: f32,
    tangent: Vec2,
    probe_px: f32,
    stroke_color: [f32; 3],
    color_tol: f32,
) -> f32 {
    if probe_px < 1.2 {
        return 1.0;
    }
    let nx = -tangent.y;
    let ny = tangent.x;
    let mut worst = 0.0_f32;
    for sign in [-1.0_f32, 1.0_f32] {
        let px = (fx + nx * probe_px * sign).clamp(0.0, (w - 1) as f32);
        let py = (fy + ny * probe_px * sign).clamp(0.0, (h - 1) as f32);
        let c = sample_rgb_nearest(target_rgb, w, h, px, py);
        worst = worst.max(rgb_l2_dist(c, stroke_color));
    }
    let soft_limit = (color_tol * 1.15).max(12.0);
    if worst <= soft_limit * 0.65 {
        1.0
    } else {
        let over = ((worst - soft_limit * 0.65) / soft_limit).clamp(0.0, 1.0);
        (1.0 - 0.55 * over).clamp(0.42, 1.0)
    }
}

/// Synthesizes a native v6 `SynthesizedStroke` directly from tapered per-point canvas geometry,
/// encoding exact per-point widths, pressures, speeds, and stroke-tangent directions without
/// losing taper or pressure precision.
#[allow(clippy::too_many_arguments)]
fn build_tapered_stroke(
    profile: CanvasProfile,
    tool: BrushTool,
    color: InkColor,
    pts: &[(Vec2, f32, f32)], // (native_pos, width_rm, pressure_0_1)
    thickness_scale: f64,
    speed_val: f32,
) -> SynthesizedStroke {
    let encoded = DevicePalette::resolve_color(profile, tool, color);
    let n = pts.len().max(1);
    let mut rm_points = Vec::with_capacity(n);
    for (i, &(pos, w, p)) in pts.iter().enumerate() {
        let prev = pts[i.saturating_sub(1)].0;
        let next = pts[(i + 1).min(n - 1)].0;
        let dir = (next.y - prev.y).atan2(next.x - prev.x);
        rm_points.push(rmscene::Point {
            x: pos.x,
            y: pos.y,
            speed: quantize_speed(speed_val),
            width: quantize_width(w.max(0.6)),
            direction: quantize_direction(dir),
            pressure: quantize_pressure(p.clamp(0.08, 1.0)),
        });
    }
    SynthesizedStroke {
        line: rmscene::Line {
            color: encoded.pen_color,
            tool: tool.pen_tool(),
            points: rm_points,
            thickness_scale,
            starting_length: 0.0,
            timestamp: rmscene::CrdtId::default(),
            move_id: None,
        },
        extra_value_data: encoded.extra_value_data,
    }
}

/// Evaluates whether painting `tapered_work_pts` with opaque `SourceOver` pigment `color` improves
/// `sim` toward `target_rgb` along the stroke centerline. Rejects strokes that would smear across
/// crisp boundaries (such as a dark stroke accidentally crossing a bright sun).
fn opaque_stroke_improves_canvas(
    tapered_work_pts: &[(f32, f32, f32, f32)],
    color: [f32; 3],
    target_rgb: &[[f32; 3]],
    sim: &SimCanvas,
) -> bool {
    let w = sim.width;
    let h = sim.height;
    if tapered_work_pts.is_empty() || w == 0 || h == 0 {
        return false;
    }
    let mut before_err = 0.0_f32;
    let mut after_err = 0.0_f32;
    let mut regressed = 0usize;
    let mut solid_pts = 0usize;
    for &(fx, fy, _, alpha) in tapered_work_pts {
        let ix = (fx.floor() as isize).clamp(0, (w - 1) as isize) as usize;
        let iy = (fy.floor() as isize).clamp(0, (h - 1) as isize) as usize;
        let idx = iy * w + ix;
        let tgt = target_rgb[idx];
        let cur = sim.rgb[idx];
        let inv = 1.0 - alpha;
        let next = [
            cur[0] * inv + color[0] * alpha,
            cur[1] * inv + color[1] * alpha,
            cur[2] * inv + color[2] * alpha,
        ];
        let d_before = rgb_l2_dist(cur, tgt);
        let d_after = rgb_l2_dist(next, tgt);
        if alpha >= 0.55 {
            solid_pts += 1;
            if d_after > d_before + 6.0 {
                regressed += 1;
            }
        }
        before_err += d_before * alpha;
        after_err += d_after * alpha;
    }
    // Reject long broad strokes that damage more than 20% of their solid core (e.g. sky slicing
    // across a bright sun), while letting short tapered fine-detail strokes (eyes, lips, needles)
    // land cleanly whenever they reduce net weighted error.
    if solid_pts >= 5 && regressed * 5 > solid_pts {
        return false;
    }
    after_err < before_err * 0.92
}

fn rgb_l2_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    (0.299 * dr * dr + 0.587 * dg * dg + 0.114 * db * db).sqrt()
}

/// Fast separable box blur (2 passes approximates Gaussian blur in O(w*h)).
fn blur_rgb(src: &[[f32; 3]], w: usize, h: usize, radius: usize) -> Vec<[f32; 3]> {
    if radius == 0 || w < 2 || h < 2 {
        return src.to_vec();
    }
    let mut cur = src.to_vec();
    let mut tmp = vec![[0.0_f32; 3]; w * h];
    let r = radius.min(w.max(h));
    let win = (2 * r + 1) as f32;

    for _ in 0..2 {
        // Horizontal pass.
        for y in 0..h {
            let row = y * w;
            let mut sum = [0.0_f32; 3];
            for d in -(r as isize)..=(r as isize) {
                let sx = d.clamp(0, (w - 1) as isize) as usize;
                let c = cur[row + sx];
                sum[0] += c[0];
                sum[1] += c[1];
                sum[2] += c[2];
            }
            for x in 0..w {
                tmp[row + x] = [sum[0] / win, sum[1] / win, sum[2] / win];
                let old_x = (x as isize - r as isize).clamp(0, (w - 1) as isize) as usize;
                let new_x = (x as isize + r as isize + 1).clamp(0, (w - 1) as isize) as usize;
                let old_c = cur[row + old_x];
                let new_c = cur[row + new_x];
                sum[0] += new_c[0] - old_c[0];
                sum[1] += new_c[1] - old_c[1];
                sum[2] += new_c[2] - old_c[2];
            }
        }
        // Vertical pass.
        for x in 0..w {
            let mut sum = [0.0_f32; 3];
            for d in -(r as isize)..=(r as isize) {
                let sy = d.clamp(0, (h - 1) as isize) as usize;
                let c = tmp[sy * w + x];
                sum[0] += c[0];
                sum[1] += c[1];
                sum[2] += c[2];
            }
            for y in 0..h {
                cur[y * w + x] = [sum[0] / win, sum[1] / win, sum[2] / win];
                let old_y = (y as isize - r as isize).clamp(0, (h - 1) as isize) as usize;
                let new_y = (y as isize + r as isize + 1).clamp(0, (h - 1) as isize) as usize;
                let old_c = tmp[old_y * w + x];
                let new_c = tmp[new_y * w + x];
                sum[0] += new_c[0] - old_c[0];
                sum[1] += new_c[1] - old_c[1];
                sum[2] += new_c[2] - old_c[2];
            }
        }
    }
    cur
}

fn blurred_lum_gradients(rgb: &[[f32; 3]], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let n = w * h;
    let mut lum = vec![0.0_f32; n];
    for (i, c) in rgb.iter().enumerate() {
        lum[i] = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255.0;
    }
    let mut gx = vec![0.0_f32; n];
    let mut gy = vec![0.0_f32; n];
    if w >= 3 && h >= 3 {
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let (dx, dy) = sobel_at(&lum, w, x, y);
                gx[y * w + x] = dx;
                gy[y * w + x] = dy;
            }
        }
    }
    (gx, gy)
}

fn sample_rgb_nearest(buf: &[[f32; 3]], w: usize, h: usize, fx: f32, fy: f32) -> [f32; 3] {
    let ix = (fx.floor() as isize).clamp(0, (w.saturating_sub(1)) as isize) as usize;
    let iy = (fy.floor() as isize).clamp(0, (h.saturating_sub(1)) as isize) as usize;
    buf[iy * w + ix]
}

fn isophote_tangent(
    gx: &[f32],
    gy: &[f32],
    w: usize,
    h: usize,
    fx: f32,
    fy: f32,
    fallback: Vec2,
) -> Vec2 {
    let ix = (fx.floor() as isize).clamp(0, (w.saturating_sub(1)) as isize) as usize;
    let iy = (fy.floor() as isize).clamp(0, (h.saturating_sub(1)) as isize) as usize;
    let idx = iy * w + ix;
    let dx = gx[idx];
    let dy = gy[idx];
    let mag = dx.hypot(dy);
    if mag > 0.015 {
        Vec2::new(-dy / mag, dx / mag)
    } else {
        fallback
    }
}

#[derive(Clone, Copy)]
struct PainterPass {
    width_rm: f32,
    glaze_fraction: f32,
    max_alpha_u8: u8,
    grid_mult: f32,
    err_thresh: f32,
    overshoot_tol: f32,
    max_steps: usize,
    protect_neighbors: bool,
}

#[allow(clippy::too_many_arguments)]
fn trace_subtractive_glaze_stroke(
    seed_x: f32,
    seed_y: f32,
    glaze_rgb: [f32; 3],
    eff_alpha: f32,
    target_rgb: &[[f32; 3]],
    raw_img: &WorkingImage,
    sim: &SimCanvas,
    gx: &[f32],
    gy: &[f32],
    radius_px: f32,
    overshoot_tol: f32,
    max_steps: usize,
    rng: &mut SeededRng,
) -> Vec<(f32, f32)> {
    let w = raw_img.width;
    let h = raw_img.height;
    let step_px = (radius_px * 0.62).clamp(1.2, 16.0);
    let fallback_angle = (rng.next_f32() - 0.5) * 0.55;
    let fallback = Vec2::new(fallback_angle.cos(), fallback_angle.sin());
    let init_dir = isophote_tangent(gx, gy, w, h, seed_x, seed_y, fallback);

    let step_safe = |nx: f32, ny: f32| -> bool {
        if nx < 0.0 || ny < 0.0 || nx >= w as f32 || ny >= h as f32 {
            return false;
        }
        let nidx = (ny as usize) * w + (nx as usize);
        if is_paper_pixel(raw_img.rgb[nidx], raw_img.lum[nidx]) {
            return false;
        }
        let tgt = target_rgb[nidx];
        let cur = sim.rgb[nidx];
        let after = apply_multiply_rgb(cur, glaze_rgb, eff_alpha);
        // Never darken any channel significantly past the target reflectance.
        if after[0] + overshoot_tol < tgt[0]
            || after[1] + overshoot_tol < tgt[1]
            || after[2] + overshoot_tol < tgt[2]
        {
            return false;
        }
        rgb_l2_dist(after, tgt) < rgb_l2_dist(cur, tgt) * 0.98
    };

    let trace_half = |start_dir: Vec2, half_steps: usize| -> Vec<(f32, f32)> {
        let mut pts = Vec::new();
        let mut cx = seed_x;
        let mut cy = seed_y;
        let mut dir = start_dir;

        for _ in 0..half_steps {
            let raw_t = isophote_tangent(gx, gy, w, h, cx, cy, dir);
            let aligned_t = if raw_t.dot(dir) < 0.0 {
                raw_t.scale(-1.0)
            } else {
                raw_t
            };
            let next_dir = (dir.scale(0.55) + aligned_t.scale(0.45)).normalized_or_x();
            let nx = cx + next_dir.x * step_px;
            let ny = cy + next_dir.y * step_px;
            if !step_safe(nx, ny) {
                break;
            }
            pts.push((nx, ny));
            cx = nx;
            cy = ny;
            dir = next_dir;
        }
        pts
    };

    let half = (max_steps / 2).max(1);
    let back = trace_half(init_dir.scale(-1.0), half);
    let fwd = trace_half(init_dir, half);

    let mut out = Vec::with_capacity(back.len() + 1 + fwd.len());
    for &p in back.iter().rev() {
        out.push(p);
    }
    out.push((seed_x, seed_y));
    out.extend(fwd);

    if out.len() == 1 {
        let dab = (radius_px * 0.30).clamp(0.6, 4.5);
        let p0 = (
            (seed_x - init_dir.x * dab).clamp(0.0, (w - 1) as f32),
            (seed_y - init_dir.y * dab).clamp(0.0, (h - 1) as f32),
        );
        let p1 = (
            (seed_x + init_dir.x * dab).clamp(0.0, (w - 1) as f32),
            (seed_y + init_dir.y * dab).clamp(0.0, (h - 1) as f32),
        );
        out = vec![p0, p1];
    }
    out
}

/// Checks a small cross of pixels around `(sx, sy)` at offset `probe_r` and returns the
/// channel-wise brightest target so broad watercolor glazes never spill dark pigment onto an
/// adjacent bright highlight (e.g. a glowing sun or pale valley mist).
fn protected_target_rgb(
    target_rgb: &[[f32; 3]],
    w: usize,
    h: usize,
    sx: usize,
    sy: usize,
    probe_r: isize,
) -> [f32; 3] {
    let mut safe = target_rgb[sy * w + sx];
    if probe_r <= 0 {
        return safe;
    }
    let max_x = (w - 1) as isize;
    let max_y = (h - 1) as isize;
    let cx = sx as isize;
    let cy = sy as isize;
    for (dx, dy) in [(-probe_r, 0), (probe_r, 0), (0, -probe_r), (0, probe_r)] {
        let nx = (cx + dx).clamp(0, max_x) as usize;
        let ny = (cy + dy).clamp(0, max_y) as usize;
        let c = target_rgb[ny * w + nx];
        // Blend slightly toward the brightest neighbor (75% neighbor, 25% seed) to preserve
        // clean highlights without starving narrow dark features.
        safe[0] = safe[0].max(0.75 * c[0] + 0.25 * safe[0]);
        safe[1] = safe[1].max(0.75 * c[1] + 0.25 * safe[1]);
        safe[2] = safe[2].max(0.75 * c[2] + 0.25 * safe[2]);
    }
    safe
}

#[allow(clippy::too_many_arguments)]
fn trace_curved_brush_stroke(
    seed_x: f32,
    seed_y: f32,
    target_color: [f32; 3],
    target_rgb: &[[f32; 3]],
    raw_img: &WorkingImage,
    sim: &SimCanvas,
    gx: &[f32],
    gy: &[f32],
    radius_px: f32,
    color_tol: f32,
    max_steps: usize,
    rng: &mut SeededRng,
) -> Vec<(f32, f32)> {
    let w = raw_img.width;
    let h = raw_img.height;
    let step_px = (radius_px * 0.65).clamp(1.2, 18.0);
    let fallback_angle = (rng.next_f32() - 0.5) * 0.65;
    let fallback = Vec2::new(fallback_angle.cos(), fallback_angle.sin());
    let init_dir = isophote_tangent(gx, gy, w, h, seed_x, seed_y, fallback);

    let trace_half = |start_dir: Vec2, half_steps: usize| -> Vec<(f32, f32)> {
        let mut pts = Vec::new();
        let mut cx = seed_x;
        let mut cy = seed_y;
        let mut dir = start_dir;

        for _ in 0..half_steps {
            let raw_t = isophote_tangent(gx, gy, w, h, cx, cy, dir);
            let aligned_t = if raw_t.dot(dir) < 0.0 {
                raw_t.scale(-1.0)
            } else {
                raw_t
            };
            let next_dir = (dir.scale(0.55) + aligned_t.scale(0.45)).normalized_or_x();
            let nx = cx + next_dir.x * step_px;
            let ny = cy + next_dir.y * step_px;
            if nx < 0.0 || ny < 0.0 || nx >= w as f32 || ny >= h as f32 {
                break;
            }
            let nidx = (ny as usize) * w + (nx as usize);
            if is_paper_pixel(raw_img.rgb[nidx], raw_img.lum[nidx]) {
                break;
            }
            let tgt = target_rgb[nidx];
            let d_stroke = rgb_l2_dist(tgt, target_color);
            if d_stroke > color_tol {
                break;
            }
            let d_canvas = rgb_l2_dist(tgt, sim.rgb[nidx]);
            if !pts.is_empty() && d_stroke > d_canvas * 1.05 {
                break;
            }
            pts.push((nx, ny));
            cx = nx;
            cy = ny;
            dir = next_dir;
        }
        pts
    };

    let half = (max_steps / 2).max(1);
    let back = trace_half(init_dir.scale(-1.0), half);
    let fwd = trace_half(init_dir, half);

    let mut out = Vec::with_capacity(back.len() + 1 + fwd.len());
    for &p in back.iter().rev() {
        out.push(p);
    }
    out.push((seed_x, seed_y));
    out.extend(fwd);

    if out.len() == 1 {
        let dab = (radius_px * 0.32).clamp(0.6, 5.0);
        let p0 = (
            (seed_x - init_dir.x * dab).clamp(0.0, (w - 1) as f32),
            (seed_y - init_dir.y * dab).clamp(0.0, (h - 1) as f32),
        );
        let p1 = (
            (seed_x + init_dir.x * dab).clamp(0.0, (w - 1) as f32),
            (seed_y + init_dir.y * dab).clamp(0.0, (h - 1) as f32),
        );
        out = vec![p0, p1];
    }
    out
}

fn shuffle_cells(cells: &mut [(usize, usize)], rng: &mut SeededRng) {
    let n = cells.len();
    for i in (1..n).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        cells.swap(i, j);
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_structure_stroke(
    seed_x: f32,
    seed_y: f32,
    target_color: [f32; 3],
    target_rgb: &[[f32; 3]],
    raw_img: &WorkingImage,
    sim: &SimCanvas,
    structure: &StructureField,
    radius_px: f32,
    color_tol: f32,
    max_steps: usize,
    require_improvement: bool,
    rng: &mut SeededRng,
) -> Vec<(f32, f32)> {
    let w = raw_img.width;
    let h = raw_img.height;
    let step_px = (radius_px * 0.58).clamp(0.75, 16.0);
    // Gentle atmospheric horizontal fallback (±7 deg) instead of noisy random angles.
    let fallback_angle = (rng.next_f32() - 0.5) * 0.24;
    let fallback = Vec2::new(fallback_angle.cos(), fallback_angle.sin());
    let init_dir = structure.tangent_at(seed_x, seed_y, fallback);

    let trace_half = |start_dir: Vec2, half_steps: usize| -> Vec<(f32, f32)> {
        let mut pts = Vec::new();
        let mut cx = seed_x;
        let mut cy = seed_y;
        let mut dir = start_dir;

        for _ in 0..half_steps {
            let raw_t = structure.tangent_at(cx, cy, dir);
            let aligned_t = if raw_t.dot(dir) < 0.0 {
                raw_t.scale(-1.0)
            } else {
                raw_t
            };
            let next_dir = (dir.scale(0.60) + aligned_t.scale(0.40)).normalized_or_x();
            let nx = cx + next_dir.x * step_px;
            let ny = cy + next_dir.y * step_px;
            if nx < 0.0 || ny < 0.0 || nx >= w as f32 || ny >= h as f32 {
                break;
            }
            let nidx = (ny as usize) * w + (nx as usize);
            if is_paper_pixel(raw_img.rgb[nidx], raw_img.lum[nidx]) {
                break;
            }
            let tgt = target_rgb[nidx];
            let d_stroke = rgb_l2_dist(tgt, target_color);
            if d_stroke > color_tol {
                break;
            }
            if require_improvement {
                let tgt_lum = (0.2126 * tgt[0] + 0.7152 * tgt[1] + 0.0722 * tgt[2]) / 255.0;
                let col_lum = (0.2126 * target_color[0]
                    + 0.7152 * target_color[1]
                    + 0.0722 * target_color[2])
                    / 255.0;
                if (tgt_lum - col_lum).abs() > 0.095 {
                    break;
                }
                if !pts.is_empty() {
                    let d_canvas = rgb_l2_dist(tgt, sim.rgb[nidx]);
                    if d_stroke > d_canvas * 0.95 {
                        break;
                    }
                }
            }
            pts.push((nx, ny));
            cx = nx;
            cy = ny;
            dir = next_dir;
        }
        pts
    };

    let half = (max_steps / 2).max(1);
    let back = trace_half(init_dir.scale(-1.0), half);
    let fwd = trace_half(init_dir, half);

    let mut out = Vec::with_capacity(back.len() + 1 + fwd.len());
    for &p in back.iter().rev() {
        out.push(p);
    }
    out.push((seed_x, seed_y));
    out.extend(fwd);

    if out.len() == 1 {
        // Keep short fine-detail dabs elongated along the structure tangent (~2:1 almond shape)
        // rather than stubby circular polka dots.
        let dab = (radius_px * 0.82).clamp(0.75, 5.2);
        let p0 = (
            (seed_x - init_dir.x * dab).clamp(0.0, (w - 1) as f32),
            (seed_y - init_dir.y * dab).clamp(0.0, (h - 1) as f32),
        );
        let p1 = (
            (seed_x + init_dir.x * dab).clamp(0.0, (w - 1) as f32),
            (seed_y + init_dir.y * dab).clamp(0.0, (h - 1) as f32),
        );
        out = vec![p0, (seed_x, seed_y), p1];
    }
    smooth_work_polyline(&out)
}

#[derive(Clone, Copy)]
struct OpaquePainterPass {
    width_rm: f32,
    grid_mult: f32,
    blur_scale: f32,
    color_tol: f32,
    err_thresh: f32,
    max_steps: usize,
    min_taper: f32,
    tip_pressure: f32,
    peak_pressure: f32,
    band_ordered: bool,
    boundary_pinch: bool,
}

/// Multi-scale opaque tapered gouache brushwork engine (`Paintbrush`/`Marker`/`Calligraphy`/`Pencil`).
///
/// Uses Paper Pro's full 24-bit custom BGRA support on opaque brushes (`PenColor::Highlight` +
/// `[0x84, 0x01, B, G, R, A]`, `SourceOver` compositing) with smooth structure-tensor flow,
/// real per-point width/pressure tapering, and boundary-clearance pinching.
#[allow(clippy::too_many_arguments)]
fn generate_opaque_painterly_washes(
    img: &WorkingImage,
    framing: &Framing,
    canvas: CanvasDimensions,
    options: &TraceOptions,
    sim: &mut SimCanvas,
    stroke_budget: usize,
    stroke_salt: &mut u64,
) -> Result<Vec<SynthesizedStroke>> {
    let w = img.width;
    let h = img.height;
    let n = w * h;
    if n == 0 || stroke_budget == 0 {
        return Ok(Vec::new());
    }

    let base_target: Vec<[f32; 3]> = if options.profile.supports_color() {
        img.rgb
            .iter()
            .map(|&c| calibrate_opaque_for_eink(c))
            .collect()
    } else {
        img.lum
            .iter()
            .map(|&l| {
                let v = (l * 255.0).clamp(0.0, 255.0);
                [v, v, v]
            })
            .collect()
    };

    let scale_unit = (framing.bounds.width / 1500.0).clamp(0.45, 1.35);
    let px_per_rm = w as f32 / framing.bounds.width.max(1.0);
    let spacing_scale = (options.wash_spacing / 14.0).clamp(0.55, 2.2);

    // Keep broad brush centers inset from image edges so corner bellies never poke circular
    // blobs outside the mapped margin rectangle.
    let inset_work = |fx: f32, fy: f32, r_px: f32| -> (f32, f32) {
        let pad = (r_px * 0.48).min((w.min(h) as f32) * 0.20);
        let x_hi = ((w as f32) - pad).max(pad);
        let y_hi = ((h as f32) - pad).max(pad);
        (fx.clamp(pad, x_hi), fy.clamp(pad, y_hi))
    };

    let passes = [
        // Pass 0: Broad seamless gouache underpainting covering 100% of the canvas top-to-bottom.
        OpaquePainterPass {
            width_rm: 88.0 * scale_unit * spacing_scale,
            grid_mult: 0.78,
            blur_scale: 0.42,
            color_tol: 56.0,
            err_thresh: 14.0,
            max_steps: 64,
            min_taper: 0.52,
            tip_pressure: 0.70,
            peak_pressure: 0.96,
            band_ordered: true,
            boundary_pinch: false,
        },
        // Pass 1: Major planes — glowing sun disk, cloud ribbons, mountain ridges, head/torso masses.
        OpaquePainterPass {
            width_rm: 36.0 * scale_unit * spacing_scale,
            grid_mult: 0.86,
            blur_scale: 0.12,
            color_tol: 22.0,
            err_thresh: 13.0,
            max_steps: 36,
            min_taper: 0.22,
            tip_pressure: 0.42,
            peak_pressure: 0.95,
            band_ordered: false,
            boundary_pinch: true,
        },
        // Pass 2: Medium form modeling — sunlit clouds, cheek planes, brow ridge, rock facets.
        OpaquePainterPass {
            width_rm: 17.5 * scale_unit * spacing_scale,
            grid_mult: 0.90,
            blur_scale: 0.06,
            color_tol: 18.0,
            err_thresh: 12.0,
            max_steps: 24,
            min_taper: 0.18,
            tip_pressure: 0.34,
            peak_pressure: 0.95,
            band_ordered: false,
            boundary_pinch: true,
        },
        // Pass 3: Fine painterly detail — eye sockets, lips, hands, pine boughs, branches, ferns.
        OpaquePainterPass {
            width_rm: 8.2 * scale_unit * spacing_scale,
            grid_mult: 0.92,
            blur_scale: 0.02,
            color_tol: 20.0,
            err_thresh: 10.5,
            max_steps: 20,
            min_taper: 0.14,
            tip_pressure: 0.28,
            peak_pressure: 0.96,
            band_ordered: false,
            boundary_pinch: true,
        },
        // Pass 4: Crisp detail — eyelids, irises, lip line, nostrils, pine needles, fern fronds.
        OpaquePainterPass {
            width_rm: 4.0 * scale_unit * spacing_scale,
            grid_mult: 0.94,
            blur_scale: 0.0,
            color_tol: 16.0,
            err_thresh: 10.5,
            max_steps: 14,
            min_taper: 0.14,
            tip_pressure: 0.24,
            peak_pressure: 0.97,
            band_ordered: false,
            boundary_pinch: false,
        },
        // Pass 5: Micro razor accents — pupils, catchlights, eye/mouth corners, fine twigs.
        OpaquePainterPass {
            width_rm: 2.2 * scale_unit * spacing_scale,
            grid_mult: 0.96,
            blur_scale: 0.0,
            color_tol: 15.0,
            err_thresh: 11.5,
            max_steps: 10,
            min_taper: 0.14,
            tip_pressure: 0.22,
            peak_pressure: 0.98,
            band_ordered: false,
            boundary_pinch: false,
        },
    ];
    // Cumulative budget ceilings per pass: Pass 0 always finishes 100% canvas coverage cleanly,
    // while Pass 3..5 reserve 56% of the wash budget for spatially fair fine & micro brushwork.
    let pass_ceilings: [f32; 6] = [0.16, 0.28, 0.44, 0.64, 0.84, 1.0];

    let mut rng = SeededRng::new(options.seed ^ 0x5741_5348);
    let mut strokes = Vec::new();
    let thickness_scale = options.wash_tool.default_thickness_scale();

    for (pass_idx, pass) in passes.iter().enumerate() {
        let pass_limit = ((stroke_budget as f32) * pass_ceilings[pass_idx])
            .ceil()
            .clamp(1.0, stroke_budget as f32) as usize;
        if strokes.len() >= stroke_budget {
            break;
        }
        let width_rm = pass.width_rm.clamp(1.8, 96.0);
        let radius_px = (width_rm * 0.5 * px_per_rm).max(0.55);
        let blur_rad = (radius_px * pass.blur_scale).floor() as usize;
        let target_rgb = blur_rgb(&base_target, w, h, blur_rad);
        let tensor_rad = (radius_px * 1.35).round().clamp(2.0, 14.0) as usize;
        let structure = StructureField::from_rgb(&target_rgb, w, h, tensor_rad);

        let cell_px = (radius_px * pass.grid_mult * 2.0).max(1.5);
        let cols = ((w as f32) / cell_px).ceil().max(1.0) as usize;
        let rows = ((h as f32) / cell_px).ceil().max(1.0) as usize;
        let mut cells: Vec<(usize, usize)> = Vec::with_capacity(cols * rows);
        if pass.band_ordered {
            // Sweep top-to-bottom in shuffled row bands so sky/horizon strata flow cleanly.
            for cy in 0..rows {
                let mut row_cells: Vec<(usize, usize)> = (0..cols).map(|cx| (cx, cy)).collect();
                shuffle_cells(&mut row_cells, &mut rng);
                cells.extend(row_cells);
            }
        } else if pass_idx <= 2 {
            // Even spatial coverage across the whole canvas for major and medium forms so
            // mid-contrast focal elements (like a glowing sun disk or subtle mist) are never
            // starved behind high-contrast edges.
            for cy in 0..rows {
                for cx in 0..cols {
                    cells.push((cx, cy));
                }
            }
            shuffle_cells(&mut cells, &mut rng);
        } else {
            // Spatially stratified round-robin salience across fine macro-tiles (~75x75 native
            // units each) so individual facial features (each eye, nose, mouth, fingers) occupy
            // their own tiles and never compete against hairlines or cloth folds.
            let tile_cols = cols.clamp(1, 20);
            let tile_rows = rows.clamp(1, 26);
            let mut tile_buckets: Vec<Vec<(f32, usize, usize)>> =
                vec![Vec::new(); tile_cols * tile_rows];
            for cy in 0..rows {
                let y0 = ((cy as f32) * cell_px).floor() as usize;
                let y1 = ((((cy + 1) as f32) * cell_px).ceil() as usize).min(h);
                if y0 >= y1 {
                    continue;
                }
                let ty = (cy * tile_rows) / rows;
                for cx in 0..cols {
                    let x0 = ((cx as f32) * cell_px).floor() as usize;
                    let x1 = ((((cx + 1) as f32) * cell_px).ceil() as usize).min(w);
                    if x0 >= x1 {
                        continue;
                    }
                    let xs = [x0, (x0 + x1) / 2, x1 - 1];
                    let ys = [y0, (y0 + y1) / 2, y1 - 1];
                    let mut sum = 0.0_f32;
                    let mut cnt = 0usize;
                    let mut peak = 0.0_f32;
                    let mut max_edge = 0.0_f32;
                    for &py in &ys {
                        for &px in &xs {
                            let pidx = py * w + px;
                            if !is_paper_pixel(img.rgb[pidx], img.lum[pidx]) {
                                let e = rgb_l2_dist(sim.rgb[pidx], target_rgb[pidx]);
                                sum += e;
                                cnt += 1;
                                peak = peak.max(e);
                                max_edge = max_edge.max(structure.strength[pidx]);
                            }
                        }
                    }
                    if cnt == 0 {
                        continue;
                    }
                    let mean = sum / cnt as f32;
                    if mean < pass.err_thresh * 0.75 && peak < pass.err_thresh * 1.15 {
                        continue;
                    }
                    let err_score = mean * 0.50 + peak * 0.50;
                    let salience = err_score * (1.0 + 0.75 * max_edge);
                    let jitter = rng.next_f32() * 1.8;
                    let tx = (cx * tile_cols) / cols;
                    tile_buckets[ty * tile_cols + tx].push((salience + jitter, cx, cy));
                }
            }
            for bucket in &mut tile_buckets {
                bucket.sort_by(|a, b| b.0.total_cmp(&a.0));
            }
            let mut active_tiles: Vec<usize> = tile_buckets
                .iter()
                .enumerate()
                .filter_map(|(idx, b)| (!b.is_empty()).then_some(idx))
                .collect();
            active_tiles.sort_by(|&a, &b| tile_buckets[b][0].0.total_cmp(&tile_buckets[a][0].0));
            let max_depth = tile_buckets.iter().map(Vec::len).max().unwrap_or(0);
            for rank in 0..max_depth {
                for &tidx in &active_tiles {
                    if let Some(&(_, cx, cy)) = tile_buckets[tidx].get(rank) {
                        cells.push((cx, cy));
                    }
                }
            }
        }

        for (cx, cy) in cells {
            if strokes.len() >= pass_limit || strokes.len() >= stroke_budget {
                break;
            }
            let x0 = ((cx as f32) * cell_px).floor() as usize;
            let y0 = ((cy as f32) * cell_px).floor() as usize;
            let x1 = ((((cx + 1) as f32) * cell_px).ceil() as usize).min(w);
            let y1 = ((((cy + 1) as f32) * cell_px).ceil() as usize).min(h);
            if x0 >= x1 || y0 >= y1 {
                continue;
            }

            let mut err_sum = 0.0_f32;
            let mut count = 0usize;
            let mut best_err = -1.0_f32;
            let mut best_xy = (x0, y0);

            for py in y0..y1 {
                let row = py * w;
                for px in x0..x1 {
                    let idx = row + px;
                    if is_paper_pixel(img.rgb[idx], img.lum[idx]) {
                        continue;
                    }
                    let err = rgb_l2_dist(sim.rgb[idx], target_rgb[idx]);
                    err_sum += err;
                    count += 1;
                    if err > best_err {
                        best_err = err;
                        best_xy = (px, py);
                    }
                }
            }
            if count == 0 {
                continue;
            }
            let mean_err = err_sum / count as f32;
            if mean_err < pass.err_thresh && best_err < pass.err_thresh * 1.55 {
                continue;
            }

            let seed_idx = best_xy.1 * w + best_xy.0;
            let tgt = target_rgb[seed_idx];

            let (ink_color, sim_rgb) = if options.profile.supports_color() {
                let r = tgt[0].round().clamp(0.0, 255.0) as u8;
                let g = tgt[1].round().clamp(0.0, 255.0) as u8;
                let b = tgt[2].round().clamp(0.0, 255.0) as u8;
                (
                    InkColor::Rgba(Rgba::new(r, g, b, 254)),
                    [f32::from(r), f32::from(g), f32::from(b)],
                )
            } else {
                let lum = (0.2126 * tgt[0] + 0.7152 * tgt[1] + 0.0722 * tgt[2]) / 255.0;
                let resolved = DevicePalette::resolve_color(
                    options.profile,
                    options.wash_tool,
                    InkColor::Grayscale(lum),
                );
                let c = resolved.pen_color.rgb();
                let candidate = [f32::from(c.r), f32::from(c.g), f32::from(c.b)];
                if rgb_l2_dist(candidate, tgt) >= rgb_l2_dist(sim.rgb[seed_idx], tgt) * 0.98 {
                    continue;
                }
                (InkColor::Grayscale(lum), candidate)
            };

            let work_pts = trace_structure_stroke(
                best_xy.0 as f32 + 0.5,
                best_xy.1 as f32 + 0.5,
                sim_rgb,
                &target_rgb,
                img,
                sim,
                &structure,
                radius_px,
                pass.color_tol,
                pass.max_steps,
                !pass.band_ordered,
                &mut rng,
            );
            // Broad/medium passes (Pass 1..2) should lay graceful directional sweeps rather than
            // isolated circular dabs; fine/micro passes (Pass 3..5) may place short tapered dabs
            // for pupils, eyelids, nostrils, and foliage accents.
            let min_pts = if (1..=2).contains(&pass_idx) { 4 } else { 2 };
            if work_pts.len() < min_pts {
                continue;
            }

            // Build tapered per-point widths and pressures (feathered entry/exit + boundary pinch).
            let m = work_pts.len();
            let mut native_tapered = Vec::with_capacity(m);
            let mut sim_tapered = Vec::with_capacity(m);
            let probe_px = radius_px * 0.65;

            for (i, &(raw_fx, raw_fy)) in work_pts.iter().enumerate() {
                let t = i as f32 / (m - 1) as f32;
                // Clamp sin(t * PI) >= 0.0 so IEEE-754 PI.sin() < 0 never produces NaN!
                let bell = (t * PI).sin().max(0.0).powf(0.58);
                let prev = work_pts[i.saturating_sub(1)];
                let next = work_pts[(i + 1).min(m - 1)];
                let tangent = Vec2::new(next.0 - prev.0, next.1 - prev.1).normalized_or_x();

                let clearance = if pass.boundary_pinch {
                    boundary_clearance_factor(
                        &target_rgb,
                        w,
                        h,
                        raw_fx,
                        raw_fy,
                        tangent,
                        probe_px,
                        sim_rgb,
                        pass.color_tol,
                    )
                } else {
                    1.0
                };

                let w_scale = (pass.min_taper + (1.0 - pass.min_taper) * bell) * clearance;
                let pt_w_rm = (width_rm * w_scale).max(0.7);
                let pt_pressure = (pass.tip_pressure
                    + (pass.peak_pressure - pass.tip_pressure) * bell)
                    .clamp(0.18, 0.98);
                // Match remarkable-render's calibrated Paintbrush width & opacity response closely.
                let eff_radius_px =
                    (pt_w_rm * (0.25 + 0.95 * pt_pressure.powf(1.1)) * 0.5 * px_per_rm).max(0.5);
                let eff_alpha = (0.14 + 0.86 * pt_pressure.powf(0.65)).clamp(0.16, 0.98);
                let (fx, fy) = inset_work(raw_fx, raw_fy, eff_radius_px);

                native_tapered.push((
                    framing.work_to_native(fx, fy, w, h, canvas),
                    pt_w_rm,
                    pt_pressure,
                ));
                sim_tapered.push((fx, fy, eff_radius_px, eff_alpha));
            }

            if !pass.band_ordered
                && !opaque_stroke_improves_canvas(&sim_tapered, sim_rgb, &target_rgb, sim)
            {
                continue;
            }

            let _ = next_salt(stroke_salt);
            strokes.push(build_tapered_stroke(
                options.profile,
                options.wash_tool,
                ink_color,
                &native_tapered,
                thickness_scale,
                10.0,
            ));
            sim.paint_tapered_polyline(&sim_tapered, sim_rgb, false);
        }
    }

    Ok(strokes)
}

fn generate_washes(
    img: &WorkingImage,
    framing: &Framing,
    canvas: CanvasDimensions,
    options: &TraceOptions,
    sim: &mut SimCanvas,
    stroke_budget: usize,
    stroke_salt: &mut u64,
) -> Result<Vec<SynthesizedStroke>> {
    let w = img.width;
    let h = img.height;
    let n = w * h;
    if n == 0 || stroke_budget == 0 {
        return Ok(Vec::new());
    }

    let has_non_paper = (0..n).any(|i| !is_paper_pixel(img.rgb[i], img.lum[i]));
    if !has_non_paper {
        return Ok(Vec::new());
    }

    // Opaque brushes (Paintbrush, Marker, Calligraphy, Pencil, etc.) use the tapered SourceOver
    // gouache engine with full 24-bit Paper Pro BGRA color support.
    if !options.wash_tool.is_translucent() {
        return generate_opaque_painterly_washes(
            img,
            framing,
            canvas,
            options,
            sim,
            stroke_budget,
            stroke_salt,
        );
    }

    // Build e-ink-calibrated target RGB field: quantized regions for ColorWash (bold flat color
    // planes), continuous lifted color for Painterly (luminous Gallery 3 reflective tones).
    let base_target: Vec<[f32; 3]> = if options.preset == TracePreset::ColorWash {
        let (palette, labels) = quantize_wash_regions(img, options.profile, options.wash_colors);
        if palette.is_empty() {
            return Ok(Vec::new());
        }
        (0..n)
            .map(|i| match labels[i] {
                Some(ci) => {
                    let c = palette[ci];
                    if options.profile.supports_color() {
                        calibrate_for_eink([c.r, c.g, c.b])
                    } else {
                        [f32::from(c.r), f32::from(c.g), f32::from(c.b)]
                    }
                }
                None => PAPER_RGB,
            })
            .collect()
    } else if options.profile.supports_color() {
        img.rgb.iter().map(|&c| calibrate_for_eink(c)).collect()
    } else {
        img.lum
            .iter()
            .map(|&l| {
                let v = (l * 255.0).clamp(0.0, 255.0);
                [v, v, v]
            })
            .collect()
    };

    let scale_unit = (framing.bounds.width / 1500.0).clamp(0.45, 1.35);
    let px_per_rm = w as f32 / framing.bounds.width.max(1.0);
    let spacing_scale = (options.wash_spacing / 14.0).clamp(0.55, 2.2);

    // Subtractive watercolor glazing schedule (lightest-to-darkest, coarse-to-fine):
    // Long sweeping low-overlap base glazes + soft translucent refinement glazes eliminate
    // dark Multiply cap-overlap rings while converging smoothly to exact target reflectance.
    let passes: Vec<PainterPass> = if options.preset == TracePreset::ColorWash {
        vec![
            PainterPass {
                width_rm: 58.0 * scale_unit * spacing_scale,
                glaze_fraction: 0.52,
                max_alpha_u8: 92,
                grid_mult: 0.88,
                err_thresh: 10.0,
                overshoot_tol: 12.0,
                max_steps: 44,
                protect_neighbors: true,
            },
            PainterPass {
                width_rm: 34.0 * scale_unit * spacing_scale,
                glaze_fraction: 0.56,
                max_alpha_u8: 102,
                grid_mult: 0.86,
                err_thresh: 12.0,
                overshoot_tol: 12.0,
                max_steps: 32,
                protect_neighbors: true,
            },
            PainterPass {
                width_rm: 20.0 * scale_unit * spacing_scale,
                glaze_fraction: 0.65,
                max_alpha_u8: 118,
                grid_mult: 0.86,
                err_thresh: 14.0,
                overshoot_tol: 12.0,
                max_steps: 24,
                protect_neighbors: false,
            },
            PainterPass {
                width_rm: 11.0 * scale_unit * spacing_scale,
                glaze_fraction: 0.74,
                max_alpha_u8: 138,
                grid_mult: 0.88,
                err_thresh: 16.0,
                overshoot_tol: 14.0,
                max_steps: 18,
                protect_neighbors: false,
            },
            PainterPass {
                width_rm: 6.0 * scale_unit * spacing_scale,
                glaze_fraction: 0.82,
                max_alpha_u8: 160,
                grid_mult: 0.92,
                err_thresh: 20.0,
                overshoot_tol: 16.0,
                max_steps: 14,
                protect_neighbors: false,
            },
        ]
    } else {
        vec![
            PainterPass {
                width_rm: 60.0 * scale_unit * spacing_scale,
                glaze_fraction: 0.48,
                max_alpha_u8: 88,
                grid_mult: 0.88,
                err_thresh: 9.0,
                overshoot_tol: 10.0,
                max_steps: 48,
                protect_neighbors: true,
            },
            PainterPass {
                width_rm: 36.0 * scale_unit * spacing_scale,
                glaze_fraction: 0.54,
                max_alpha_u8: 98,
                grid_mult: 0.84,
                err_thresh: 11.0,
                overshoot_tol: 11.0,
                max_steps: 36,
                protect_neighbors: true,
            },
            PainterPass {
                width_rm: 22.0 * scale_unit * spacing_scale,
                glaze_fraction: 0.60,
                max_alpha_u8: 110,
                grid_mult: 0.84,
                err_thresh: 13.0,
                overshoot_tol: 12.0,
                max_steps: 28,
                protect_neighbors: true,
            },
            PainterPass {
                width_rm: 13.0 * scale_unit * spacing_scale,
                glaze_fraction: 0.68,
                max_alpha_u8: 128,
                grid_mult: 0.86,
                err_thresh: 15.0,
                overshoot_tol: 13.0,
                max_steps: 22,
                protect_neighbors: false,
            },
            PainterPass {
                width_rm: 7.5 * scale_unit * spacing_scale,
                glaze_fraction: 0.78,
                max_alpha_u8: 148,
                grid_mult: 0.90,
                err_thresh: 18.0,
                overshoot_tol: 15.0,
                max_steps: 16,
                protect_neighbors: false,
            },
            PainterPass {
                width_rm: 4.5 * scale_unit * spacing_scale,
                glaze_fraction: 0.86,
                max_alpha_u8: 175,
                grid_mult: 0.94,
                err_thresh: 22.0,
                overshoot_tol: 18.0,
                max_steps: 12,
                protect_neighbors: false,
            },
        ]
    };

    let mut rng = SeededRng::new(options.seed ^ 0x5741_5348);
    let mut strokes = Vec::new();

    for (pass_idx, pass) in passes.iter().enumerate() {
        if strokes.len() >= stroke_budget {
            break;
        }
        let width_rm = pass.width_rm.clamp(3.2, 96.0);
        let radius_px = (width_rm * 0.5 * px_per_rm).max(1.0);
        let blur_rad = if options.preset == TracePreset::ColorWash {
            (radius_px * 0.15).floor() as usize
        } else {
            (radius_px * 0.35).floor() as usize
        };
        let target_rgb = blur_rgb(&base_target, w, h, blur_rad);
        let (gx, gy) = blurred_lum_gradients(&target_rgb, w, h);

        let cell_px = (radius_px * pass.grid_mult * 2.0).max(2.0);
        let cols = ((w as f32) / cell_px).ceil().max(1.0) as usize;
        let rows = ((h as f32) / cell_px).ceil().max(1.0) as usize;
        let mut cells: Vec<(usize, usize)> = Vec::with_capacity(cols * rows);
        for cy in 0..rows {
            for cx in 0..cols {
                cells.push((cx, cy));
            }
        }
        shuffle_cells(&mut cells, &mut rng);

        let probe_r = if pass.protect_neighbors {
            (radius_px * 0.55).round() as isize
        } else {
            0
        };

        for (cx, cy) in cells {
            if strokes.len() >= stroke_budget {
                break;
            }
            let x0 = ((cx as f32) * cell_px).floor() as usize;
            let y0 = ((cy as f32) * cell_px).floor() as usize;
            let x1 = ((((cx + 1) as f32) * cell_px).ceil() as usize).min(w);
            let y1 = ((((cy + 1) as f32) * cell_px).ceil() as usize).min(h);
            if x0 >= x1 || y0 >= y1 {
                continue;
            }

            let mut def_sum = 0.0_f32;
            let mut count = 0usize;
            let mut best_def = -1.0_f32;
            let mut best_xy = (x0, y0);

            for py in y0..y1 {
                let row = py * w;
                for px in x0..x1 {
                    let idx = row + px;
                    if is_paper_pixel(img.rgb[idx], img.lum[idx]) {
                        continue;
                    }
                    let def = subtractive_deficit(sim.rgb[idx], target_rgb[idx]);
                    def_sum += def;
                    count += 1;
                    if def > best_def {
                        best_def = def;
                        best_xy = (px, py);
                    }
                }
            }
            if count == 0 {
                continue;
            }
            let mean_def = def_sum / count as f32;
            if mean_def < pass.err_thresh && best_def < pass.err_thresh * 1.65 {
                continue;
            }

            let seed_idx = best_xy.1 * w + best_xy.0;
            let cur_rgb = sim.rgb[seed_idx];
            let safe_tgt = if options.preset == TracePreset::ColorWash && !pass.protect_neighbors {
                base_target[seed_idx]
            } else {
                protected_target_rgb(&target_rgb, w, h, best_xy.0, best_xy.1, probe_r)
            };

            let (ink_color, sim_rgb, sim_alpha) = if options.profile.supports_color() {
                let Some(([r, g, b], a)) = solve_subtractive_glaze(
                    cur_rgb,
                    safe_tgt,
                    pass.glaze_fraction,
                    pass.max_alpha_u8,
                ) else {
                    continue;
                };
                (
                    InkColor::Rgba(Rgba::new(r, g, b, a)),
                    [f32::from(r), f32::from(g), f32::from(b)],
                    f32::from(a) / 255.0,
                )
            } else {
                let lum =
                    (0.2126 * safe_tgt[0] + 0.7152 * safe_tgt[1] + 0.0722 * safe_tgt[2]) / 255.0;
                let resolved = DevicePalette::resolve_color(
                    options.profile,
                    options.wash_tool,
                    InkColor::Grayscale(lum),
                );
                if resolved.pen_color == NamedColor::White.pen_color() {
                    continue;
                }
                let rgb = resolved.pen_color.rgb();
                let a = match options.wash_tool {
                    BrushTool::Highlighter => 0.35_f32,
                    _ => 0.16_f32,
                };
                let candidate = [f32::from(rgb.r), f32::from(rgb.g), f32::from(rgb.b)];
                let after = apply_multiply_rgb(cur_rgb, candidate, a);
                if rgb_l2_dist(after, safe_tgt) >= rgb_l2_dist(cur_rgb, safe_tgt) {
                    continue;
                }
                (InkColor::Grayscale(lum), candidate, a)
            };

            let work_pts = trace_subtractive_glaze_stroke(
                best_xy.0 as f32 + 0.5,
                best_xy.1 as f32 + 0.5,
                sim_rgb,
                sim_alpha,
                &target_rgb,
                img,
                sim,
                &gx,
                &gy,
                radius_px,
                pass.overshoot_tol,
                pass.max_steps,
                &mut rng,
            );

            let native_pts: Vec<Vec2> = work_pts
                .iter()
                .map(|&(fx, fy)| framing.work_to_native(fx, fy, w, h, canvas))
                .collect();

            let taper = if options.wash_tool == BrushTool::Shader {
                TaperEnvelope::symmetric(0.14, 0.35)
            } else {
                TaperEnvelope::none()
            };
            let brush = BrushConfig::preset(options.wash_tool)
                .color(ink_color)
                .base_width(width_rm)
                .spacing((width_rm * 0.45).clamp(4.0, 28.0))
                .pressure(DynamicsCurve::bell(0.55, 0.90, 0.5))
                .taper(taper)
                .jitter(JitterConfig::none())
                .seed(options.seed ^ 0x5741_5348 ^ (pass_idx as u64));

            strokes.push(brush.synthesize_polyline(
                options.profile,
                &native_pts,
                next_salt(stroke_salt),
            )?);
            sim.paint_polyline(&work_pts, radius_px, sim_rgb, sim_alpha, true);
        }
    }

    Ok(strokes)
}

// ---------------------------------------------------------------------------
// Stage 2: Tonal massing & expressive shading (`shading` layer)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn generate_shading(
    img: &WorkingImage,
    fields: &ImageFields,
    framing: &Framing,
    canvas: CanvasDimensions,
    options: &TraceOptions,
    sim: &mut SimCanvas,
    stroke_budget: usize,
    stroke_salt: &mut u64,
) -> Result<Vec<SynthesizedStroke>> {
    if stroke_budget == 0 {
        return Ok(Vec::new());
    }

    // When `washes` is disabled (e.g. PencilSketch on rM2 or PaperPro), build rich multi-scale
    // tonal values with graphite/ink brushwork onto SimCanvas so dark silhouettes & midtones have
    // real mass and depth instead of sparse wispy scribbles.
    if !options.enable_washes {
        return generate_tonal_sketch_shading(
            img,
            fields,
            framing,
            canvas,
            options,
            sim,
            stroke_budget,
            stroke_salt,
        );
    }

    // When `washes` is enabled (Painterly), reinforce remaining dark shadow planes. When opaque
    // 24-bit color washes are active on a color profile, compare against calibrated target colors
    // and paint color-matched deep shadow pigments (so warm umber/mahogany cloth stays rich
    // brown instead of getting harsh pure-black scribbles).
    let w = img.width;
    let h = img.height;
    let scale_unit = (framing.bounds.width / 1500.0).clamp(0.45, 1.35);
    let px_per_rm = w as f32 / framing.bounds.width.max(1.0);
    let mut rng = SeededRng::new(options.seed ^ 0x5348_4144);
    let mut strokes = Vec::new();
    let color_matched_shadows =
        !options.wash_tool.is_translucent() && options.profile.supports_color();

    let target_rgb: Vec<[f32; 3]> = if color_matched_shadows {
        img.rgb
            .iter()
            .map(|&c| calibrate_opaque_for_eink(c))
            .collect()
    } else {
        img.lum
            .iter()
            .map(|&l| {
                let v = l * 255.0;
                [v, v, v]
            })
            .collect()
    };
    let target_lum: Vec<f32> = if color_matched_shadows {
        target_rgb
            .iter()
            .map(|c| (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255.0)
            .collect()
    } else {
        img.lum.clone()
    };

    let shadow_cutoff = options.shading_highlight_cutoff.min(0.32);
    let passes: [(f32, f32, f32, usize); 3] = [
        (14.5 * scale_unit, shadow_cutoff, 0.72, 12),
        (7.5 * scale_unit, shadow_cutoff * 0.82, 0.80, 10),
        (4.0 * scale_unit, shadow_cutoff * 0.65, 0.88, 9),
    ];

    let structure = StructureField::from_rgb(&target_rgb, w, h, 3);
    let thickness_scale = options.shading_tool.default_thickness_scale();

    for &(width_rm, lum_max, grid_mult, max_steps) in
        passes.iter().take(options.shading_levels.min(3))
    {
        if strokes.len() >= stroke_budget || lum_max <= 0.02 {
            break;
        }
        let radius_px = (width_rm * 0.5 * px_per_rm).max(0.85);
        let cell_px = (radius_px * grid_mult * 2.0).max(2.2);
        let cols = ((w as f32) / cell_px).ceil().max(1.0) as usize;
        let rows = ((h as f32) / cell_px).ceil().max(1.0) as usize;
        let mut cells: Vec<(usize, usize)> = Vec::with_capacity(cols * rows);
        for cy in 0..rows {
            for cx in 0..cols {
                cells.push((cx, cy));
            }
        }
        shuffle_cells(&mut cells, &mut rng);

        for (cx, cy) in cells {
            if strokes.len() >= stroke_budget {
                break;
            }
            let x0 = ((cx as f32) * cell_px).floor() as usize;
            let y0 = ((cy as f32) * cell_px).floor() as usize;
            let x1 = ((((cx + 1) as f32) * cell_px).ceil() as usize).min(w);
            let y1 = ((((cy + 1) as f32) * cell_px).ceil() as usize).min(h);
            if x0 >= x1 || y0 >= y1 {
                continue;
            }

            let mut best_deficit = 0.0_f32;
            let mut best_xy = (x0, y0);
            for py in y0..y1 {
                let row = py * w;
                for px in x0..x1 {
                    let idx = row + px;
                    let tgt_l = target_lum[idx];
                    if tgt_l >= lum_max {
                        continue;
                    }
                    let sim_l = sim.pixel_lum(px, py);
                    let deficit = (sim_l - tgt_l).max(0.0);
                    if deficit > best_deficit {
                        best_deficit = deficit;
                        best_xy = (px, py);
                    }
                }
            }

            if best_deficit < 0.08 {
                continue;
            }

            let seed_idx = best_xy.1 * w + best_xy.0;
            let tgt_l = target_lum[seed_idx];
            let tgt_c = target_rgb[seed_idx];
            let (ink_color, sim_rgb) = if color_matched_shadows {
                let r = tgt_c[0].round().clamp(0.0, 255.0) as u8;
                let g = tgt_c[1].round().clamp(0.0, 255.0) as u8;
                let b = tgt_c[2].round().clamp(0.0, 255.0) as u8;
                (
                    InkColor::Rgba(Rgba::new(r, g, b, 254)),
                    [f32::from(r), f32::from(g), f32::from(b)],
                )
            } else {
                (InkColor::Named(NamedColor::Black), [10.0, 10.0, 10.0])
            };
            let work_pts = trace_structure_stroke(
                best_xy.0 as f32 + 0.5,
                best_xy.1 as f32 + 0.5,
                tgt_c,
                &target_rgb,
                img,
                sim,
                &structure,
                radius_px,
                if color_matched_shadows { 24.0 } else { 32.0 },
                max_steps,
                color_matched_shadows,
                &mut rng,
            );
            // Keep opaque shadow strokes strictly inside dark shadow regions.
            let dark_pts: Vec<(f32, f32)> = work_pts
                .into_iter()
                .filter(|&(fx, fy)| {
                    let ix = (fx.floor() as isize).clamp(0, (w - 1) as isize) as usize;
                    let iy = (fy.floor() as isize).clamp(0, (h - 1) as isize) as usize;
                    target_lum[iy * w + ix] < lum_max + 0.03
                })
                .collect();
            if dark_pts.len() < 2 {
                continue;
            }

            let darkness = ((lum_max - tgt_l) / lum_max.max(0.05)).clamp(0.0, 1.0);
            let peak_p = (0.76 + 0.22 * darkness).clamp(0.64, 0.98);
            let m = dark_pts.len();
            let mut native_tapered = Vec::with_capacity(m);
            let mut sim_tapered = Vec::with_capacity(m);
            let clamped_w = width_rm.clamp(2.2, 18.0);
            for (i, &(fx, fy)) in dark_pts.iter().enumerate() {
                let t = i as f32 / (m - 1) as f32;
                let bell = (t * PI).sin().max(0.0).powf(0.65);
                let w_pt = (clamped_w * (0.16 + 0.84 * bell)).max(0.8);
                let p_pt = (0.28 + (peak_p - 0.28) * bell).clamp(0.20, 0.98);
                let eff_r = (w_pt * (0.25 + 0.95 * p_pt.powf(1.1)) * 0.5 * px_per_rm).max(0.45);
                let eff_a = (0.14 + 0.86 * p_pt.powf(0.65)).clamp(0.18, 0.98);
                native_tapered.push((framing.work_to_native(fx, fy, w, h, canvas), w_pt, p_pt));
                sim_tapered.push((fx, fy, eff_r, eff_a));
            }
            if color_matched_shadows
                && !opaque_stroke_improves_canvas(&sim_tapered, sim_rgb, &target_rgb, sim)
            {
                continue;
            }

            let _ = next_salt(stroke_salt);
            strokes.push(build_tapered_stroke(
                options.profile,
                options.shading_tool,
                ink_color,
                &native_tapered,
                thickness_scale,
                11.0,
            ));
            sim.paint_tapered_polyline(&sim_tapered, sim_rgb, false);
        }
    }

    // If opaque washes already covered the image so accurately that no large luminance deficits
    // remain, reinforce the deepest shadow contours with subtle color-matched shadow strokes so
    // the `shading` layer still provides separable tonal depth on dark regions.
    if strokes.is_empty() && shadow_cutoff > 0.02 {
        let width_rm = (6.5 * scale_unit).clamp(2.2, 12.0);
        let radius_px = (width_rm * 0.5 * px_per_rm).max(0.85);
        let cell_px = (radius_px * 2.2).max(3.0);
        let cols = ((w as f32) / cell_px).ceil().max(1.0) as usize;
        let rows = ((h as f32) / cell_px).ceil().max(1.0) as usize;
        let fallback_cap = stroke_budget.min(32);
        let lum_limit = shadow_cutoff * 0.85;
        'fallback: for cy in 0..rows {
            for cx in 0..cols {
                if strokes.len() >= fallback_cap {
                    break 'fallback;
                }
                let x0 = ((cx as f32) * cell_px).floor() as usize;
                let y0 = ((cy as f32) * cell_px).floor() as usize;
                let x1 = ((((cx + 1) as f32) * cell_px).ceil() as usize).min(w);
                let y1 = ((((cy + 1) as f32) * cell_px).ceil() as usize).min(h);
                let mut darkest = lum_limit;
                let mut best_xy = None;
                for py in y0..y1 {
                    let row = py * w;
                    for px in x0..x1 {
                        let l = target_lum[row + px];
                        if l < darkest {
                            darkest = l;
                            best_xy = Some((px, py));
                        }
                    }
                }
                let Some((bx, by)) = best_xy else {
                    continue;
                };
                let seed_idx = by * w + bx;
                let tgt_c = target_rgb[seed_idx];
                let (ink_color, sim_rgb) = if color_matched_shadows {
                    let r = tgt_c[0].round().clamp(0.0, 255.0) as u8;
                    let g = tgt_c[1].round().clamp(0.0, 255.0) as u8;
                    let b = tgt_c[2].round().clamp(0.0, 255.0) as u8;
                    (
                        InkColor::Rgba(Rgba::new(r, g, b, 254)),
                        [f32::from(r), f32::from(g), f32::from(b)],
                    )
                } else {
                    (InkColor::Named(NamedColor::Black), [10.0, 10.0, 10.0])
                };
                let work_pts = trace_structure_stroke(
                    bx as f32 + 0.5,
                    by as f32 + 0.5,
                    tgt_c,
                    &target_rgb,
                    img,
                    sim,
                    &structure,
                    radius_px,
                    24.0,
                    8,
                    false,
                    &mut rng,
                );
                let dark_pts: Vec<(f32, f32)> = work_pts
                    .into_iter()
                    .filter(|&(fx, fy)| {
                        let ix = (fx.floor() as isize).clamp(0, (w - 1) as isize) as usize;
                        let iy = (fy.floor() as isize).clamp(0, (h - 1) as isize) as usize;
                        target_lum[iy * w + ix] < lum_limit + 0.04
                    })
                    .collect();
                if dark_pts.len() < 2 {
                    continue;
                }
                let m = dark_pts.len();
                let mut native_tapered = Vec::with_capacity(m);
                let mut sim_tapered = Vec::with_capacity(m);
                for (i, &(fx, fy)) in dark_pts.iter().enumerate() {
                    let t = i as f32 / (m - 1) as f32;
                    let bell = (t * PI).sin().max(0.0).powf(0.65);
                    let w_pt = (width_rm * (0.16 + 0.84 * bell)).max(0.8);
                    let p_pt = (0.24 + 0.52 * bell).clamp(0.20, 0.80);
                    let eff_r = (w_pt * (0.25 + 0.95 * p_pt.powf(1.1)) * 0.5 * px_per_rm).max(0.45);
                    let eff_a = (0.14 + 0.86 * p_pt.powf(0.65)).clamp(0.18, 0.85);
                    native_tapered.push((framing.work_to_native(fx, fy, w, h, canvas), w_pt, p_pt));
                    sim_tapered.push((fx, fy, eff_r, eff_a));
                }
                let _ = next_salt(stroke_salt);
                strokes.push(build_tapered_stroke(
                    options.profile,
                    options.shading_tool,
                    ink_color,
                    &native_tapered,
                    thickness_scale,
                    11.0,
                ));
                sim.paint_tapered_polyline(&sim_tapered, sim_rgb, false);
            }
        }
    }

    let _ = fields;
    Ok(strokes)
}

#[allow(clippy::too_many_arguments)]
fn generate_tonal_sketch_shading(
    img: &WorkingImage,
    fields: &ImageFields,
    framing: &Framing,
    canvas: CanvasDimensions,
    options: &TraceOptions,
    sim: &mut SimCanvas,
    stroke_budget: usize,
    stroke_salt: &mut u64,
) -> Result<Vec<SynthesizedStroke>> {
    let w = img.width;
    let h = img.height;
    let scale_unit = (framing.bounds.width / 1500.0).clamp(0.45, 1.35);
    let px_per_rm = w as f32 / framing.bounds.width.max(1.0);
    let cutoff = options.shading_highlight_cutoff;
    let mut rng = SeededRng::new(options.seed ^ 0x5348_4144);
    let mut strokes = Vec::new();

    // Multi-scale tonal graphite brushwork: broad soft graphite shading -> medium form modeling
    // -> dense dark shadow strokes so charcoal/pencil sketches have real tonal contrast from
    // deep black pine/rock masses through misty mid-greys to untouched bright paper highlights.
    let gray_base: Vec<[f32; 3]> = img
        .lum
        .iter()
        .map(|&l| {
            let v = (l * 255.0).clamp(0.0, 255.0);
            [v, v, v]
        })
        .collect();

    struct SketchPass {
        width_rm: f32,
        lum_max: f32,
        grid_mult: f32,
        err_thresh: f32,
        color_tol: f32,
        max_steps: usize,
        use_brush: BrushTool,
    }

    let spacing_scale = (options.shading_spacing / 14.0).clamp(0.55, 2.2);
    // Keep Pencil widths aligned with Pencil's real rendered width range (up to ~18 native units)
    // so SimCanvas matches rendered stroke coverage without sausage gaps.
    let mut passes = vec![
        SketchPass {
            width_rm: 17.5 * scale_unit * spacing_scale,
            lum_max: cutoff,
            grid_mult: 0.58,
            err_thresh: 0.04,
            color_tol: 42.0,
            max_steps: 14,
            use_brush: options.shading_tool,
        },
        SketchPass {
            width_rm: 11.0 * scale_unit * spacing_scale,
            lum_max: cutoff * 0.88,
            grid_mult: 0.68,
            err_thresh: 0.055,
            color_tol: 34.0,
            max_steps: 12,
            use_brush: options.shading_tool,
        },
        SketchPass {
            width_rm: 6.5 * scale_unit * spacing_scale,
            lum_max: cutoff * 0.68,
            grid_mult: 0.76,
            err_thresh: 0.065,
            color_tol: 30.0,
            max_steps: 10,
            use_brush: options.shading_tool,
        },
        SketchPass {
            width_rm: 3.6 * scale_unit * spacing_scale,
            lum_max: cutoff * 0.44,
            grid_mult: 0.84,
            err_thresh: 0.075,
            color_tol: 28.0,
            max_steps: 9,
            use_brush: options.shading_tool,
        },
    ];
    if options.shading_levels < 3 {
        passes.truncate(options.shading_levels.max(1) + 1);
    }

    let _ = fields;
    for (pass_idx, pass) in passes.iter().enumerate() {
        if strokes.len() >= stroke_budget || pass.lum_max <= 0.02 {
            break;
        }
        let width_rm = pass.width_rm.clamp(2.4, 48.0);
        let radius_px = (width_rm * 0.5 * px_per_rm).max(0.9);
        let blur_rad = (radius_px * 0.35).floor() as usize;
        let target_rgb = blur_rgb(&gray_base, w, h, blur_rad);
        let (gx, gy) = blurred_lum_gradients(&target_rgb, w, h);

        let cell_px = (radius_px * pass.grid_mult * 2.0).max(2.2);
        let cols = ((w as f32) / cell_px).ceil().max(1.0) as usize;
        let rows = ((h as f32) / cell_px).ceil().max(1.0) as usize;
        let mut cells: Vec<(usize, usize)> = Vec::with_capacity(cols * rows);
        for cy in 0..rows {
            for cx in 0..cols {
                cells.push((cx, cy));
            }
        }
        shuffle_cells(&mut cells, &mut rng);

        for (cx, cy) in cells {
            if strokes.len() >= stroke_budget {
                break;
            }
            let x0 = ((cx as f32) * cell_px).floor() as usize;
            let y0 = ((cy as f32) * cell_px).floor() as usize;
            let x1 = ((((cx + 1) as f32) * cell_px).ceil() as usize).min(w);
            let y1 = ((((cy + 1) as f32) * cell_px).ceil() as usize).min(h);
            if x0 >= x1 || y0 >= y1 {
                continue;
            }

            let mut best_deficit = 0.0_f32;
            let mut best_xy = (x0, y0);
            for py in y0..y1 {
                let row = py * w;
                for px in x0..x1 {
                    let idx = row + px;
                    let tgt_l = target_rgb[idx][0] / 255.0;
                    if tgt_l >= pass.lum_max || is_paper_pixel(img.rgb[idx], img.lum[idx]) {
                        continue;
                    }
                    let sim_l = sim.pixel_lum(px, py);
                    let deficit = sim_l - tgt_l;
                    if deficit > best_deficit {
                        best_deficit = deficit;
                        best_xy = (px, py);
                    }
                }
            }
            if best_deficit < pass.err_thresh {
                continue;
            }

            let seed_idx = best_xy.1 * w + best_xy.0;
            let tgt_l = (target_rgb[seed_idx][0] / 255.0).clamp(0.0, 1.0);
            let target_color = [tgt_l * 255.0; 3];

            let work_pts = trace_curved_brush_stroke(
                best_xy.0 as f32 + 0.5,
                best_xy.1 as f32 + 0.5,
                target_color,
                &target_rgb,
                img,
                sim,
                &gx,
                &gy,
                radius_px,
                pass.color_tol,
                pass.max_steps,
                &mut rng,
            );
            // Keep strokes strictly inside the non-highlight zone so highlight areas stay clean paper.
            let filtered_pts: Vec<(f32, f32)> = work_pts
                .into_iter()
                .filter(|&(fx, fy)| {
                    let c = sample_rgb_nearest(&target_rgb, w, h, fx, fy);
                    c[0] / 255.0 < pass.lum_max
                })
                .collect();
            if filtered_pts.len() < 2 {
                continue;
            }

            let native_pts: Vec<Vec2> = filtered_pts
                .iter()
                .map(|&(fx, fy)| framing.work_to_native(fx, fy, w, h, canvas))
                .collect();

            // Select grayscale ink and pressure calibrated to bridge the luminance gap without
            // overshooting bright midtones.
            let sim_l = sim.pixel_lum(best_xy.0, best_xy.1).max(0.05);
            let (ink_color, ink_lum, pressure) = if tgt_l < 0.28 {
                let needed_a = ((sim_l - tgt_l) / sim_l).clamp(0.35, 0.96);
                (
                    InkColor::Named(NamedColor::Black),
                    0.0_f32,
                    needed_a.clamp(0.55, 0.98),
                )
            } else if tgt_l < 0.56 {
                let needed_a = ((sim_l - tgt_l) / sim_l).clamp(0.20, 0.78);
                (
                    InkColor::Named(NamedColor::Black),
                    0.0_f32,
                    (needed_a * 0.82).clamp(0.24, 0.78),
                )
            } else {
                let ink_l = 125.0 / 255.0;
                let denom = (sim_l - ink_l).max(0.08);
                let needed_a = ((sim_l - tgt_l) / denom).clamp(0.16, 0.65);
                (
                    InkColor::Named(NamedColor::GrayOverlap),
                    ink_l,
                    (needed_a * 0.72).clamp(0.18, 0.65),
                )
            };

            let brush = BrushConfig::preset(pass.use_brush)
                .color(ink_color)
                .base_width(width_rm)
                .pressure(DynamicsCurve::bell(
                    (pressure * 0.78).max(0.14),
                    pressure,
                    0.5,
                ))
                .spacing((width_rm * 0.45).clamp(3.0, 14.0))
                .taper(TaperEnvelope::symmetric(0.12, 0.52))
                .jitter(JitterConfig::subtle())
                .seed(options.seed ^ 0x4841_5443 ^ (pass_idx as u64));

            strokes.push(brush.synthesize_polyline(
                options.profile,
                &native_pts,
                next_salt(stroke_salt),
            )?);

            let eff_alpha = (0.14 + 0.78 * pressure.powf(1.15)).clamp(0.10, 0.92);
            let ink_v = ink_lum * 255.0;
            sim.paint_polyline(
                &filtered_pts,
                radius_px,
                [ink_v, ink_v, ink_v],
                eff_alpha,
                false,
            );
        }
    }

    Ok(strokes)
}

// ---------------------------------------------------------------------------
// Stage 3: Crisp edge & contour linework (`linework` layer)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn generate_linework(
    img: &WorkingImage,
    fields: &ImageFields,
    framing: &Framing,
    canvas: CanvasDimensions,
    options: &TraceOptions,
    sim: &mut SimCanvas,
    stroke_budget: usize,
    stroke_salt: &mut u64,
) -> Result<Vec<SynthesizedStroke>> {
    let w = img.width;
    let h = img.height;
    if w < 3 || h < 3 || stroke_budget == 0 {
        return Ok(Vec::new());
    }

    let nms = non_maximum_suppression(fields, w, h);
    let high = options.edge_threshold;
    let low = high * 0.45;
    let mut edge_mask = hysteresis_threshold(&nms, w, h, high, low);
    zhang_suen_thin(&mut edge_mask, w, h);

    let mut contours = trace_centerlines(&edge_mask, &fields.mag, w, h, options.min_contour_pixels);
    // Prioritize longer, stronger contours first so tight budgets keep primary silhouettes.
    contours.sort_by_key(|a| std::cmp::Reverse(a.len()));

    let color = options
        .linework_color
        .unwrap_or(InkColor::Named(NamedColor::Black));
    let mut base_brush = BrushConfig::preset(options.linework_tool)
        .color(color)
        .taper(TaperEnvelope::symmetric(0.22, 0.16))
        .seed(options.seed ^ 0x4C49_4E45);
    if options.preset == TracePreset::Painterly {
        base_brush = base_brush.base_width(3.4);
    }

    let expressive = matches!(
        options.linework_tool,
        BrushTool::Calligraphy | BrushTool::Paintbrush
    );
    let mag_norm_scale = (high * 2.5).max(0.5);

    // In Painterly mode with default black ink, restrict ink contours to genuine deep foreground
    // silhouettes (pine tree, rocky cliff, foreground ferns) so suns, clouds, and mid-teal
    // mountain ridges stay completely free of cartoon outlines.
    let filter_dark_silhouettes = options.preset == TracePreset::Painterly
        && options.linework_color.is_none()
        && img.lum.iter().any(|&l| l < 0.20);

    let min_local_lum = |fx: f32, fy: f32| -> f32 {
        let cx = (fx.floor() as isize).clamp(0, (w - 1) as isize);
        let cy = (fy.floor() as isize).clamp(0, (h - 1) as isize);
        let mut lo = 1.0_f32;
        for dy in -1isize..=1 {
            let ny = (cy + dy).clamp(0, (h - 1) as isize) as usize;
            let row = ny * w;
            for dx in -1isize..=1 {
                let nx = (cx + dx).clamp(0, (w - 1) as isize) as usize;
                lo = lo.min(img.lum[row + nx]);
            }
        }
        lo
    };

    let color_matched_painterly = options.preset == TracePreset::Painterly
        && options.linework_color.is_none()
        && options.profile.supports_color();
    let cal_rgb: Vec<[f32; 3]> = if color_matched_painterly {
        img.rgb
            .iter()
            .map(|&c| calibrate_opaque_for_eink(c))
            .collect()
    } else {
        Vec::new()
    };
    let cal_lum: Vec<f32> = if color_matched_painterly {
        cal_rgb
            .iter()
            .map(|c| (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255.0)
            .collect()
    } else {
        Vec::new()
    };

    let mut strokes = Vec::new();
    let contour_cap = if options.preset == TracePreset::Painterly {
        (stroke_budget * 2) / 5
    } else {
        stroke_budget
    };

    for raw_contour in contours {
        if strokes.len() >= contour_cap {
            break;
        }
        if filter_dark_silhouettes {
            let dark_hits = raw_contour
                .iter()
                .filter(|&&(fx, fy)| min_local_lum(fx, fy) < 0.18)
                .count();
            if dark_hits * 3 < raw_contour.len() * 2 {
                continue;
            }
        }
        let smoothed_work = smooth_contour_work(&raw_contour);
        let canvas_pts: Vec<Vec2> = smoothed_work
            .iter()
            .map(|&(fx, fy)| framing.work_to_native(fx, fy, w, h, canvas))
            .collect();

        let simplified = if options.simplify_tolerance <= 0.0 {
            canvas_pts
        } else if options.curvature_weight == 0.0 {
            simplify_polyline_rdp(&canvas_pts, options.simplify_tolerance)?
        } else {
            simplify_polyline_adaptive(
                &canvas_pts,
                options.simplify_tolerance,
                options.curvature_weight,
            )?
        };

        if simplified.len() < 2 {
            continue;
        }

        let contour_brush = if color_matched_painterly {
            let mut sum = [0.0_f32; 3];
            let mut cnt = 0usize;
            for &(fx, fy) in &raw_contour {
                let cx = (fx.floor() as isize).clamp(0, (w - 1) as isize);
                let cy = (fy.floor() as isize).clamp(0, (h - 1) as isize);
                let mut best_l = 2.0_f32;
                let mut best_c = [10.0_f32; 3];
                for dy in -1isize..=1 {
                    let ny = (cy + dy).clamp(0, (h - 1) as isize) as usize;
                    let row = ny * w;
                    for dx in -1isize..=1 {
                        let nx = (cx + dx).clamp(0, (w - 1) as isize) as usize;
                        let idx = row + nx;
                        let l = cal_lum[idx];
                        if l < best_l {
                            best_l = l;
                            best_c = cal_rgb[idx];
                        }
                    }
                }
                sum[0] += best_c[0];
                sum[1] += best_c[1];
                sum[2] += best_c[2];
                cnt += 1;
            }
            let denom = cnt.max(1) as f32;
            let r = (sum[0] / denom * 0.85).round().clamp(0.0, 255.0) as u8;
            let g = (sum[1] / denom * 0.85).round().clamp(0.0, 255.0) as u8;
            let b = (sum[2] / denom * 0.85).round().clamp(0.0, 255.0) as u8;
            base_brush
                .clone()
                .color(InkColor::Rgba(Rgba::new(r, g, b, 254)))
        } else {
            base_brush.clone()
        };

        let sampled = resample_polyline(&simplified, contour_brush.spacing)?;
        let mut stroke =
            contour_brush.synthesize_sampled(options.profile, &sampled, next_salt(stroke_salt))?;

        // Modulate per-point pressure and width using local edge strength, curvature, and
        // smooth entry/exit tapering so contours read as hand-inked calligraphic strokes.
        let m = sampled.len().max(2);
        for (idx, (sample, pt)) in sampled
            .iter()
            .zip(stroke.line.points.iter_mut())
            .enumerate()
        {
            let edge_strength = framing
                .native_to_work(sample.position, w, h)
                .map(|(fx, fy)| sample_bilinear(&fields.mag, w, h, fx, fy) / mag_norm_scale)
                .unwrap_or(0.5)
                .clamp(0.0, 1.0);
            let curv = (sample.turn_angle / FRAC_PI_2).clamp(0.0, 1.0);
            let t = idx as f32 / (m - 1) as f32;
            let end_taper = if expressive {
                0.22 + 0.78 * (t * PI).sin().max(0.0).powf(0.45)
            } else {
                1.0
            };

            let orig_pressure = f32::from(pt.pressure) / 255.0;
            let orig_width = f32::from(pt.width) * 0.25;

            let strength_p = 0.72 + 0.46 * edge_strength;
            let curv_p = if expressive {
                0.92 + 0.26 * curv
            } else {
                0.95 + 0.12 * curv
            };
            let strength_w = 0.76 + 0.38 * edge_strength;
            let curv_w = if expressive {
                0.88 + 0.36 * curv
            } else {
                0.96 + 0.10 * curv
            };

            pt.pressure = quantize_pressure((orig_pressure * strength_p * curv_p).clamp(0.15, 1.0));
            pt.width = quantize_width((orig_width * strength_w * curv_w * end_taper).max(0.5));
        }

        strokes.push(stroke);
    }

    // In Painterly mode, add crisp tapered dark-ink flicks for fine deep silhouettes
    // (pine needles, fern fronds, cliff cracks) that still show light gaps on SimCanvas.
    if options.preset == TracePreset::Painterly && strokes.len() < stroke_budget {
        let scale_unit = (framing.bounds.width / 1500.0).clamp(0.45, 1.35);
        let px_per_rm = w as f32 / framing.bounds.width.max(1.0);
        let accent_width_rm = (3.4 * scale_unit).clamp(1.8, 6.0);
        let radius_px = (accent_width_rm * 0.5 * px_per_rm).max(0.75);
        let cell_px = (radius_px * 2.1).max(2.0);
        let cols = ((w as f32) / cell_px).ceil().max(1.0) as usize;
        let rows = ((h as f32) / cell_px).ceil().max(1.0) as usize;
        let mut cells: Vec<(usize, usize)> = Vec::with_capacity(cols * rows);
        for cy in 0..rows {
            for cx in 0..cols {
                cells.push((cx, cy));
            }
        }
        let mut rng = SeededRng::new(options.seed ^ 0x494E_4B41);
        shuffle_cells(&mut cells, &mut rng);

        let fallback_dark_rgb: Vec<[f32; 3]> = if color_matched_painterly {
            Vec::new()
        } else {
            img.lum
                .iter()
                .map(|&l| {
                    let v = l * 255.0;
                    [v, v, v]
                })
                .collect()
        };
        let flick_target_rgb: &[[f32; 3]] = if color_matched_painterly {
            &cal_rgb
        } else {
            &fallback_dark_rgb
        };
        let flick_target_lum: &[f32] = if color_matched_painterly {
            &cal_lum
        } else {
            &img.lum
        };
        let structure = StructureField::from_rgb(flick_target_rgb, w, h, 2);
        let thickness_scale = options.linework_tool.default_thickness_scale();

        for (cx, cy) in cells {
            if strokes.len() >= stroke_budget {
                break;
            }
            let x0 = ((cx as f32) * cell_px).floor() as usize;
            let y0 = ((cy as f32) * cell_px).floor() as usize;
            let x1 = ((((cx + 1) as f32) * cell_px).ceil() as usize).min(w);
            let y1 = ((((cy + 1) as f32) * cell_px).ceil() as usize).min(h);
            if x0 >= x1 || y0 >= y1 {
                continue;
            }
            let mut best_deficit = 0.0_f32;
            let mut best_xy = (x0, y0);
            for py in y0..y1 {
                let row = py * w;
                for px in x0..x1 {
                    let idx = row + px;
                    let tgt_l = flick_target_lum[idx];
                    if tgt_l >= 0.16 {
                        continue;
                    }
                    let deficit = sim.pixel_lum(px, py) - tgt_l;
                    if deficit > best_deficit {
                        best_deficit = deficit;
                        best_xy = (px, py);
                    }
                }
            }
            if best_deficit < 0.09 {
                continue;
            }
            let seed_idx = best_xy.1 * w + best_xy.0;
            let tgt_c = flick_target_rgb[seed_idx];
            let (flick_color, sim_rgb) = if color_matched_painterly {
                let r = tgt_c[0].round().clamp(0.0, 255.0) as u8;
                let g = tgt_c[1].round().clamp(0.0, 255.0) as u8;
                let b = tgt_c[2].round().clamp(0.0, 255.0) as u8;
                (
                    InkColor::Rgba(Rgba::new(r, g, b, 254)),
                    [f32::from(r), f32::from(g), f32::from(b)],
                )
            } else {
                (color, [10.0, 10.0, 10.0])
            };
            let work_pts = trace_structure_stroke(
                best_xy.0 as f32 + 0.5,
                best_xy.1 as f32 + 0.5,
                sim_rgb,
                flick_target_rgb,
                img,
                sim,
                &structure,
                radius_px,
                if color_matched_painterly { 22.0 } else { 40.0 },
                9,
                color_matched_painterly,
                &mut rng,
            );
            let m = work_pts.len();
            if m < 2 {
                continue;
            }
            let mut native_tapered = Vec::with_capacity(m);
            let mut sim_tapered = Vec::with_capacity(m);
            for (i, &(fx, fy)) in work_pts.iter().enumerate() {
                let t = i as f32 / (m - 1) as f32;
                let bell = (t * PI).sin().max(0.0).powf(0.75);
                let w_pt = (accent_width_rm * (0.14 + 0.86 * bell)).max(0.7);
                let p_pt = (0.25 + 0.72 * bell).clamp(0.20, 0.98);
                let eff_r = (w_pt * 0.5 * px_per_rm).max(0.45);
                native_tapered.push((framing.work_to_native(fx, fy, w, h, canvas), w_pt, p_pt));
                sim_tapered.push((fx, fy, eff_r, 0.90));
            }
            if color_matched_painterly
                && !opaque_stroke_improves_canvas(&sim_tapered, sim_rgb, flick_target_rgb, sim)
            {
                continue;
            }
            let _ = next_salt(stroke_salt);
            strokes.push(build_tapered_stroke(
                options.profile,
                options.linework_tool,
                flick_color,
                &native_tapered,
                thickness_scale,
                12.0,
            ));
            sim.paint_tapered_polyline(&sim_tapered, sim_rgb, false);
        }
    }

    Ok(strokes)
}

fn non_maximum_suppression(fields: &ImageFields, w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; w * h];
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            let m = fields.mag[idx];
            if m <= 1e-4 {
                continue;
            }
            let mut angle = fields.gy[idx].atan2(fields.gx[idx]);
            if angle < 0.0 {
                angle += PI;
            }
            let (n1, n2) = if !(PI / 8.0..7.0 * PI / 8.0).contains(&angle) {
                (fields.mag[y * w + (x - 1)], fields.mag[y * w + (x + 1)])
            } else if angle < 3.0 * PI / 8.0 {
                (
                    fields.mag[(y - 1) * w + (x - 1)],
                    fields.mag[(y + 1) * w + (x + 1)],
                )
            } else if angle < 5.0 * PI / 8.0 {
                (fields.mag[(y - 1) * w + x], fields.mag[(y + 1) * w + x])
            } else {
                (
                    fields.mag[(y - 1) * w + (x + 1)],
                    fields.mag[(y + 1) * w + (x - 1)],
                )
            };

            if m >= n1 && m >= n2 {
                out[idx] = m;
            }
        }
    }
    out
}

fn hysteresis_threshold(nms: &[f32], w: usize, h: usize, high: f32, low: f32) -> Vec<bool> {
    let mut state = vec![0u8; w * h];
    let mut queue = VecDeque::new();
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            if nms[idx] >= high {
                state[idx] = 2;
                queue.push_back((x, y));
            } else if nms[idx] >= low {
                state[idx] = 1;
            }
        }
    }

    while let Some((cx, cy)) = queue.pop_front() {
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = (cx as isize + dx) as usize;
                let ny = (cy as isize + dy) as usize;
                if nx == 0 || ny == 0 || nx + 1 >= w || ny + 1 >= h {
                    continue;
                }
                let nidx = ny * w + nx;
                if state[nidx] == 1 {
                    state[nidx] = 2;
                    queue.push_back((nx, ny));
                }
            }
        }
    }

    state.into_iter().map(|s| s == 2).collect()
}

fn zhang_suen_thin(mask: &mut [bool], w: usize, h: usize) {
    if w < 3 || h < 3 {
        return;
    }
    let mut to_remove = Vec::new();
    for _ in 0..12 {
        let mut changed = false;
        for step in 0..2 {
            to_remove.clear();
            for y in 1..(h - 1) {
                for x in 1..(w - 1) {
                    let idx = y * w + x;
                    if !mask[idx] {
                        continue;
                    }
                    let p2 = u8::from(mask[(y - 1) * w + x]);
                    let p3 = u8::from(mask[(y - 1) * w + (x + 1)]);
                    let p4 = u8::from(mask[y * w + (x + 1)]);
                    let p5 = u8::from(mask[(y + 1) * w + (x + 1)]);
                    let p6 = u8::from(mask[(y + 1) * w + x]);
                    let p7 = u8::from(mask[(y + 1) * w + (x - 1)]);
                    let p8 = u8::from(mask[y * w + (x - 1)]);
                    let p9 = u8::from(mask[(y - 1) * w + (x - 1)]);

                    let b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                    if !(2..=6).contains(&b) {
                        continue;
                    }
                    let ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2];
                    let a: u8 = ring
                        .windows(2)
                        .map(|pair| u8::from(pair[0] == 0 && pair[1] == 1))
                        .sum();
                    if a != 1 {
                        continue;
                    }

                    let cond = if step == 0 {
                        (p2 * p4 * p6 == 0) && (p4 * p6 * p8 == 0)
                    } else {
                        (p2 * p4 * p8 == 0) && (p2 * p6 * p8 == 0)
                    };
                    if cond {
                        to_remove.push(idx);
                    }
                }
            }
            if !to_remove.is_empty() {
                changed = true;
                for &idx in &to_remove {
                    mask[idx] = false;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

const NEIGHBORS_8: [(isize, isize); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

fn trace_centerlines(
    mask: &[bool],
    mag: &[f32],
    w: usize,
    h: usize,
    min_contour_pixels: usize,
) -> Vec<Vec<(f32, f32)>> {
    let mut deg = vec![0u8; w * h];
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            if !mask[idx] {
                continue;
            }
            let mut count = 0u8;
            for (dx, dy) in NEIGHBORS_8 {
                let nx = (x as isize + dx) as usize;
                let ny = (y as isize + dy) as usize;
                if mask[ny * w + nx] {
                    count += 1;
                }
            }
            deg[idx] = count;
        }
    }

    let mut visited = vec![false; w * h];
    let mut contours = Vec::new();

    // Pass A: trace open contours starting from endpoints (degree == 1).
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            if mask[idx] && !visited[idx] && deg[idx] == 1 {
                let chain = trace_chain_from(x, y, None, mask, mag, w, &mut visited, false);
                if chain.len() >= min_contour_pixels {
                    contours.push(chain);
                }
            }
        }
    }

    // Pass B: trace branch stubs adjacent to already-visited junctions without leaving gaps.
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            if mask[idx] && !visited[idx] {
                let mut anchor = None;
                for (dx, dy) in NEIGHBORS_8 {
                    let nx = (x as isize + dx) as usize;
                    let ny = (y as isize + dy) as usize;
                    let nidx = ny * w + nx;
                    if mask[nidx] && visited[nidx] {
                        anchor = Some((nx, ny));
                        break;
                    }
                }
                if anchor.is_some() {
                    let chain = trace_chain_from(x, y, anchor, mask, mag, w, &mut visited, false);
                    if chain.len() >= min_contour_pixels {
                        contours.push(chain);
                    }
                }
            }
        }
    }

    // Pass C: trace remaining closed contours / loops.
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            if mask[idx] && !visited[idx] {
                let chain = trace_chain_from(x, y, None, mask, mag, w, &mut visited, true);
                if chain.len() >= min_contour_pixels {
                    contours.push(chain);
                }
            }
        }
    }

    contours
}

#[allow(clippy::too_many_arguments)]
fn trace_chain_from(
    start_x: usize,
    start_y: usize,
    anchor: Option<(usize, usize)>,
    mask: &[bool],
    mag: &[f32],
    w: usize,
    visited: &mut [bool],
    allow_close_loop: bool,
) -> Vec<(f32, f32)> {
    let mut chain = Vec::new();
    let mut prev_dir: Option<Vec2> = None;

    if let Some((ax, ay)) = anchor {
        chain.push((ax as f32 + 0.5, ay as f32 + 0.5));
        prev_dir = Some(
            Vec2::new(start_x as f32 - ax as f32, start_y as f32 - ay as f32).normalized_or_x(),
        );
    }

    let mut cx = start_x;
    let mut cy = start_y;
    visited[cy * w + cx] = true;
    chain.push((cx as f32 + 0.5, cy as f32 + 0.5));

    loop {
        let mut best: Option<(usize, usize, f32, Vec2)> = None;
        for (dx, dy) in NEIGHBORS_8 {
            let nx = (cx as isize + dx) as usize;
            let ny = (cy as isize + dy) as usize;
            let nidx = ny * w + nx;
            if !mask[nidx] || visited[nidx] {
                continue;
            }
            let step_dir = Vec2::new(dx as f32, dy as f32).normalized_or_x();
            let align = prev_dir.map_or(0.0, |p| p.dot(step_dir));
            let score = align + 0.15 * mag[nidx];
            if best.is_none_or(|(_, _, bs, _)| score > bs) {
                best = Some((nx, ny, score, step_dir));
            }
        }

        let Some((nx, ny, _, step_dir)) = best else {
            break;
        };
        visited[ny * w + nx] = true;
        chain.push((nx as f32 + 0.5, ny as f32 + 0.5));
        cx = nx;
        cy = ny;
        prev_dir = Some(step_dir);
    }

    if allow_close_loop && chain.len() >= 4 {
        let dx = (cx as isize - start_x as isize).abs();
        let dy = (cy as isize - start_y as isize).abs();
        if dx <= 1 && dy <= 1 {
            chain.push((start_x as f32 + 0.5, start_y as f32 + 0.5));
        }
    }

    chain
}

fn smooth_contour_work(points: &[(f32, f32)]) -> Vec<(f32, f32)> {
    let n = points.len();
    if n <= 2 {
        return points.to_vec();
    }
    let closed = (points[0].0 - points[n - 1].0).abs() < 1e-4
        && (points[0].1 - points[n - 1].1).abs() < 1e-4;
    let mut out = Vec::with_capacity(n);
    out.push(points[0]);
    for i in 1..(n - 1) {
        let prev = points[i - 1];
        let cur = points[i];
        let next = points[i + 1];
        out.push((
            0.2 * prev.0 + 0.6 * cur.0 + 0.2 * next.0,
            0.2 * prev.1 + 0.6 * cur.1 + 0.2 * next.1,
        ));
    }
    if closed {
        out.push(out[0]);
    } else {
        out.push(points[n - 1]);
    }
    out
}

fn next_salt(counter: &mut u64) -> u64 {
    let current = *counter;
    *counter = counter.wrapping_add(1);
    current
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, Rgba as ImgRgba, RgbaImage};
    use std::io::Cursor;

    fn encode_image(img: &DynamicImage, format: ImageFormat) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        img.write_to(&mut cursor, format).unwrap();
        cursor.into_inner()
    }

    #[test]
    fn options_serde_roundtrip_and_preset_defaults() {
        for &preset in TracePreset::ALL {
            let opts = TraceOptions::for_preset(CanvasProfile::PaperPro, preset);
            let json = serde_json::to_string(&opts).unwrap();
            let parsed: TraceOptions = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed, opts);
        }

        let compact: TraceOptions = serde_json::from_str(
            r#"{
                "profile": "paper-pro",
                "preset": "line-art",
                "fit_mode": "cover",
                "orientation": "landscape",
                "linework_tool": "calligraphy"
            }"#,
        )
        .unwrap();
        assert_eq!(compact.profile, CanvasProfile::PaperPro);
        assert_eq!(compact.preset, TracePreset::LineArt);
        assert_eq!(compact.fit_mode, FitMode::Cover);
        assert_eq!(compact.orientation, Orientation::Landscape);
        assert_eq!(compact.linework_tool, BrushTool::Calligraphy);
        assert!(!compact.enable_washes);
        assert!(!compact.enable_shading);
        assert!(compact.enable_linework);

        assert_eq!(
            serde_json::to_string(&TracePreset::PencilSketch).unwrap(),
            "\"pencil-sketch\""
        );
        assert_eq!(
            serde_json::to_string(&TracePreset::ColorWash).unwrap(),
            "\"color-wash\""
        );
        assert_eq!(
            serde_json::to_string(&FitMode::Contain).unwrap(),
            "\"contain\""
        );
        assert_eq!(serde_json::to_string(&FitMode::Cover).unwrap(), "\"cover\"");
    }

    #[test]
    fn options_validation_rejects_invalid_inputs() {
        let base = TraceOptions::new(CanvasProfile::Remarkable2);
        assert!(base.validate().is_ok());

        assert!(base.clone().margin(-1.0).validate().is_err());
        assert!(base.clone().margin(900.0).validate().is_err());
        assert!(base.clone().max_working_dim(8).validate().is_err());
        assert!(base.clone().max_working_dim(4096).validate().is_err());
        assert!(
            base.clone()
                .wash_tool(BrushTool::Eraser)
                .validate()
                .is_err()
        );
        assert!(
            base.clone()
                .shading_tool(BrushTool::Eraser)
                .validate()
                .is_err()
        );
        assert!(
            base.clone()
                .linework_tool(BrushTool::Eraser)
                .validate()
                .is_err()
        );

        let mut bad = base.clone();
        bad.wash_colors = 0;
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.wash_spacing = 0.0;
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.wash_passes = 4;
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.shading_highlight_cutoff = 0.0;
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.shading_spacing = -5.0;
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.shading_levels = 0;
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.edge_threshold = 2.0;
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.simplify_tolerance = -0.1;
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.curvature_weight = 11.0;
        assert!(bad.validate().is_err());

        let mut bad = base.clone();
        bad.min_contour_pixels = 1;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn decode_png_jpeg_webp_and_reject_invalid_bytes() {
        let mut img = RgbaImage::from_pixel(32, 24, ImgRgba([255, 255, 255, 255]));
        for y in 6..18 {
            for x in 8..24 {
                img.put_pixel(x, y, ImgRgba([30, 80, 190, 255]));
            }
        }
        let dyn_img = DynamicImage::ImageRgba8(img);
        let opts = TraceOptions::for_preset(CanvasProfile::PaperPro, TracePreset::LineArt);

        for fmt in [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP] {
            let src = if fmt == ImageFormat::Jpeg {
                DynamicImage::ImageRgb8(dyn_img.to_rgb8())
            } else {
                dyn_img.clone()
            };
            let bytes = encode_image(&src, fmt);
            let res = trace_image_bytes(&bytes, &opts).unwrap();
            assert_eq!(res.source_dimensions, (32, 24));
            assert!(res.report().final_strokes > 0);
            assert!(rmscene::parse(res.as_bytes()).is_ok());
        }

        assert!(matches!(
            trace_image_bytes(&[], &opts),
            Err(Error::Image(_))
        ));
        assert!(matches!(
            trace_image_bytes(b"not-an-image", &opts),
            Err(Error::Image(_))
        ));
        let empty = DynamicImage::new_rgb8(0, 0);
        assert!(matches!(
            trace_dynamic_image(&empty, &opts),
            Err(Error::InvalidParameter(_))
        ));
    }

    #[test]
    fn tiny_and_blank_images_do_not_panic() {
        let opts = TraceOptions::for_preset(CanvasProfile::PaperPro, TracePreset::Painterly);
        let tiny =
            DynamicImage::ImageRgba8(RgbaImage::from_pixel(2, 2, ImgRgba([40, 90, 160, 255])));
        let res = trace_dynamic_image(&tiny, &opts).unwrap();
        assert_eq!(res.source_dimensions, (2, 2));
        assert!(rmscene::parse(res.as_bytes()).is_ok());

        let white =
            DynamicImage::ImageRgba8(RgbaImage::from_pixel(48, 48, ImgRgba([255, 255, 255, 255])));
        let white_res = trace_dynamic_image(&white, &opts).unwrap();
        assert_eq!(white_res.report().final_strokes, 0);
        assert!(rmscene::parse(white_res.as_bytes()).is_ok());
    }

    #[test]
    fn gallery3_opaque_calibration_counters_teal_drift_and_lifts_sun_highlights() {
        // Neutral mid-grey stays neutral without green/cyan tinting.
        let gray = calibrate_opaque_for_eink([120, 120, 120]);
        assert!((gray[0] - gray[1]).abs() < 0.5 && (gray[1] - gray[2]).abs() < 0.5);

        // Muted slate-teal shifts toward cleaner cyan-green (higher G-R separation) to counter
        // Gallery 3's lavender-grey drift under warm ambient lighting.
        let teal_in = [88u8, 120, 132];
        let teal_out = calibrate_opaque_for_eink(teal_in);
        let in_gr = f32::from(teal_in[1]) - f32::from(teal_in[0]);
        let out_gr = teal_out[1] - teal_out[0];
        assert!(
            out_gr > in_gr + 18.0,
            "expected stronger teal green-red separation: in={in_gr}, out={out_gr}"
        );

        // Luminous cream sun separates cleanly from warm apricot sky.
        let sky = calibrate_opaque_for_eink([236, 186, 126]);
        let sun = calibrate_opaque_for_eink([248, 226, 168]);
        assert!(
            rgb_l2_dist(sun, sky) > 36.0 && sun[2] > sky[2] + 45.0,
            "expected crisp sun-vs-sky separation: sun={sun:?}, sky={sky:?}"
        );
    }
}
