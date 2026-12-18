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
    quantize_pressure, quantize_width,
};
use crate::budget::{SceneReport, StrokeBudget, apply_stroke_budget};
use crate::emitter::{DEFAULT_AUTHOR_UUID, InkLayer, SceneBuilder};
use crate::geometry::{
    SeededRng, Vec2, polyline_length, resample_polyline, simplify_polyline_adaptive,
    simplify_polyline_rdp,
};
use crate::palette::{DevicePalette, InkColor, NamedColor, Rgba};
use crate::scene::CompiledScene;
use crate::{CanvasDimensions, CanvasProfile, Error, Orientation, Result};
use image::{DynamicImage, GenericImageView, imageops::FilterType};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use std::path::Path;

/// Canonical layer name for base color and tonal washes.
pub const LAYER_WASHES: &str = "washes";
/// Canonical layer name for midtone and shadow hatching.
pub const LAYER_SHADING: &str = "shading";
/// Canonical layer name for crisp edge and contour linework.
pub const LAYER_LINEWORK: &str = "linework";

const DEFAULT_TRACE_SEED: u64 = 0x524D_5452_4143_4501;
const DEFAULT_MARGIN: f32 = 48.0;
const DEFAULT_MAX_WORKING_DIM: u32 = 320;
const MIN_WORKING_DIM: u32 = 16;
const MAX_WORKING_DIM: u32 = 2048;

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
                    .max_strokes(1_600)
                    .max_points(48_000)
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
                shading_highlight_cutoff: 0.80,
                shading_spacing: 16.0,
                shading_levels: 3,
                structure_aligned_shading: true,
                linework_tool: BrushTool::MechanicalPencil,
                linework_color: None,
                edge_threshold: 0.20,
                simplify_tolerance: 1.5,
                curvature_weight: 0.5,
                min_contour_pixels: 4,
                budget: StrokeBudget::unlimited()
                    .max_strokes(2_200)
                    .max_points(60_000)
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
                max_working_dim: DEFAULT_MAX_WORKING_DIM,
                enable_washes: true,
                enable_shading: true,
                enable_linework: true,
                wash_tool: BrushTool::Shader,
                wash_colors: 8,
                wash_spacing: 18.0,
                wash_passes: 2,
                shading_tool: BrushTool::Pencil,
                shading_highlight_cutoff: 0.62,
                shading_spacing: 20.0,
                shading_levels: 2,
                structure_aligned_shading: true,
                linework_tool: BrushTool::Paintbrush,
                linework_color: None,
                edge_threshold: 0.24,
                simplify_tolerance: 1.8,
                curvature_weight: 0.7,
                min_contour_pixels: 5,
                budget: StrokeBudget::unlimited()
                    .max_strokes(2_600)
                    .max_points(70_000)
                    .simplify_tolerance(1.0),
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
                wash_colors: 10,
                wash_spacing: 15.0,
                wash_passes: 1,
                shading_tool: BrushTool::MechanicalPencil,
                shading_highlight_cutoff: 0.55,
                shading_spacing: 20.0,
                shading_levels: 1,
                structure_aligned_shading: true,
                linework_tool: BrushTool::Fineliner,
                linework_color: None,
                edge_threshold: 0.18,
                simplify_tolerance: 1.3,
                curvature_weight: 0.6,
                min_contour_pixels: 4,
                budget: StrokeBudget::unlimited()
                    .max_strokes(2_400)
                    .max_points(65_000)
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

    let mut layers = Vec::new();
    let mut stroke_salt: u64 = 0;

    if options.enable_washes {
        let mut wash_layer = InkLayer::new(LAYER_WASHES);
        let strokes = generate_washes(&working, &framing, options, &mut stroke_salt)?;
        wash_layer.extend_strokes(strokes);
        layers.push(wash_layer);
    }

    if options.enable_shading {
        let mut shading_layer = InkLayer::new(LAYER_SHADING);
        let strokes = generate_shading(&working, &fields, &framing, options, &mut stroke_salt)?;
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

impl WorkingImage {
    fn sample_smooth_lum(&self, fx: f32, fy: f32) -> f32 {
        sample_bilinear(&self.smooth_lum, self.width, self.height, fx, fy)
    }

    fn nearest_index(&self, fx: f32, fy: f32) -> usize {
        let ix = (fx.floor() as isize).clamp(0, self.width.saturating_sub(1) as isize) as usize;
        let iy = (fy.floor() as isize).clamp(0, self.height.saturating_sub(1) as isize) as usize;
        iy * self.width + ix
    }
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
    jxx: Vec<f32>,
    jxy: Vec<f32>,
    jyy: Vec<f32>,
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
                    let cm = cx.hypot(cy) * 0.78;
                    if cm > best_m {
                        best_x = cx * 0.78;
                        best_y = cy * 0.78;
                        best_m = cm;
                    }
                }

                gx[idx] = best_x;
                gy[idx] = best_y;
                mag[idx] = best_m;
            }
        }
    }

    let mut raw_jxx = vec![0.0_f32; n];
    let mut raw_jxy = vec![0.0_f32; n];
    let mut raw_jyy = vec![0.0_f32; n];
    for i in 0..n {
        raw_jxx[i] = gx[i] * gx[i];
        raw_jxy[i] = gx[i] * gy[i];
        raw_jyy[i] = gy[i] * gy[i];
    }

    // Two 3x3 smoothing passes approximate a 5x5 Gaussian structure tensor window.
    let jxx = separable_blur_3x3(&separable_blur_3x3(&raw_jxx, w, h), w, h);
    let jxy = separable_blur_3x3(&separable_blur_3x3(&raw_jxy, w, h), w, h);
    let jyy = separable_blur_3x3(&separable_blur_3x3(&raw_jyy, w, h), w, h);

    ImageFields {
        gx,
        gy,
        mag,
        jxx,
        jxy,
        jyy,
    }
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

fn generate_washes(
    img: &WorkingImage,
    framing: &Framing,
    options: &TraceOptions,
    stroke_salt: &mut u64,
) -> Result<Vec<SynthesizedStroke>> {
    let (palette, labels) = quantize_wash_regions(img, options.profile, options.wash_colors);
    if palette.is_empty() {
        return Ok(Vec::new());
    }

    let bounds = framing.bounds;
    let spacing = options.wash_spacing.max(4.0);
    let sample_step = (spacing * 0.45)
        .min((bounds.width / img.width.max(1) as f32).max(2.0))
        .clamp(2.0, 10.0);
    let min_span = (spacing * 0.75).max(4.0);
    let pass_angles: &[f32] = match options.wash_passes {
        1 => &[-12.0],
        2 => &[-20.0, 18.0],
        _ => &[-22.0, 18.0, 0.0],
    };

    let corners = [
        Vec2::new(bounds.min_x, bounds.min_y),
        Vec2::new(bounds.max_x, bounds.min_y),
        Vec2::new(bounds.max_x, bounds.max_y),
        Vec2::new(bounds.min_x, bounds.max_y),
    ];

    let mut strokes = Vec::new();
    let base_width = (spacing * 1.15).clamp(8.0, 28.0);

    for (cluster_idx, &centroid) in palette.iter().enumerate() {
        let ink_color = if options.profile.supports_color() {
            let max_c = centroid.r.max(centroid.g).max(centroid.b);
            let min_c = centroid.r.min(centroid.g).min(centroid.b);
            let chroma = f32::from(max_c - min_c) / 255.0;
            let darkness = 1.0 - centroid.luminance();
            let raw_alpha =
                (54.0 + 48.0 * darkness + 24.0 * chroma) / (options.wash_passes as f32).sqrt();
            let alpha = raw_alpha.round().clamp(36.0, 128.0) as u8;
            InkColor::Rgba(centroid.with_alpha(alpha))
        } else {
            let lum = centroid.luminance();
            let resolved = DevicePalette::resolve_color(
                options.profile,
                options.wash_tool,
                InkColor::Grayscale(lum),
            );
            if resolved.pen_color == NamedColor::White.pen_color() {
                continue;
            }
            InkColor::Grayscale(lum)
        };

        let brush = BrushConfig::preset(options.wash_tool)
            .color(ink_color)
            .base_width(base_width)
            .spacing((spacing * 0.5).clamp(5.0, 14.0))
            .taper(TaperEnvelope::symmetric(0.06, 0.72))
            .seed(options.seed ^ 0x5741_5348);

        for (pass_idx, &angle_deg) in pass_angles.iter().enumerate() {
            let (sin_a, cos_a) = angle_deg.to_radians().sin_cos();
            let dir = Vec2::new(cos_a, sin_a);
            let normal = Vec2::new(-sin_a, cos_a);

            let mut u_min = f32::INFINITY;
            let mut u_max = f32::NEG_INFINITY;
            let mut v_min = f32::INFINITY;
            let mut v_max = f32::NEG_INFINITY;
            for c in corners {
                let u = c.dot(dir);
                let v = c.dot(normal);
                u_min = u_min.min(u);
                u_max = u_max.max(u);
                v_min = v_min.min(v);
                v_max = v_max.max(v);
            }

            let offset = (pass_idx as f32 * 0.37) * spacing;
            let mut v = v_min + spacing * 0.5 + offset;
            let mut row_idx = 0usize;

            while v <= v_max {
                let mut u = u_min;
                let mut run_start: Option<Vec2> = None;
                let mut run_end = Vec2::default();
                let mut gap_len = 0.0_f32;
                let max_gap = sample_step * 1.5;

                while u <= u_max {
                    let pt = dir.scale(u) + normal.scale(v);
                    let hit = framing
                        .native_to_work(pt, img.width, img.height)
                        .is_some_and(|(fx, fy)| {
                            labels[img.nearest_index(fx, fy)] == Some(cluster_idx)
                        });

                    if hit {
                        let clamped = bounds.clamp(pt);
                        if run_start.is_none() {
                            run_start = Some(clamped);
                        }
                        run_end = clamped;
                        gap_len = 0.0;
                    } else if let Some(start) = run_start {
                        gap_len += sample_step;
                        if gap_len > max_gap {
                            if start.distance(run_end) >= min_span {
                                let pair = if row_idx % 2 == 1 {
                                    [run_end, start]
                                } else {
                                    [start, run_end]
                                };
                                strokes.push(brush.synthesize_polyline(
                                    options.profile,
                                    &pair,
                                    next_salt(stroke_salt),
                                )?);
                            }
                            run_start = None;
                            gap_len = 0.0;
                        }
                    }

                    u += sample_step;
                }

                if let Some(start) = run_start
                    && start.distance(run_end) >= min_span
                {
                    let pair = if row_idx % 2 == 1 {
                        [run_end, start]
                    } else {
                        [start, run_end]
                    };
                    strokes.push(brush.synthesize_polyline(
                        options.profile,
                        &pair,
                        next_salt(stroke_salt),
                    )?);
                }

                v += spacing;
                row_idx += 1;
            }
        }
    }

    Ok(strokes)
}

// ---------------------------------------------------------------------------
// Stage 2: Midtone / shadow tonal shading (`shading` layer)
// ---------------------------------------------------------------------------

fn generate_shading(
    img: &WorkingImage,
    fields: &ImageFields,
    framing: &Framing,
    options: &TraceOptions,
    stroke_salt: &mut u64,
) -> Result<Vec<SynthesizedStroke>> {
    let bounds = framing.bounds;
    let mut rng = SeededRng::new(options.seed ^ 0x5348_4144);
    let mut strokes = Vec::new();

    let level_specs: [(f32, f32, f32, f32); 3] = [
        (options.shading_highlight_cutoff, -45.0, 1.0, 0.0),
        (
            options.shading_highlight_cutoff * 0.65,
            45.0,
            0.92,
            FRAC_PI_2,
        ),
        (
            options.shading_highlight_cutoff * 0.35,
            0.0,
            0.85,
            FRAC_PI_4,
        ),
    ];

    for (level_idx, &(lum_max, base_angle_deg, spacing_scale, tensor_rot)) in
        level_specs.iter().take(options.shading_levels).enumerate()
    {
        if lum_max <= 0.02 {
            continue;
        }
        let cell_size = (options.shading_spacing * spacing_scale).max(4.0);
        let grid_w = (bounds.width / cell_size).ceil().max(1.0) as usize;
        let grid_h = (bounds.height / cell_size).ceil().max(1.0) as usize;
        let mut cell_owner = vec![0u32; grid_w * grid_h];
        let mut next_owner_id = 1u32;

        let step_len = (cell_size * 0.65).clamp(4.0, 12.0);
        let max_half_steps = 16usize;
        let min_stroke_len = (cell_size * 0.6).max(4.0);
        let base_dir = Vec2::new(
            base_angle_deg.to_radians().cos(),
            base_angle_deg.to_radians().sin(),
        );

        let cell_index = |pt: Vec2| -> Option<usize> {
            if !bounds.contains(pt) {
                return None;
            }
            let gx = (((pt.x - bounds.min_x) / cell_size).floor() as isize)
                .clamp(0, (grid_w - 1) as isize) as usize;
            let gy = (((pt.y - bounds.min_y) / cell_size).floor() as isize)
                .clamp(0, (grid_h - 1) as isize) as usize;
            Some(gy * grid_w + gx)
        };

        for gy in 0..grid_h {
            for gx in 0..grid_w {
                let idx = gy * grid_w + gx;
                if cell_owner[idx] != 0 {
                    continue;
                }

                let jx = 0.25 + 0.5 * rng.next_f32();
                let jy = 0.25 + 0.5 * rng.next_f32();
                let seed_pt = Vec2::new(
                    bounds.min_x + (gx as f32 + jx) * cell_size,
                    bounds.min_y + (gy as f32 + jy) * cell_size,
                );
                if !bounds.contains(seed_pt) {
                    continue;
                }
                let Some((sfx, sfy)) = framing.native_to_work(seed_pt, img.width, img.height)
                else {
                    continue;
                };
                if img.sample_smooth_lum(sfx, sfy) >= lum_max {
                    continue;
                }

                let owner_id = next_owner_id;
                next_owner_id = next_owner_id.wrapping_add(1).max(1);

                let init_dir = shading_direction_at(
                    fields,
                    img.width,
                    img.height,
                    sfx,
                    sfy,
                    base_dir,
                    tensor_rot,
                    options.structure_aligned_shading,
                    None,
                );

                let forward = trace_shading_half(
                    seed_pt,
                    init_dir,
                    step_len,
                    max_half_steps,
                    lum_max,
                    base_dir,
                    tensor_rot,
                    options.structure_aligned_shading,
                    img,
                    fields,
                    framing,
                    &cell_owner,
                    owner_id,
                    &cell_index,
                );
                let backward = trace_shading_half(
                    seed_pt,
                    init_dir.scale(-1.0),
                    step_len,
                    max_half_steps,
                    lum_max,
                    base_dir,
                    tensor_rot,
                    options.structure_aligned_shading,
                    img,
                    fields,
                    framing,
                    &cell_owner,
                    owner_id,
                    &cell_index,
                );

                let mut pts = Vec::with_capacity(backward.len() + 1 + forward.len());
                for &p in backward.iter().rev() {
                    pts.push(p);
                }
                pts.push(seed_pt);
                pts.extend(forward);

                if polyline_length(&pts) < min_stroke_len {
                    continue;
                }

                let mut lum_sum = 0.0_f32;
                let mut lum_count = 0usize;
                for &p in &pts {
                    if let Some(ci) = cell_index(p) {
                        cell_owner[ci] = owner_id;
                    }
                    if let Some((fx, fy)) = framing.native_to_work(p, img.width, img.height) {
                        lum_sum += img.sample_smooth_lum(fx, fy);
                        lum_count += 1;
                    }
                }
                let mean_lum = if lum_count > 0 {
                    lum_sum / lum_count as f32
                } else {
                    0.5
                };
                let darkness = ((lum_max - mean_lum) / lum_max.max(0.05)).clamp(0.0, 1.0);

                let tol = (cell_size * 0.12).max(0.6);
                let simplified = simplify_polyline_adaptive(&pts, tol, 0.35)?;
                let peak_pressure =
                    (0.42 + 0.48 * darkness + 0.06 * level_idx as f32).clamp(0.25, 0.96);
                let tone = (mean_lum * 0.65).clamp(0.05, 0.62);

                let brush = BrushConfig::preset(options.shading_tool)
                    .color(InkColor::Grayscale(tone))
                    .pressure(DynamicsCurve::bell(
                        (peak_pressure * 0.55).max(0.18),
                        peak_pressure,
                        0.5,
                    ))
                    .spacing((cell_size * 0.45).clamp(4.0, 10.0))
                    .taper(TaperEnvelope::symmetric(0.16, 0.32))
                    .jitter(JitterConfig::subtle())
                    .seed(options.seed ^ 0x4841_5443);

                strokes.push(brush.synthesize_polyline(
                    options.profile,
                    &simplified,
                    next_salt(stroke_salt),
                )?);
            }
        }
    }

    Ok(strokes)
}

#[allow(clippy::too_many_arguments)]
fn trace_shading_half<F>(
    start: Vec2,
    start_dir: Vec2,
    step_len: f32,
    max_steps: usize,
    lum_max: f32,
    base_dir: Vec2,
    tensor_rot: f32,
    structure_aligned: bool,
    img: &WorkingImage,
    fields: &ImageFields,
    framing: &Framing,
    cell_owner: &[u32],
    owner_id: u32,
    cell_index: &F,
) -> Vec<Vec2>
where
    F: Fn(Vec2) -> Option<usize>,
{
    let mut out = Vec::new();
    let mut cur = start;
    let mut dir = start_dir.normalized_or_x();

    for _ in 0..max_steps {
        // RK2 midpoint integration for smooth contour-following streamlines.
        let mid = cur + dir.scale(step_len * 0.5);
        let Some((mfx, mfy)) = framing.native_to_work(mid, img.width, img.height) else {
            break;
        };
        let mid_dir = shading_direction_at(
            fields,
            img.width,
            img.height,
            mfx,
            mfy,
            base_dir,
            tensor_rot,
            structure_aligned,
            Some(dir),
        );
        if mid_dir.dot(dir) < 0.35 {
            break;
        }
        let next = cur + mid_dir.scale(step_len);
        let Some((nfx, nfy)) = framing.native_to_work(next, img.width, img.height) else {
            break;
        };
        if img.sample_smooth_lum(nfx, nfy) > lum_max + 0.04 {
            break;
        }
        let Some(ci) = cell_index(next) else {
            break;
        };
        if cell_owner[ci] != 0 && cell_owner[ci] != owner_id {
            break;
        }

        out.push(framing.bounds.clamp(next));
        cur = next;
        dir = mid_dir;
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn shading_direction_at(
    fields: &ImageFields,
    w: usize,
    h: usize,
    fx: f32,
    fy: f32,
    base_dir: Vec2,
    tensor_rot: f32,
    structure_aligned: bool,
    prev_dir: Option<Vec2>,
) -> Vec2 {
    let mut desired = base_dir;
    if structure_aligned && w >= 3 && h >= 3 {
        let jxx = sample_bilinear(&fields.jxx, w, h, fx, fy);
        let jxy = sample_bilinear(&fields.jxy, w, h, fx, fy);
        let jyy = sample_bilinear(&fields.jyy, w, h, fx, fy);
        let trace = jxx + jyy;
        if trace > 1e-5 {
            let diff = jxx - jyy;
            let aniso = diff.hypot(2.0 * jxy);
            let coherence = (aniso / (trace + 1e-6)).clamp(0.0, 1.0);
            if coherence > 0.2 {
                let theta_grad = 0.5 * (2.0 * jxy).atan2(diff);
                let theta = theta_grad + FRAC_PI_2 + tensor_rot;
                let mut tangent = Vec2::new(theta.cos(), theta.sin());
                let align_ref = prev_dir.unwrap_or(base_dir);
                if tangent.dot(align_ref) < 0.0 {
                    tangent = tangent.scale(-1.0);
                }
                let blend = ((coherence - 0.2) / 0.8).clamp(0.0, 1.0);
                let mut fallback = base_dir;
                if fallback.dot(align_ref) < 0.0 {
                    fallback = fallback.scale(-1.0);
                }
                desired = (fallback.scale(1.0 - blend) + tangent.scale(blend)).normalized_or_x();
            }
        }
    }

    if let Some(prev) = prev_dir
        && desired.dot(prev) < 0.0
    {
        desired = desired.scale(-1.0);
    }
    desired
}

// ---------------------------------------------------------------------------
// Stage 3: Crisp edge & contour linework (`linework` layer)
// ---------------------------------------------------------------------------

fn generate_linework(
    img: &WorkingImage,
    fields: &ImageFields,
    framing: &Framing,
    canvas: CanvasDimensions,
    options: &TraceOptions,
    stroke_salt: &mut u64,
) -> Result<Vec<SynthesizedStroke>> {
    let w = img.width;
    let h = img.height;
    if w < 3 || h < 3 {
        return Ok(Vec::new());
    }

    let nms = non_maximum_suppression(fields, w, h);
    let high = options.edge_threshold;
    let low = high * 0.45;
    let mut edge_mask = hysteresis_threshold(&nms, w, h, high, low);
    zhang_suen_thin(&mut edge_mask, w, h);

    let contours = trace_centerlines(&edge_mask, &fields.mag, w, h, options.min_contour_pixels);
    if contours.is_empty() {
        return Ok(Vec::new());
    }

    let color = options
        .linework_color
        .unwrap_or(InkColor::Named(NamedColor::Black));
    let base_brush = BrushConfig::preset(options.linework_tool)
        .color(color)
        .seed(options.seed ^ 0x4C49_4E45);

    let expressive = matches!(
        options.linework_tool,
        BrushTool::Calligraphy | BrushTool::Paintbrush
    );
    let mag_norm_scale = (high * 2.5).max(0.5);

    let mut strokes = Vec::with_capacity(contours.len());
    for raw_contour in contours {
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

        let sampled = resample_polyline(&simplified, base_brush.spacing)?;
        let mut stroke =
            base_brush.synthesize_sampled(options.profile, &sampled, next_salt(stroke_salt))?;

        // Modulate per-point pressure and width using local edge strength and path curvature.
        for (sample, pt) in sampled.iter().zip(stroke.line.points.iter_mut()) {
            let edge_strength = framing
                .native_to_work(sample.position, w, h)
                .map(|(fx, fy)| sample_bilinear(&fields.mag, w, h, fx, fy) / mag_norm_scale)
                .unwrap_or(0.5)
                .clamp(0.0, 1.0);
            let curv = (sample.turn_angle / FRAC_PI_2).clamp(0.0, 1.0);

            let orig_pressure = f32::from(pt.pressure) / 255.0;
            let orig_width = f32::from(pt.width) * 0.25;

            let strength_p = 0.72 + 0.46 * edge_strength;
            let curv_p = if expressive {
                0.92 + 0.26 * curv
            } else {
                0.95 + 0.12 * curv
            };
            let strength_w = 0.80 + 0.34 * edge_strength;
            let curv_w = if expressive {
                0.90 + 0.32 * curv
            } else {
                0.96 + 0.10 * curv
            };

            pt.pressure = quantize_pressure((orig_pressure * strength_p * curv_p).clamp(0.15, 1.0));
            pt.width = quantize_width((orig_width * strength_w * curv_w).max(0.5));
        }

        strokes.push(stroke);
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
}
