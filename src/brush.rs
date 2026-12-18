//! Brush physics, tool presets, dynamics curves, taper envelopes, jitter, and telemetry quantization.

use crate::geometry::{
    CubicBezier, QuadraticBezier, SampledPoint, SeededRng, Vec2, resample_cubic_bezier,
    resample_polyline, resample_quadratic_bezier,
};
use crate::palette::{DevicePalette, InkColor};
use crate::{CanvasProfile, Error, Result};
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

/// Native reMarkable v6 drawing tool family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BrushTool {
    #[default]
    Fineliner,
    Ballpoint,
    Marker,
    Pencil,
    MechanicalPencil,
    Paintbrush,
    Calligraphy,
    Highlighter,
    Shader,
    Eraser,
}

impl BrushTool {
    /// All ten supported native drawing tools in canonical presentation order.
    pub const ALL: &'static [Self] = &[
        Self::Fineliner,
        Self::Ballpoint,
        Self::Marker,
        Self::Pencil,
        Self::MechanicalPencil,
        Self::Paintbrush,
        Self::Calligraphy,
        Self::Highlighter,
        Self::Shader,
        Self::Eraser,
    ];

    /// Modern v2/v6 `rmscene::PenTool` identifier for this brush.
    pub const fn pen_tool(self) -> rmscene::PenTool {
        rmscene::PenTool(match self {
            Self::Paintbrush => 12,
            Self::MechanicalPencil => 13,
            Self::Pencil => 14,
            Self::Ballpoint => 15,
            Self::Marker => 16,
            Self::Fineliner => 17,
            Self::Highlighter => 18,
            Self::Calligraphy => 21,
            Self::Shader => 23,
            Self::Eraser => 6,
        })
    }

    /// Returns true for translucent wash/highlight tools (`Highlighter` and `Shader`).
    pub const fn is_translucent(self) -> bool {
        matches!(self, Self::Highlighter | Self::Shader)
    }

    /// Returns true for the stroke eraser tool.
    pub const fn is_eraser(self) -> bool {
        matches!(self, Self::Eraser)
    }

    /// Display label for this tool.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fineliner => "FINELINER",
            Self::Ballpoint => "BALLPOINT",
            Self::Marker => "MARKER",
            Self::Pencil => "PENCIL",
            Self::MechanicalPencil => "MECH PENCIL",
            Self::Paintbrush => "PAINTBRUSH",
            Self::Calligraphy => "CALLIGRAPHY",
            Self::Highlighter => "HIGHLIGHTER",
            Self::Shader => "SHADER",
            Self::Eraser => "ERASER",
        }
    }

    /// Default per-point base width (before `* 4` quantization) for this tool.
    pub const fn default_base_width(self) -> f32 {
        match self {
            Self::Fineliner => 2.2,
            Self::Ballpoint => 2.4,
            Self::Marker => 5.5,
            Self::Pencil => 3.0,
            Self::MechanicalPencil => 1.8,
            Self::Paintbrush => 5.0,
            Self::Calligraphy => 4.8,
            Self::Highlighter => 14.0,
            Self::Shader => 16.0,
            Self::Eraser => 8.0,
        }
    }

    /// Default `rmscene::Line::thickness_scale` for this tool at medium thickness.
    pub const fn default_thickness_scale(self) -> f64 {
        match self {
            Self::Fineliner => 1.5,
            Self::Ballpoint => 1.5,
            Self::Marker => 1.6,
            Self::Pencil => 1.5,
            Self::MechanicalPencil => 1.4,
            Self::Paintbrush => 1.6,
            Self::Calligraphy => 1.6,
            Self::Highlighter => 2.0,
            Self::Shader => 2.0,
            Self::Eraser => 1.8,
        }
    }

    /// Default arc-length resampling spacing in native `.rm` units.
    pub const fn default_spacing(self) -> f32 {
        match self {
            Self::Fineliner | Self::MechanicalPencil => 4.0,
            Self::Ballpoint | Self::Pencil => 3.5,
            Self::Marker | Self::Paintbrush | Self::Calligraphy => 3.0,
            Self::Highlighter | Self::Shader | Self::Eraser => 6.0,
        }
    }
}

/// Three-tier thickness selector matching reMarkable's Thin / Medium / Thick brush sizes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ThicknessTier {
    Thin,
    #[default]
    Medium,
    Thick,
}

impl ThicknessTier {
    /// All thickness tiers in ascending width order.
    pub const ALL: &'static [Self] = &[Self::Thin, Self::Medium, Self::Thick];

    /// Multiplier applied to tool base width and thickness scale.
    pub const fn factor(self) -> f32 {
        match self {
            Self::Thin => 0.65,
            Self::Medium => 1.0,
            Self::Thick => 1.45,
        }
    }
}

/// Parametric curve evaluated over normalized stroke progress `t` in `[0.0, 1.0]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "kind")]
pub enum DynamicsCurve {
    /// Constant value across the entire stroke.
    Constant { value: f32 },
    /// Linear ramp from `start` at `t = 0` to `end` at `t = 1`.
    Linear { start: f32, end: f32 },
    /// Smooth bell swell peaking at `peak_at` in `(0, 1)`.
    Bell { min: f32, peak: f32, peak_at: f32 },
    /// Sinusoidal modulation around `base`.
    Sine {
        base: f32,
        amplitude: f32,
        cycles: f32,
        phase: f32,
    },
    /// Smooth cubic Hermite ease-in-out between `start` and `end`.
    EaseInOut { start: f32, end: f32 },
}

impl DynamicsCurve {
    /// Convenience constructor for a constant curve.
    pub const fn constant(value: f32) -> Self {
        Self::Constant { value }
    }

    /// Convenience constructor for a linear ramp.
    pub const fn linear(start: f32, end: f32) -> Self {
        Self::Linear { start, end }
    }

    /// Convenience constructor for a smooth bell curve.
    pub const fn bell(min: f32, peak: f32, peak_at: f32) -> Self {
        Self::Bell { min, peak, peak_at }
    }

    /// Convenience constructor for a sinusoidal curve.
    pub const fn sine(base: f32, amplitude: f32, cycles: f32, phase: f32) -> Self {
        Self::Sine {
            base,
            amplitude,
            cycles,
            phase,
        }
    }

    /// Convenience constructor for a smoothstep ease-in-out curve.
    pub const fn ease_in_out(start: f32, end: f32) -> Self {
        Self::EaseInOut { start, end }
    }

    /// Evaluates the curve at normalized stroke progress `t` in `[0.0, 1.0]`.
    pub fn eval(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Self::Constant { value } => value,
            Self::Linear { start, end } => start + (end - start) * t,
            Self::Bell { min, peak, peak_at } => {
                let pivot = peak_at.clamp(0.05, 0.95);
                let normalized = if t <= pivot {
                    t / pivot
                } else {
                    (1.0 - t) / (1.0 - pivot)
                };
                let smooth = normalized * normalized * (3.0 - 2.0 * normalized);
                min + (peak - min) * smooth
            }
            Self::Sine {
                base,
                amplitude,
                cycles,
                phase,
            } => base + amplitude * (TAU * cycles * t + phase).sin(),
            Self::EaseInOut { start, end } => {
                let s = t * t * (3.0 - 2.0 * t);
                start + (end - start) * s
            }
        }
    }

    fn validate(self, label: &str) -> Result<()> {
        let valid = match self {
            Self::Constant { value } => value.is_finite(),
            Self::Linear { start, end } | Self::EaseInOut { start, end } => {
                start.is_finite() && end.is_finite()
            }
            Self::Bell { min, peak, peak_at } => {
                min.is_finite() && peak.is_finite() && peak_at.is_finite()
            }
            Self::Sine {
                base,
                amplitude,
                cycles,
                phase,
            } => {
                base.is_finite() && amplitude.is_finite() && cycles.is_finite() && phase.is_finite()
            }
        };
        if valid {
            Ok(())
        } else {
            Err(Error::InvalidParameter(format!(
                "{label} curve parameters must be finite"
            )))
        }
    }
}

/// Start and end taper envelope modulating stroke width and pressure near endpoints.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TaperEnvelope {
    /// Fraction of stroke length (`0.0..=0.5`) over which the start tapers in.
    pub start_fraction: f32,
    /// Fraction of stroke length (`0.0..=0.5`) over which the end tapers out.
    pub end_fraction: f32,
    /// Minimum multiplier at stroke tips (`0.05..=1.0`).
    pub min_scale: f32,
    /// Shaping exponent (`> 0.0`): `1.0` linear, `< 1.0` full/blunt, `> 1.0` sharp.
    pub power: f32,
}

impl Default for TaperEnvelope {
    fn default() -> Self {
        Self::none()
    }
}

impl TaperEnvelope {
    /// Flat envelope with no tapering (`1.0` everywhere).
    pub const fn none() -> Self {
        Self {
            start_fraction: 0.0,
            end_fraction: 0.0,
            min_scale: 1.0,
            power: 1.0,
        }
    }

    /// Symmetric start and end taper.
    pub const fn symmetric(fraction: f32, min_scale: f32) -> Self {
        Self {
            start_fraction: fraction,
            end_fraction: fraction,
            min_scale,
            power: 1.0,
        }
    }

    /// Evaluates the taper multiplier in `[min_scale, 1.0]` at progress `t` in `[0.0, 1.0]`.
    pub fn eval(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        let start_factor = if self.start_fraction > 0.0 && t < self.start_fraction {
            (t / self.start_fraction).clamp(0.0, 1.0).powf(self.power)
        } else {
            1.0
        };
        let end_factor = if self.end_fraction > 0.0 && (1.0 - t) < self.end_fraction {
            ((1.0 - t) / self.end_fraction)
                .clamp(0.0, 1.0)
                .powf(self.power)
        } else {
            1.0
        };
        let env = start_factor.min(end_factor);
        self.min_scale + (1.0 - self.min_scale) * env
    }

    fn validate(self) -> Result<()> {
        if !self.start_fraction.is_finite()
            || !self.end_fraction.is_finite()
            || !(0.0..=0.5).contains(&self.start_fraction)
            || !(0.0..=0.5).contains(&self.end_fraction)
        {
            return Err(Error::InvalidParameter(
                "taper start_fraction and end_fraction must be within 0.0..=0.5".into(),
            ));
        }
        if !self.min_scale.is_finite() || !(0.0..=1.0).contains(&self.min_scale) {
            return Err(Error::InvalidParameter(
                "taper min_scale must be within 0.0..=1.0".into(),
            ));
        }
        if !self.power.is_finite() || self.power <= 0.0 {
            return Err(Error::InvalidParameter(
                "taper power must be finite and positive".into(),
            ));
        }
        Ok(())
    }
}

/// Deterministic organic jitter configuration applied smoothly along a stroke.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct JitterConfig {
    /// Maximum position jitter amplitude in native `.rm` units (`>= 0.0`).
    pub position: f32,
    /// Relative width jitter amplitude as a fraction of base width (`0.0..=0.9`).
    pub width: f32,
    /// Additive pressure jitter amplitude (`0.0..=0.5`).
    pub pressure: f32,
    /// Temporal smoothing factor (`0.0..=0.98`) controlling organic coherence between samples.
    pub coherence: f32,
}

impl Default for JitterConfig {
    fn default() -> Self {
        Self::none()
    }
}

impl JitterConfig {
    /// Zero jitter for crisp geometric strokes.
    pub const fn none() -> Self {
        Self {
            position: 0.0,
            width: 0.0,
            pressure: 0.0,
            coherence: 0.0,
        }
    }

    /// Subtle hand-drawn organic variation.
    pub const fn subtle() -> Self {
        Self {
            position: 0.9,
            width: 0.08,
            pressure: 0.05,
            coherence: 0.72,
        }
    }

    /// Expressive sketchy graphite/ink wobble.
    pub const fn sketchy() -> Self {
        Self {
            position: 2.6,
            width: 0.22,
            pressure: 0.14,
            coherence: 0.65,
        }
    }

    fn validate(self) -> Result<()> {
        if !self.position.is_finite() || self.position < 0.0 {
            return Err(Error::InvalidParameter(
                "jitter position must be finite and non-negative".into(),
            ));
        }
        if !self.width.is_finite() || !(0.0..=0.9).contains(&self.width) {
            return Err(Error::InvalidParameter(
                "jitter width must be within 0.0..=0.9".into(),
            ));
        }
        if !self.pressure.is_finite() || !(0.0..=0.5).contains(&self.pressure) {
            return Err(Error::InvalidParameter(
                "jitter pressure must be within 0.0..=0.5".into(),
            ));
        }
        if !self.coherence.is_finite() || !(0.0..=0.98).contains(&self.coherence) {
            return Err(Error::InvalidParameter(
                "jitter coherence must be within 0.0..=0.98".into(),
            ));
        }
        Ok(())
    }
}

/// Complete brush synthesis configuration.
///
/// Deserializing from JSON requires `tool` and fills any omitted parameters from
/// [`BrushConfig::preset`] (or [`BrushConfig::with_tier`] when `tier` is supplied).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BrushConfig {
    pub tool: BrushTool,
    pub color: InkColor,
    pub base_width: f32,
    pub thickness_scale: f64,
    pub spacing: f32,
    pub pressure: DynamicsCurve,
    pub speed: DynamicsCurve,
    pub tilt: DynamicsCurve,
    /// When true, point `direction` tracks the local stroke tangent offset by `tilt`.
    pub follow_tangent: bool,
    pub taper: TaperEnvelope,
    pub jitter: JitterConfig,
    pub seed: u64,
}

#[derive(Deserialize)]
struct BrushConfigInput {
    tool: BrushTool,
    #[serde(default)]
    tier: Option<ThicknessTier>,
    #[serde(default)]
    color: Option<InkColor>,
    #[serde(default)]
    base_width: Option<f32>,
    #[serde(default)]
    thickness_scale: Option<f64>,
    #[serde(default)]
    spacing: Option<f32>,
    #[serde(default)]
    pressure: Option<DynamicsCurve>,
    #[serde(default)]
    speed: Option<DynamicsCurve>,
    #[serde(default)]
    tilt: Option<DynamicsCurve>,
    #[serde(default)]
    follow_tangent: Option<bool>,
    #[serde(default)]
    taper: Option<TaperEnvelope>,
    #[serde(default)]
    jitter: Option<JitterConfig>,
    #[serde(default)]
    seed: Option<u64>,
}

impl<'de> Deserialize<'de> for BrushConfig {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let input = BrushConfigInput::deserialize(deserializer)?;
        let mut cfg = match input.tier {
            Some(tier) => Self::with_tier(input.tool, tier),
            None => Self::preset(input.tool),
        };
        if let Some(color) = input.color {
            cfg.color = color;
        }
        if let Some(base_width) = input.base_width {
            cfg.base_width = base_width;
        }
        if let Some(thickness_scale) = input.thickness_scale {
            cfg.thickness_scale = thickness_scale;
        }
        if let Some(spacing) = input.spacing {
            cfg.spacing = spacing;
        }
        if let Some(pressure) = input.pressure {
            cfg.pressure = pressure;
        }
        if let Some(speed) = input.speed {
            cfg.speed = speed;
        }
        if let Some(tilt) = input.tilt {
            cfg.tilt = tilt;
        }
        if let Some(follow_tangent) = input.follow_tangent {
            cfg.follow_tangent = follow_tangent;
        }
        if let Some(taper) = input.taper {
            cfg.taper = taper;
        }
        if let Some(jitter) = input.jitter {
            cfg.jitter = jitter;
        }
        if let Some(seed) = input.seed {
            cfg.seed = seed;
        }
        Ok(cfg)
    }
}

impl BrushConfig {
    /// Returns a calibrated physics preset for the requested reMarkable tool.
    pub fn preset(tool: BrushTool) -> Self {
        let (pressure, speed, tilt, follow_tangent, taper, jitter) = match tool {
            BrushTool::Fineliner => (
                DynamicsCurve::constant(0.85),
                DynamicsCurve::constant(18.0),
                DynamicsCurve::constant(0.0),
                false,
                TaperEnvelope::none(),
                JitterConfig::none(),
            ),
            BrushTool::Ballpoint => (
                DynamicsCurve::bell(0.55, 0.90, 0.45),
                DynamicsCurve::constant(22.0),
                DynamicsCurve::constant(0.15),
                false,
                TaperEnvelope::symmetric(0.10, 0.55),
                JitterConfig::none(),
            ),
            BrushTool::Marker => (
                DynamicsCurve::constant(0.90),
                DynamicsCurve::constant(16.0),
                DynamicsCurve::constant(0.25),
                true,
                TaperEnvelope::symmetric(0.06, 0.75),
                JitterConfig::none(),
            ),
            BrushTool::Pencil => (
                DynamicsCurve::bell(0.40, 0.85, 0.50),
                DynamicsCurve::constant(20.0),
                DynamicsCurve::constant(0.45),
                false,
                TaperEnvelope::symmetric(0.14, 0.35),
                JitterConfig::subtle(),
            ),
            BrushTool::MechanicalPencil => (
                DynamicsCurve::constant(0.78),
                DynamicsCurve::constant(22.0),
                DynamicsCurve::constant(0.10),
                false,
                TaperEnvelope::symmetric(0.08, 0.65),
                JitterConfig::none(),
            ),
            BrushTool::Paintbrush => (
                DynamicsCurve::bell(0.35, 0.95, 0.45),
                DynamicsCurve::constant(14.0),
                DynamicsCurve::constant(0.20),
                false,
                TaperEnvelope::symmetric(0.18, 0.25),
                JitterConfig::subtle(),
            ),
            BrushTool::Calligraphy => (
                DynamicsCurve::bell(0.50, 0.92, 0.50),
                DynamicsCurve::constant(15.0),
                DynamicsCurve::constant(0.55),
                true,
                TaperEnvelope::symmetric(0.12, 0.35),
                JitterConfig::none(),
            ),
            BrushTool::Highlighter => (
                DynamicsCurve::constant(0.80),
                DynamicsCurve::constant(24.0),
                DynamicsCurve::constant(0.0),
                false,
                TaperEnvelope::none(),
                JitterConfig::none(),
            ),
            BrushTool::Shader => (
                DynamicsCurve::constant(0.75),
                DynamicsCurve::constant(22.0),
                DynamicsCurve::constant(0.30),
                false,
                TaperEnvelope::symmetric(0.08, 0.70),
                JitterConfig::none(),
            ),
            BrushTool::Eraser => (
                DynamicsCurve::constant(1.0),
                DynamicsCurve::constant(25.0),
                DynamicsCurve::constant(0.0),
                false,
                TaperEnvelope::none(),
                JitterConfig::none(),
            ),
        };

        Self {
            tool,
            color: InkColor::default(),
            base_width: tool.default_base_width(),
            thickness_scale: tool.default_thickness_scale(),
            spacing: tool.default_spacing(),
            pressure,
            speed,
            tilt,
            follow_tangent,
            taper,
            jitter,
            seed: 0x524D_494E_4B00_0001,
        }
    }

    /// Returns a calibrated preset scaled to a Thin, Medium, or Thick tier.
    pub fn with_tier(tool: BrushTool, tier: ThicknessTier) -> Self {
        let mut cfg = Self::preset(tool);
        let factor = tier.factor();
        cfg.base_width = (cfg.base_width * factor).max(0.5);
        cfg.thickness_scale = (cfg.thickness_scale * f64::from(factor)).max(0.4);
        cfg
    }

    /// Builder setter for ink color.
    pub fn color(mut self, color: InkColor) -> Self {
        self.color = color;
        self
    }

    /// Builder setter for base width.
    pub fn base_width(mut self, base_width: f32) -> Self {
        self.base_width = base_width;
        self
    }

    /// Builder setter for `rmscene::Line::thickness_scale`.
    pub fn thickness_scale(mut self, thickness_scale: f64) -> Self {
        self.thickness_scale = thickness_scale;
        self
    }

    /// Builder setter for arc-length resampling spacing.
    pub fn spacing(mut self, spacing: f32) -> Self {
        self.spacing = spacing;
        self
    }

    /// Builder setter for pressure curve.
    pub fn pressure(mut self, pressure: DynamicsCurve) -> Self {
        self.pressure = pressure;
        self
    }

    /// Builder setter for speed curve.
    pub fn speed(mut self, speed: DynamicsCurve) -> Self {
        self.speed = speed;
        self
    }

    /// Builder setter for tilt/direction curve (radians).
    pub fn tilt(mut self, tilt: DynamicsCurve) -> Self {
        self.tilt = tilt;
        self
    }

    /// Builder setter toggling tangent-relative direction angles.
    pub fn follow_tangent(mut self, follow_tangent: bool) -> Self {
        self.follow_tangent = follow_tangent;
        self
    }

    /// Builder setter for start/end taper envelope.
    pub fn taper(mut self, taper: TaperEnvelope) -> Self {
        self.taper = taper;
        self
    }

    /// Builder setter for deterministic organic jitter.
    pub fn jitter(mut self, jitter: JitterConfig) -> Self {
        self.jitter = jitter;
        self
    }

    /// Builder setter for deterministic RNG seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validates all brush parameters before synthesis.
    pub fn validate(&self) -> Result<()> {
        if !self.base_width.is_finite() || self.base_width <= 0.0 {
            return Err(Error::InvalidParameter(format!(
                "base_width must be finite and positive, got {}",
                self.base_width
            )));
        }
        if !self.thickness_scale.is_finite() || self.thickness_scale <= 0.0 {
            return Err(Error::InvalidParameter(format!(
                "thickness_scale must be finite and positive, got {}",
                self.thickness_scale
            )));
        }
        if !self.spacing.is_finite() || self.spacing <= 0.0 {
            return Err(Error::InvalidParameter(format!(
                "spacing must be finite and positive, got {}",
                self.spacing
            )));
        }
        self.pressure.validate("pressure")?;
        self.speed.validate("speed")?;
        self.tilt.validate("tilt")?;
        self.taper.validate()?;
        self.jitter.validate()?;
        Ok(())
    }

    /// Synthesizes a polyline into a native stroke with full brush dynamics.
    pub fn synthesize_polyline(
        &self,
        profile: CanvasProfile,
        points: &[Vec2],
        stroke_index: u64,
    ) -> Result<SynthesizedStroke> {
        self.validate()?;
        let sampled = resample_polyline(points, self.spacing)?;
        self.synthesize_sampled(profile, &sampled, stroke_index)
    }

    /// Synthesizes a quadratic Bezier curve into a native stroke.
    pub fn synthesize_quadratic(
        &self,
        profile: CanvasProfile,
        curve: QuadraticBezier,
        stroke_index: u64,
    ) -> Result<SynthesizedStroke> {
        self.validate()?;
        let sampled = resample_quadratic_bezier(curve, self.spacing)?;
        self.synthesize_sampled(profile, &sampled, stroke_index)
    }

    /// Synthesizes a cubic Bezier curve into a native stroke.
    pub fn synthesize_cubic(
        &self,
        profile: CanvasProfile,
        curve: CubicBezier,
        stroke_index: u64,
    ) -> Result<SynthesizedStroke> {
        self.validate()?;
        let sampled = resample_cubic_bezier(curve, self.spacing)?;
        self.synthesize_sampled(profile, &sampled, stroke_index)
    }

    /// Synthesizes a pre-sampled path into a native stroke for the target profile.
    pub fn synthesize_sampled(
        &self,
        profile: CanvasProfile,
        sampled: &[SampledPoint],
        stroke_index: u64,
    ) -> Result<SynthesizedStroke> {
        self.validate()?;
        if sampled.is_empty() {
            return Err(Error::InvalidParameter(
                "cannot synthesize stroke from empty sample sequence".into(),
            ));
        }

        let encoded = DevicePalette::resolve_color(profile, self.tool, self.color);
        let mut rng = SeededRng::new(self.seed).fork(stroke_index);
        let mut points = Vec::with_capacity(sampled.len());

        let mut pos_state = 0.0_f32;
        let mut tang_state = 0.0_f32;
        let mut width_state = 0.0_f32;
        let mut pressure_state = 0.0_f32;
        let alpha = 1.0 - self.jitter.coherence;

        for (i, sample) in sampled.iter().enumerate() {
            let taper = self.taper.eval(sample.t);

            // Smooth coherent jitter across consecutive samples.
            let raw_pos = rng.next_organic();
            let raw_tang = rng.next_organic();
            let raw_width = rng.next_organic();
            let raw_pressure = rng.next_organic();
            if i == 0 {
                pos_state = raw_pos;
                tang_state = raw_tang;
                width_state = raw_width;
                pressure_state = raw_pressure;
            } else {
                pos_state = pos_state * self.jitter.coherence + raw_pos * alpha;
                tang_state = tang_state * self.jitter.coherence + raw_tang * alpha;
                width_state = width_state * self.jitter.coherence + raw_width * alpha;
                pressure_state = pressure_state * self.jitter.coherence + raw_pressure * alpha;
            }

            // Attenuate position wobble slightly at the exact endpoints so joins stay tidy.
            let endpoint_guard = (sample.t * 5.0).min((1.0 - sample.t) * 5.0).clamp(0.0, 1.0);
            let normal = sample.tangent.perpendicular();
            let pos = if self.jitter.position > 0.0 {
                let offset_n = normal.scale(pos_state * self.jitter.position * endpoint_guard);
                let offset_t = sample
                    .tangent
                    .scale(tang_state * self.jitter.position * 0.25 * endpoint_guard);
                sample.position + offset_n + offset_t
            } else {
                sample.position
            };

            let base_pressure = self.pressure.eval(sample.t).clamp(0.0, 1.0);
            let taper_pressure = 0.25 + 0.75 * taper;
            let pressure = (base_pressure * taper_pressure + pressure_state * self.jitter.pressure)
                .clamp(0.0, 1.0);

            // Slightly reduce effective speed on sharp corners for physical realism.
            let corner_damping = 1.0 - (sample.turn_angle / std::f32::consts::PI).min(0.5) * 0.4;
            let speed = (self.speed.eval(sample.t).max(0.0)) * corner_damping;

            let width =
                (self.base_width * taper * (1.0 + width_state * self.jitter.width)).max(0.25);

            let tilt = self.tilt.eval(sample.t);
            let direction_rad = if self.follow_tangent {
                sample.tangent.angle() + tilt
            } else {
                tilt
            };

            points.push(quantize_point(
                pos.x,
                pos.y,
                speed,
                width,
                direction_rad,
                pressure,
            ));
        }

        let line = rmscene::Line {
            color: encoded.pen_color,
            tool: self.tool.pen_tool(),
            points,
            thickness_scale: self.thickness_scale,
            starting_length: 0.0,
            timestamp: rmscene::CrdtId { part1: 1, part2: 1 },
            move_id: None,
        };

        Ok(SynthesizedStroke {
            line,
            extra_value_data: encoded.extra_value_data,
        })
    }
}

/// Synthesized native stroke paired with optional Paper Pro `LineItem` extension bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct SynthesizedStroke {
    /// Native `rmscene::Line` ready for emission into a v6 scene.
    pub line: rmscene::Line,
    /// Optional extension payload (`[0x84, 0x01, B, G, R, A]` for Paper Pro translucent ink).
    pub extra_value_data: Vec<u8>,
}

/// Quantizes floating-point stylus speed into v6 `.rm` `u16` telemetry (`speed * 4`).
pub fn quantize_speed(speed: f32) -> u16 {
    if !speed.is_finite() || speed <= 0.0 {
        return 0;
    }
    (speed * 4.0).round().min(f32::from(u16::MAX)) as u16
}

/// Quantizes floating-point stroke width into v6 `.rm` `u16` telemetry (`width * 4`).
pub fn quantize_width(width: f32) -> u16 {
    if !width.is_finite() || width <= 0.0 {
        return 0;
    }
    (width * 4.0).round().min(f32::from(u16::MAX)) as u16
}

/// Quantizes a direction/tilt angle in radians into v6 `.rm` `u8` telemetry (`0..=255`).
pub fn quantize_direction(radians: f32) -> u8 {
    if !radians.is_finite() {
        return 0;
    }
    let wrapped = radians.rem_euclid(TAU);
    ((wrapped / TAU) * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Quantizes normalized pressure `[0.0, 1.0]` into v6 `.rm` `u8` telemetry (`0..=255`).
pub fn quantize_pressure(pressure: f32) -> u8 {
    if !pressure.is_finite() {
        return 0;
    }
    (pressure.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Constructs a quantized v6 `rmscene::Point` from continuous floating-point telemetry.
pub fn quantize_point(
    x: f32,
    y: f32,
    speed: f32,
    width: f32,
    direction_rad: f32,
    pressure: f32,
) -> rmscene::Point {
    rmscene::Point {
        x,
        y,
        speed: quantize_speed(speed),
        direction: quantize_direction(direction_rad),
        width: quantize_width(width),
        pressure: quantize_pressure(pressure),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::palette::{NamedColor, Rgba};

    #[test]
    fn telemetry_quantization_matches_rmscene_inverse() {
        assert_eq!(quantize_speed(25.0), 100);
        assert_eq!(quantize_speed(-5.0), 0);
        assert_eq!(quantize_speed(f32::NAN), 0);

        assert_eq!(quantize_width(3.5), 14);
        assert_eq!(quantize_width(-1.0), 0);
        assert_eq!(quantize_width(f32::INFINITY), 0);

        assert_eq!(quantize_direction(0.0), 0);
        assert_eq!(quantize_direction(std::f32::consts::PI), 128);
        assert_eq!(quantize_direction(-std::f32::consts::FRAC_PI_2), 191);
        assert_eq!(quantize_direction(f32::NAN), 0);

        assert_eq!(quantize_pressure(0.0), 0);
        assert_eq!(quantize_pressure(0.5), 128);
        assert_eq!(quantize_pressure(1.5), 255);
        assert_eq!(quantize_pressure(f32::NAN), 0);

        let pt = quantize_point(-12.5, 48.25, 20.0, 4.0, std::f32::consts::FRAC_PI_2, 0.75);
        assert_eq!(pt.x, -12.5);
        assert_eq!(pt.y, 48.25);
        assert_eq!(pt.speed, 80);
        assert_eq!(pt.width, 16);
        assert_eq!(pt.direction, 64);
        assert_eq!(pt.pressure, 191);
    }

    #[test]
    fn dynamics_curves_and_taper_behave_as_expected() {
        assert_eq!(DynamicsCurve::constant(0.6).eval(0.5), 0.6);
        assert!((DynamicsCurve::linear(0.2, 0.8).eval(0.5) - 0.5).abs() < 1e-6);
        let bell = DynamicsCurve::bell(0.2, 1.0, 0.5);
        assert!((bell.eval(0.0) - 0.2).abs() < 1e-6);
        assert!((bell.eval(0.5) - 1.0).abs() < 1e-6);
        assert!((bell.eval(1.0) - 0.2).abs() < 1e-6);

        let sine = DynamicsCurve::sine(0.5, 0.25, 1.0, 0.0);
        assert!((sine.eval(0.25) - 0.75).abs() < 1e-5);
        assert!((sine.eval(0.75) - 0.25).abs() < 1e-5);

        let ease = DynamicsCurve::ease_in_out(0.0, 1.0);
        assert_eq!(ease.eval(0.0), 0.0);
        assert!((ease.eval(0.5) - 0.5).abs() < 1e-6);
        assert_eq!(ease.eval(1.0), 1.0);

        let taper = TaperEnvelope::symmetric(0.2, 0.25);
        assert!((taper.eval(0.0) - 0.25).abs() < 1e-6);
        assert!((taper.eval(0.5) - 1.0).abs() < 1e-6);
        assert!((taper.eval(1.0) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn brush_validation_rejects_invalid_configs() {
        let base = BrushConfig::preset(BrushTool::Pencil);
        assert!(base.clone().base_width(0.0).validate().is_err());
        assert!(base.clone().thickness_scale(-1.0).validate().is_err());
        assert!(base.clone().spacing(f32::NAN).validate().is_err());
        assert!(
            base.clone()
                .pressure(DynamicsCurve::constant(f32::INFINITY))
                .validate()
                .is_err()
        );
        assert!(
            base.clone()
                .taper(TaperEnvelope {
                    start_fraction: 0.7,
                    ..TaperEnvelope::none()
                })
                .validate()
                .is_err()
        );
        assert!(
            base.clone()
                .taper(TaperEnvelope {
                    min_scale: 1.5,
                    ..TaperEnvelope::none()
                })
                .validate()
                .is_err()
        );
        assert!(
            base.clone()
                .taper(TaperEnvelope {
                    power: 0.0,
                    ..TaperEnvelope::none()
                })
                .validate()
                .is_err()
        );
        assert!(
            base.clone()
                .jitter(JitterConfig {
                    position: -1.0,
                    ..JitterConfig::none()
                })
                .validate()
                .is_err()
        );
        assert!(
            base.clone()
                .jitter(JitterConfig {
                    width: 1.2,
                    ..JitterConfig::none()
                })
                .validate()
                .is_err()
        );
        assert!(
            base.clone()
                .jitter(JitterConfig {
                    pressure: 0.9,
                    ..JitterConfig::none()
                })
                .validate()
                .is_err()
        );
        assert!(
            base.clone()
                .jitter(JitterConfig {
                    coherence: 1.0,
                    ..JitterConfig::none()
                })
                .validate()
                .is_err()
        );
        assert!(
            base.synthesize_sampled(CanvasProfile::PaperPro, &[], 0)
                .is_err()
        );
    }

    #[test]
    fn all_tools_synthesize_deterministically_with_jitter_and_taper() {
        let path = [
            Vec2::new(-120.0, 200.0),
            Vec2::new(0.0, 220.0),
            Vec2::new(120.0, 200.0),
        ];
        for (idx, &tool) in BrushTool::ALL.iter().enumerate() {
            let cfg = BrushConfig::with_tier(tool, ThicknessTier::Medium)
                .color(InkColor::Rgba(Rgba::new(50, 120, 200, 96)))
                .jitter(JitterConfig::sketchy())
                .seed(12345);
            let a = cfg
                .synthesize_polyline(CanvasProfile::PaperPro, &path, idx as u64)
                .unwrap();
            let b = cfg
                .synthesize_polyline(CanvasProfile::PaperPro, &path, idx as u64)
                .unwrap();
            assert_eq!(a, b);
            assert_eq!(a.line.tool, tool.pen_tool());
            assert!(a.line.points.len() >= 10);
            if tool.is_eraser() {
                assert!(a.extra_value_data.is_empty());
            } else {
                assert_eq!(
                    a.line.color,
                    crate::palette::NamedColor::Highlight.pen_color()
                );
                assert_eq!(a.extra_value_data, vec![0x84, 0x01, 200, 120, 50, 96]);
            }
        }

        // Verify different seeds produce distinct jittered points.
        let c1 = BrushConfig::preset(BrushTool::Pencil)
            .color(InkColor::Named(NamedColor::Black))
            .jitter(JitterConfig::sketchy())
            .seed(1);
        let c2 = c1.clone().seed(2);
        let s1 = c1
            .synthesize_polyline(CanvasProfile::Remarkable2, &path, 0)
            .unwrap();
        let s2 = c2
            .synthesize_polyline(CanvasProfile::Remarkable2, &path, 0)
            .unwrap();
        assert_ne!(s1.line.points, s2.line.points);
    }
}
