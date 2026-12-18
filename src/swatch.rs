//! Built-in hardware calibration swatch generator for real-device inspection.

use crate::brush::{
    BrushConfig, BrushTool, DynamicsCurve, JitterConfig, TaperEnvelope, ThicknessTier,
};
use crate::emitter::{InkLayer, SceneBuilder};
use crate::geometry::{CubicBezier, Vec2};
use crate::glyphs::{layout_text, measure_text_width};
use crate::palette::{DevicePalette, InkColor, NamedColor};
use crate::{CanvasDimensions, CanvasProfile, Orientation, Result};

/// Structured output of [`generate_calibration_swatch`].
#[derive(Clone, Debug, PartialEq)]
pub struct CalibrationSwatch {
    pub profile: CanvasProfile,
    pub orientation: Orientation,
    pub dimensions: CanvasDimensions,
    pub scene: rmscene::Scene,
    pub rm_bytes: Vec<u8>,
    pub stroke_count: usize,
    pub point_count: usize,
    pub layer_names: Vec<String>,
}

impl CalibrationSwatch {
    /// Returns the encoded v6 `.rm` bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.rm_bytes
    }

    /// Consumes the swatch and returns the encoded v6 `.rm` bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.rm_bytes
    }
}

/// Generates a single-page hardware calibration swatch `.rm` scene for `profile` and `orientation`.
///
/// The page includes:
/// - Calibration border, corner registration marks, and stroke-drawn profile header.
/// - All ten native brush tools across Thin, Medium, and Thick tiers (including an ink backing
///   bar beneath the `Eraser` sweeps).
/// - Pressure, tilt/direction, and organic jitter dynamic ramps.
/// - Device-specific pen palette swatches (`Remarkable2` grayscale tone mapping or
///   `PaperPro` / `PaperProMove` color palette).
/// - Multi-pass overlapping `Shader` and `Highlighter` bands (1x, 2x, 3x density / RGBA mixing).
pub fn generate_calibration_swatch(
    profile: CanvasProfile,
    orientation: Orientation,
) -> Result<CalibrationSwatch> {
    let dims = profile.dimensions(orientation);
    let mut ctx = SwatchContext::new(profile, dims);

    let margin_x = dims.width * 0.045;
    let margin_y = dims.height * 0.035;
    let frame = Rect {
        left: dims.min_x() + margin_x,
        top: margin_y,
        width: dims.width - 2.0 * margin_x,
        height: dims.height - 2.0 * margin_y,
    };

    ctx.draw_frame_and_header(profile, orientation, frame)?;

    let header_h = (frame.height * 0.048).clamp(32.0, 72.0);
    let content = Rect {
        left: frame.left + frame.width * 0.015,
        top: frame.top + header_h,
        width: frame.width * 0.97,
        height: frame.height - header_h - frame.height * 0.015,
    };

    match orientation {
        Orientation::Portrait => {
            let brush_h = content.height * 0.44;
            let ramp_h = content.height * 0.19;
            let palette_h = content.height * 0.17;
            let gap = content.height * 0.015;

            let brush_rect = Rect {
                height: brush_h,
                ..content
            };
            let ramp_rect = Rect {
                top: brush_rect.bottom() + gap,
                height: ramp_h,
                ..content
            };
            let palette_rect = Rect {
                top: ramp_rect.bottom() + gap,
                height: palette_h,
                ..content
            };
            let shader_top = palette_rect.bottom() + gap;
            let shader_rect = Rect {
                top: shader_top,
                height: (content.bottom() - shader_top).max(40.0),
                ..content
            };

            ctx.draw_brush_matrix(brush_rect)?;
            ctx.draw_dynamics_ramps(ramp_rect)?;
            ctx.draw_palette_swatches(palette_rect)?;
            ctx.draw_shader_overlaps(shader_rect)?;
        }
        Orientation::Landscape => {
            let col_gap = content.width * 0.025;
            let left_w = content.width * 0.54;
            let right_w = content.width - left_w - col_gap;

            let brush_rect = Rect {
                width: left_w,
                ..content
            };

            let right_x = content.left + left_w + col_gap;
            let row_gap = content.height * 0.025;
            let ramp_h = content.height * 0.34;
            let palette_h = content.height * 0.30;
            let shader_top = content.top + ramp_h + palette_h + 2.0 * row_gap;

            let ramp_rect = Rect {
                left: right_x,
                top: content.top,
                width: right_w,
                height: ramp_h,
            };
            let palette_rect = Rect {
                left: right_x,
                top: ramp_rect.bottom() + row_gap,
                width: right_w,
                height: palette_h,
            };
            let shader_rect = Rect {
                left: right_x,
                top: shader_top,
                width: right_w,
                height: (content.bottom() - shader_top).max(40.0),
            };

            ctx.draw_brush_matrix(brush_rect)?;
            ctx.draw_dynamics_ramps(ramp_rect)?;
            ctx.draw_palette_swatches(palette_rect)?;
            ctx.draw_shader_overlaps(shader_rect)?;
        }
    }

    ctx.finish(profile, orientation, dims)
}

/// Convenience helper returning only the encoded v6 `.rm` bytes for a calibration swatch.
pub fn generate_calibration_swatch_bytes(
    profile: CanvasProfile,
    orientation: Orientation,
) -> Result<Vec<u8>> {
    Ok(generate_calibration_swatch(profile, orientation)?.into_bytes())
}

#[derive(Clone, Copy, Debug)]
struct Rect {
    left: f32,
    top: f32,
    width: f32,
    height: f32,
}

impl Rect {
    fn right(self) -> f32 {
        self.left + self.width
    }

    fn bottom(self) -> f32 {
        self.top + self.height
    }
}

struct SwatchContext {
    profile: CanvasProfile,
    dims: CanvasDimensions,
    shader_layer: InkLayer,
    palette_layer: InkLayer,
    brush_layer: InkLayer,
    ramp_layer: InkLayer,
    layout_layer: InkLayer,
    stroke_seq: u64,
}

impl SwatchContext {
    fn new(profile: CanvasProfile, dims: CanvasDimensions) -> Self {
        Self {
            profile,
            dims,
            shader_layer: InkLayer::new("Shader Overlaps"),
            palette_layer: InkLayer::new("Device Palette"),
            brush_layer: InkLayer::new("Brush Matrix"),
            ramp_layer: InkLayer::new("Pressure & Tilt"),
            layout_layer: InkLayer::new("Layout & Labels"),
            stroke_seq: 0,
        }
    }

    fn next_seq(&mut self) -> u64 {
        let id = self.stroke_seq;
        self.stroke_seq += 1;
        id
    }

    fn clamp_point(&self, pt: Vec2) -> Vec2 {
        self.dims.clamp(pt)
    }

    fn label_brush(&self) -> BrushConfig {
        BrushConfig::preset(BrushTool::Fineliner)
            .color(InkColor::Named(NamedColor::Black))
            .base_width(1.6)
            .thickness_scale(1.1)
            .spacing(3.5)
            .jitter(JitterConfig::none())
    }

    fn rule_brush(&self) -> BrushConfig {
        BrushConfig::preset(BrushTool::Fineliner)
            .color(InkColor::Named(NamedColor::Gray))
            .base_width(1.4)
            .thickness_scale(1.0)
            .spacing(8.0)
            .jitter(JitterConfig::none())
    }

    fn push_layout_polyline(&mut self, cfg: &BrushConfig, pts: &[Vec2]) -> Result<()> {
        let clamped: Vec<Vec2> = pts.iter().map(|&p| self.clamp_point(p)).collect();
        let seq = self.next_seq();
        let stroke = cfg.synthesize_polyline(self.profile, &clamped, seq)?;
        self.layout_layer.push_stroke(stroke);
        Ok(())
    }

    fn emit_label_fit(
        &mut self,
        text: &str,
        origin: Vec2,
        target_height: f32,
        max_width: f32,
    ) -> Result<()> {
        let measured = measure_text_width(text, target_height);
        let height = if measured > max_width && measured > 1e-3 {
            (target_height * (max_width / measured)).max(7.0)
        } else {
            target_height
        };
        let cfg = self.label_brush();
        for poly in layout_text(text, origin, height) {
            self.push_layout_polyline(&cfg, &poly)?;
        }
        Ok(())
    }

    fn draw_frame_and_header(
        &mut self,
        profile: CanvasProfile,
        orientation: Orientation,
        frame: Rect,
    ) -> Result<()> {
        let rule = self.rule_brush();
        let corners = [
            Vec2::new(frame.left, frame.top),
            Vec2::new(frame.right(), frame.top),
            Vec2::new(frame.right(), frame.bottom()),
            Vec2::new(frame.left, frame.bottom()),
            Vec2::new(frame.left, frame.top),
        ];
        self.push_layout_polyline(&rule, &corners)?;

        // Corner registration marks and center top/bottom ticks.
        let tick = (frame.width.min(frame.height) * 0.022).clamp(12.0, 28.0);
        let reg = self.label_brush();
        let marks = [
            [
                Vec2::new(frame.left + tick, frame.top + tick * 0.4),
                Vec2::new(frame.left + tick * 0.4, frame.top + tick * 0.4),
                Vec2::new(frame.left + tick * 0.4, frame.top + tick),
            ],
            [
                Vec2::new(frame.right() - tick, frame.top + tick * 0.4),
                Vec2::new(frame.right() - tick * 0.4, frame.top + tick * 0.4),
                Vec2::new(frame.right() - tick * 0.4, frame.top + tick),
            ],
            [
                Vec2::new(frame.left + tick, frame.bottom() - tick * 0.4),
                Vec2::new(frame.left + tick * 0.4, frame.bottom() - tick * 0.4),
                Vec2::new(frame.left + tick * 0.4, frame.bottom() - tick),
            ],
            [
                Vec2::new(frame.right() - tick, frame.bottom() - tick * 0.4),
                Vec2::new(frame.right() - tick * 0.4, frame.bottom() - tick * 0.4),
                Vec2::new(frame.right() - tick * 0.4, frame.bottom() - tick),
            ],
        ];
        for mark in &marks {
            self.push_layout_polyline(&reg, mark)?;
        }

        // Center X = 0 registration crosshair ticks at top and bottom of frame.
        self.push_layout_polyline(
            &reg,
            &[
                Vec2::new(0.0, frame.top),
                Vec2::new(0.0, frame.top + tick * 0.7),
            ],
        )?;
        self.push_layout_polyline(
            &reg,
            &[
                Vec2::new(0.0, frame.bottom() - tick * 0.7),
                Vec2::new(0.0, frame.bottom()),
            ],
        )?;

        let profile_name = match profile {
            CanvasProfile::Remarkable2 => "RM2",
            CanvasProfile::PaperPro => "PAPER-PRO",
            CanvasProfile::PaperProMove => "MOVE",
        };
        let orient_name = match orientation {
            Orientation::Portrait => "PORTRAIT",
            Orientation::Landscape => "LANDSCAPE",
        };
        let title = format!(
            "INK CALIBRATION: {profile_name} {orient_name} {}X{}",
            self.dims.width as u32, self.dims.height as u32
        );
        let pad_x = frame.width * 0.02;
        let pad_y = frame.height * 0.012;
        let title_h = (frame.height * 0.018).clamp(12.0, 24.0);
        self.emit_label_fit(
            &title,
            Vec2::new(frame.left + pad_x, frame.top + pad_y),
            title_h,
            frame.width - 2.0 * pad_x,
        )?;
        Ok(())
    }

    fn draw_section_header(&mut self, title: &str, rect: Rect) -> Result<f32> {
        let header_h = (rect.height * 0.085).clamp(11.0, 20.0);
        self.emit_label_fit(title, Vec2::new(rect.left, rect.top), header_h, rect.width)?;
        let rule_y = rect.top + header_h + 6.0;
        let rule = self.rule_brush();
        self.push_layout_polyline(
            &rule,
            &[
                Vec2::new(rect.left, rule_y),
                Vec2::new(rect.right(), rule_y),
            ],
        )?;
        Ok(rule_y + 8.0)
    }

    fn draw_brush_matrix(&mut self, rect: Rect) -> Result<()> {
        let body_top = self.draw_section_header("BRUSHES: THIN / MED / THICK", rect)?;
        let body_h = (rect.bottom() - body_top).max(20.0);
        let row_h = body_h / BrushTool::ALL.len() as f32;

        let label_w = rect.width * 0.24;
        let sample_left = rect.left + label_w + rect.width * 0.02;
        let sample_area_w = (rect.right() - sample_left).max(60.0);
        let tier_gap = sample_area_w * 0.04;
        let tier_w = (sample_area_w - 2.0 * tier_gap) / 3.0;

        for (row_idx, &tool) in BrushTool::ALL.iter().enumerate() {
            let y_center = body_top + (row_idx as f32 + 0.5) * row_h;
            let lbl_h = (row_h * 0.36).clamp(8.0, 15.0);
            self.emit_label_fit(
                tool.label(),
                Vec2::new(rect.left, y_center - lbl_h * 0.5),
                lbl_h,
                label_w,
            )?;

            let wave_amp = (row_h * 0.24).clamp(4.0, 14.0);
            for (tier_idx, &tier) in ThicknessTier::ALL.iter().enumerate() {
                let x0 = sample_left + tier_idx as f32 * (tier_w + tier_gap);
                let x1 = x0 + tier_w;

                // Provide a dark marker backing bar under Eraser so erasing is visible on hardware.
                if tool.is_eraser() {
                    let backing_cfg = BrushConfig::preset(BrushTool::Marker)
                        .color(InkColor::Named(NamedColor::Black))
                        .base_width(7.0)
                        .thickness_scale(1.8);
                    let seq = self.next_seq();
                    let backing = backing_cfg.synthesize_polyline(
                        self.profile,
                        &[
                            self.clamp_point(Vec2::new(x0, y_center)),
                            self.clamp_point(Vec2::new(x1, y_center)),
                        ],
                        seq,
                    )?;
                    self.brush_layer.push_stroke(backing);
                }

                let color = match tool {
                    BrushTool::Highlighter => {
                        if self.profile.supports_color() {
                            InkColor::Named(NamedColor::Yellow)
                        } else {
                            InkColor::Grayscale(0.6)
                        }
                    }
                    BrushTool::Shader => {
                        if self.profile.supports_color() {
                            InkColor::Named(NamedColor::Cyan)
                        } else {
                            InkColor::Grayscale(0.4)
                        }
                    }
                    _ => InkColor::Named(NamedColor::Black),
                };

                let curve = CubicBezier::new(
                    self.clamp_point(Vec2::new(x0, y_center)),
                    self.clamp_point(Vec2::new(x0 + tier_w * 0.33, y_center - wave_amp)),
                    self.clamp_point(Vec2::new(x0 + tier_w * 0.66, y_center + wave_amp)),
                    self.clamp_point(Vec2::new(x1, y_center)),
                );
                let cfg = BrushConfig::with_tier(tool, tier).color(color);
                let seq = self.next_seq();
                let stroke = cfg.synthesize_cubic(self.profile, curve, seq)?;
                self.brush_layer.push_stroke(stroke);
            }
        }
        Ok(())
    }

    fn draw_dynamics_ramps(&mut self, rect: Rect) -> Result<()> {
        let body_top = self.draw_section_header("PRESSURE / TILT / JITTER RAMPS", rect)?;
        let body_h = (rect.bottom() - body_top).max(20.0);

        let rows: [(&str, BrushConfig); 6] = [
            (
                "PRESS PENCIL",
                BrushConfig::preset(BrushTool::Pencil)
                    .pressure(DynamicsCurve::linear(0.08, 1.0))
                    .taper(TaperEnvelope::none())
                    .jitter(JitterConfig::none()),
            ),
            (
                "PRESS BRUSH",
                BrushConfig::preset(BrushTool::Paintbrush)
                    .pressure(DynamicsCurve::bell(0.10, 1.0, 0.5))
                    .taper(TaperEnvelope::symmetric(0.15, 0.20))
                    .jitter(JitterConfig::none()),
            ),
            (
                "TILT CALLIG",
                BrushConfig::preset(BrushTool::Calligraphy)
                    .pressure(DynamicsCurve::constant(0.85))
                    .tilt(DynamicsCurve::linear(0.0, std::f32::consts::PI))
                    .follow_tangent(false)
                    .taper(TaperEnvelope::none()),
            ),
            (
                "TILT MARKER",
                BrushConfig::preset(BrushTool::Marker)
                    .pressure(DynamicsCurve::constant(0.90))
                    .tilt(DynamicsCurve::linear(0.0, std::f32::consts::PI))
                    .follow_tangent(false)
                    .taper(TaperEnvelope::none()),
            ),
            (
                "JITTER SUBTLE",
                BrushConfig::preset(BrushTool::Pencil)
                    .pressure(DynamicsCurve::constant(0.80))
                    .jitter(JitterConfig::subtle()),
            ),
            (
                "JITTER SKETCH",
                BrushConfig::preset(BrushTool::Pencil)
                    .pressure(DynamicsCurve::constant(0.80))
                    .jitter(JitterConfig::sketchy()),
            ),
        ];

        let row_h = body_h / rows.len() as f32;
        let label_w = rect.width * 0.28;
        let line_x0 = rect.left + label_w + rect.width * 0.02;
        let line_x1 = rect.right();

        for (idx, (label, cfg)) in rows.into_iter().enumerate() {
            let y = body_top + (idx as f32 + 0.5) * row_h;
            let lbl_h = (row_h * 0.42).clamp(8.0, 14.0);
            self.emit_label_fit(label, Vec2::new(rect.left, y - lbl_h * 0.5), lbl_h, label_w)?;

            let seq = self.next_seq();
            let stroke = cfg.synthesize_polyline(
                self.profile,
                &[
                    self.clamp_point(Vec2::new(line_x0, y)),
                    self.clamp_point(Vec2::new(line_x1, y)),
                ],
                seq,
            )?;
            self.ramp_layer.push_stroke(stroke);
        }
        Ok(())
    }

    fn draw_palette_swatches(&mut self, rect: Rect) -> Result<()> {
        let title = if self.profile.supports_color() {
            "DEVICE PALETTE: COLOR PENS"
        } else {
            "DEVICE PALETTE: GRAYSCALE MAP"
        };
        let body_top = self.draw_section_header(title, rect)?;
        let body_h = (rect.bottom() - body_top).max(20.0);

        let swatches = DevicePalette::pen_swatches(self.profile);
        let cols = if swatches.len() > 6 {
            swatches.len().div_ceil(2)
        } else {
            swatches.len()
        };
        let rows = swatches.len().div_ceil(cols);
        let cell_w = rect.width / cols as f32;
        let cell_h = body_h / rows as f32;

        for (idx, &named) in swatches.iter().enumerate() {
            let col = idx % cols;
            let row = idx / cols;
            let x0 = rect.left + col as f32 * cell_w + cell_w * 0.08;
            let x1 = rect.left + (col + 1) as f32 * cell_w - cell_w * 0.08;
            let y_top = body_top + row as f32 * cell_h;
            let swatch_y = y_top + cell_h * 0.38;

            // Give White a dark marker backing so it stands out on the white page.
            if named == NamedColor::White {
                let back = BrushConfig::preset(BrushTool::Marker)
                    .color(InkColor::Named(NamedColor::Black))
                    .base_width(9.0)
                    .thickness_scale(2.0);
                let seq = self.next_seq();
                let s = back.synthesize_polyline(
                    self.profile,
                    &[
                        self.clamp_point(Vec2::new(x0, swatch_y)),
                        self.clamp_point(Vec2::new(x1, swatch_y)),
                    ],
                    seq,
                )?;
                self.palette_layer.push_stroke(s);
            }

            let pen = BrushConfig::preset(BrushTool::Marker)
                .color(InkColor::Named(named))
                .base_width(6.5)
                .thickness_scale(1.8)
                .taper(TaperEnvelope::none());
            for pass in 0..2 {
                let offset = (pass as f32 - 0.5) * 3.0;
                let seq = self.next_seq();
                let s = pen.synthesize_polyline(
                    self.profile,
                    &[
                        self.clamp_point(Vec2::new(x0, swatch_y + offset)),
                        self.clamp_point(Vec2::new(x1, swatch_y + offset)),
                    ],
                    seq,
                )?;
                self.palette_layer.push_stroke(s);
            }

            let lbl_h = (cell_h * 0.24).clamp(7.5, 13.0);
            self.emit_label_fit(
                named.short_label(),
                Vec2::new(x0, y_top + cell_h * 0.64),
                lbl_h,
                (x1 - x0).max(16.0),
            )?;
        }
        Ok(())
    }

    fn draw_shader_overlaps(&mut self, rect: Rect) -> Result<()> {
        let title = if self.profile.supports_color() {
            "SHADER / HIGHLIGHTER OVERLAP 1X 2X 3X"
        } else {
            "GRAYSCALE SHADER OVERLAP 1X 2X 3X"
        };
        let body_top = self.draw_section_header(title, rect)?;
        let body_h = (rect.bottom() - body_top).max(20.0);

        let swatches = DevicePalette::shader_swatches(self.profile);
        let split_x = rect.left + rect.width * 0.54;

        // Left half: multi-pass density ramp (1x, 2x, 3x overlapping horizontal Shader passes).
        let ramp_left = rect.left;
        let ramp_w = (split_x - rect.left - rect.width * 0.03).max(40.0);
        let band_count = swatches.len().min(3);
        let band_h = body_h / band_count.max(1) as f32;
        let lbl_w = ramp_w * 0.22;
        let bar_x0 = ramp_left + lbl_w + 6.0;
        let bar_w = (ramp_left + ramp_w - bar_x0).max(30.0);

        for (idx, (label, color)) in swatches.iter().take(band_count).enumerate() {
            let y = body_top + (idx as f32 + 0.5) * band_h;
            let lbl_h = (band_h * 0.34).clamp(7.5, 13.0);
            self.emit_label_fit(label, Vec2::new(ramp_left, y - lbl_h * 0.5), lbl_h, lbl_w)?;

            let shader_cfg = BrushConfig::preset(BrushTool::Shader)
                .color(*color)
                .base_width(14.0)
                .thickness_scale(2.0);
            // Pass 1 spans 100%, Pass 2 spans right 66%, Pass 3 spans right 33% -> 1x / 2x / 3x!
            for pass in 0..3 {
                let start_frac = pass as f32 / 3.0;
                let x0 = bar_x0 + bar_w * start_frac;
                let x1 = bar_x0 + bar_w;
                let seq = self.next_seq();
                let s = shader_cfg.synthesize_polyline(
                    self.profile,
                    &[
                        self.clamp_point(Vec2::new(x0, y)),
                        self.clamp_point(Vec2::new(x1, y)),
                    ],
                    seq,
                )?;
                self.shader_layer.push_stroke(s);
            }
        }

        // Right half: cross-weave grid mixing horizontal Highlighter & vertical Shader bands.
        let grid_left = split_x;
        let grid_w = (rect.right() - grid_left).max(40.0);
        let grid_swatches = swatches.len().min(3);
        for i in 0..grid_swatches {
            let frac = (i as f32 + 0.5) / grid_swatches as f32;
            let (_, h_color) = swatches[i];
            let hl_cfg = BrushConfig::preset(BrushTool::Highlighter)
                .color(h_color)
                .base_width(13.0)
                .thickness_scale(1.8);
            let y = body_top + frac * body_h;
            let seq = self.next_seq();
            let h_stroke = hl_cfg.synthesize_polyline(
                self.profile,
                &[
                    self.clamp_point(Vec2::new(grid_left, y)),
                    self.clamp_point(Vec2::new(grid_left + grid_w, y)),
                ],
                seq,
            )?;
            self.shader_layer.push_stroke(h_stroke);

            let v_idx = (i + 1) % swatches.len();
            let (_, v_color) = swatches[v_idx];
            let sh_cfg = BrushConfig::preset(BrushTool::Shader)
                .color(v_color)
                .base_width(14.0)
                .thickness_scale(2.0);
            let x = grid_left + frac * grid_w;
            let seq = self.next_seq();
            let v_stroke = sh_cfg.synthesize_polyline(
                self.profile,
                &[
                    self.clamp_point(Vec2::new(x, body_top)),
                    self.clamp_point(Vec2::new(x, rect.bottom())),
                ],
                seq,
            )?;
            self.shader_layer.push_stroke(v_stroke);
        }

        Ok(())
    }

    fn finish(
        self,
        profile: CanvasProfile,
        orientation: Orientation,
        dimensions: CanvasDimensions,
    ) -> Result<CalibrationSwatch> {
        let mut builder = SceneBuilder::new();
        let layer_names = vec![
            self.shader_layer.name.clone(),
            self.palette_layer.name.clone(),
            self.brush_layer.name.clone(),
            self.ramp_layer.name.clone(),
            self.layout_layer.name.clone(),
        ];
        builder.add_layer(self.shader_layer);
        builder.add_layer(self.palette_layer);
        builder.add_layer(self.brush_layer);
        builder.add_layer(self.ramp_layer);
        builder.add_layer(self.layout_layer);

        let stroke_count = builder.stroke_count();
        let point_count = builder.point_count();
        let scene = builder.build_scene()?;
        let rm_bytes = scene.to_bytes()?;

        Ok(CalibrationSwatch {
            profile,
            orientation,
            dimensions,
            scene,
            rm_bytes,
            stroke_count,
            point_count,
            layer_names,
        })
    }
}
