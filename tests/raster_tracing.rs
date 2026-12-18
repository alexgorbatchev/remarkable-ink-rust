#![cfg(feature = "raster")]

use image::{DynamicImage, ImageFormat, Rgba as ImgRgba, RgbaImage};
use remarkable_ink::{
    BrushTool, CanvasProfile, Error, FitMode, InkColor, LAYER_LINEWORK, LAYER_SHADING,
    LAYER_WASHES, NamedColor, Orientation, PageMargins, StrokeBudget, TraceOptions, TracePreset,
    Vec2, decode_rgba_extension, extract_layers, trace_dynamic_image, trace_image_bytes,
    trace_image_file,
};
use std::io::Cursor;
use std::path::PathBuf;

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn encode_bytes(img: &DynamicImage, format: ImageFormat) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    img.write_to(&mut cursor, format).unwrap();
    cursor.into_inner()
}

/// Builds a synthetic 128x96 scene with three distinct colored regions, a dark circle,
/// a hollow square, and a T-junction cross on white paper.
fn synthetic_composition() -> DynamicImage {
    let mut img = RgbaImage::from_pixel(128, 96, ImgRgba([255, 255, 255, 255]));

    // Red block (top-left).
    for y in 8..42 {
        for x in 8..44 {
            img.put_pixel(x, y, ImgRgba([210, 42, 48, 255]));
        }
    }
    // Blue block (top-right).
    for y in 8..42 {
        for x in 84..120 {
            img.put_pixel(x, y, ImgRgba([38, 96, 212, 255]));
        }
    }
    // Yellow block (bottom-left).
    for y in 54..88 {
        for x in 8..44 {
            img.put_pixel(x, y, ImgRgba([238, 198, 36, 255]));
        }
    }
    // Dark shaded disc (center).
    let (cx, cy, r) = (64.0_f32, 48.0_f32, 20.0_f32);
    for y in 24..72 {
        for x in 40..88 {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = dx.hypot(dy);
            if dist <= r {
                let shade = ((dist / r) * 90.0 + 20.0).round() as u8;
                img.put_pixel(x, y, ImgRgba([shade, shade, shade, 255]));
            }
        }
    }
    // High-contrast T-junction / cross (bottom-right).
    for x in 82..120 {
        for y in 66..70 {
            img.put_pixel(x, y, ImgRgba([15, 15, 15, 255]));
        }
    }
    for y in 52..88 {
        for x in 99..103 {
            img.put_pixel(x, y, ImgRgba([15, 15, 15, 255]));
        }
    }

    DynamicImage::ImageRgba8(img)
}

/// Builds a smooth horizontal luminance gradient from black (left) to pure white (right).
fn synthetic_gradient(width: u32, height: u32) -> DynamicImage {
    let mut img = RgbaImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let v = ((x as f32 / (width - 1).max(1) as f32) * 255.0).round() as u8;
            img.put_pixel(x, y, ImgRgba([v, v, v, 255]));
        }
    }
    DynamicImage::ImageRgba8(img)
}

#[test]
fn all_four_presets_produce_expected_layers_valid_rm_and_svg() {
    let img = synthetic_composition();
    let png_bytes = encode_bytes(&img, ImageFormat::Png);

    let expectations: &[(TracePreset, &[&str])] = &[
        (TracePreset::LineArt, &[LAYER_LINEWORK]),
        (TracePreset::PencilSketch, &[LAYER_SHADING, LAYER_LINEWORK]),
        (
            TracePreset::Painterly,
            &[LAYER_WASHES, LAYER_SHADING, LAYER_LINEWORK],
        ),
        (TracePreset::ColorWash, &[LAYER_WASHES, LAYER_LINEWORK]),
    ];

    let canvas = CanvasProfile::PaperPro.dimensions(Orientation::Portrait);

    for &(preset, expected_layers) in expectations {
        let opts = TraceOptions::for_preset(CanvasProfile::PaperPro, preset);
        let result = trace_image_bytes(&png_bytes, &opts).unwrap();
        assert_eq!(result.source_dimensions, (128, 96));
        assert_eq!(result.working_dimensions, (128, 96));
        assert!(result.report().within_budget);
        assert_eq!(result.report().actual_bytes, Some(result.as_bytes().len()));

        let layer_names: Vec<&str> = result.layers().iter().map(|l| l.name.as_str()).collect();
        assert_eq!(layer_names, expected_layers);
        for layer in result.layers() {
            assert!(
                !layer.strokes.is_empty(),
                "preset {preset:?} layer '{}' unexpectedly empty",
                layer.name
            );
            for stroke in &layer.strokes {
                for pt in &stroke.line.points {
                    let v = Vec2::new(pt.x, pt.y);
                    assert!(
                        canvas.contains(v),
                        "preset {preset:?} point {v:?} escaped canvas"
                    );
                }
            }
        }

        // Round-trip through rmscene::parse and SVG rendering.
        let parsed = rmscene::parse(result.as_bytes()).unwrap();
        assert_eq!(parsed.to_bytes().unwrap(), result.as_bytes());
        assert_eq!(
            parsed.line_items().count(),
            result.report().final_strokes,
            "parsed stroke count mismatch for {preset:?}"
        );
        let extracted = extract_layers(&parsed).unwrap();
        let extracted_names: Vec<&str> = extracted.iter().map(|l| l.name.as_str()).collect();
        assert_eq!(extracted_names, expected_layers);

        let svg =
            rmscene::render_rm_to_svg(result.as_bytes(), &rmscene::SvgOptions::default()).unwrap();
        assert!(svg.contains("<polyline"));
    }
}

#[test]
fn paper_pro_emits_rgba_washes_while_remarkable2_stays_grayscale() {
    let img = synthetic_composition();

    // PaperPro ColorWash with Shader and Highlighter tools.
    for wash_tool in [BrushTool::Shader, BrushTool::Highlighter] {
        let opts = TraceOptions::for_preset(CanvasProfile::PaperPro, TracePreset::ColorWash)
            .wash_tool(wash_tool);
        let res = trace_dynamic_image(&img, &opts).unwrap();
        let washes = res
            .layers()
            .iter()
            .find(|l| l.name == LAYER_WASHES)
            .unwrap();
        assert!(!washes.strokes.is_empty());

        let mut distinct_rgb = std::collections::BTreeSet::new();
        for stroke in &washes.strokes {
            assert_eq!(stroke.line.tool, wash_tool.pen_tool());
            assert_eq!(stroke.line.color, NamedColor::Highlight.pen_color());
            let decoded = decode_rgba_extension(&stroke.extra_value_data)
                .expect("PaperPro wash must carry BGRA extension");
            assert!(decoded.a > 0 && decoded.a < 255);
            distinct_rgb.insert((decoded.r, decoded.g, decoded.b));
        }
        // Synthetic composition has red, blue, yellow, and dark gray regions.
        assert!(
            distinct_rgb.len() >= 3,
            "expected >=3 quantized wash colors, got {distinct_rgb:?}"
        );

        let svg =
            rmscene::render_rm_to_svg(res.as_bytes(), &rmscene::SvgOptions::default()).unwrap();
        assert!(svg.contains("rgb("));
    }

    // Remarkable2 must map every layer to grayscale without any Paper Pro RGBA extension.
    let rm2_opts = TraceOptions::for_preset(CanvasProfile::Remarkable2, TracePreset::Painterly);
    let rm2_res = trace_dynamic_image(&img, &rm2_opts).unwrap();
    let rm2_parsed = rmscene::parse(rm2_res.as_bytes()).unwrap();
    assert_eq!(rm2_parsed.to_bytes().unwrap(), rm2_res.as_bytes());
    let grayscale_allowed = [
        NamedColor::Black.pen_color(),
        NamedColor::GrayOverlap.pen_color(),
        NamedColor::Gray.pen_color(),
        NamedColor::White.pen_color(),
    ];
    for layer in rm2_res.layers() {
        for stroke in &layer.strokes {
            assert!(
                stroke.extra_value_data.is_empty(),
                "rM2 layer '{}' unexpectedly emitted RGBA extension",
                layer.name
            );
            assert!(
                grayscale_allowed.contains(&stroke.line.color),
                "rM2 layer '{}' emitted non-grayscale pen color {:?}",
                layer.name,
                stroke.line.color
            );
        }
    }
}

#[test]
fn gradient_shading_is_denser_in_shadows_and_skips_highlights() {
    let grad = synthetic_gradient(128, 64);

    for structure_aligned in [true, false] {
        let mut opts = TraceOptions::for_preset(CanvasProfile::PaperPro, TracePreset::PencilSketch)
            .enable_linework(false)
            .enable_washes(false)
            .enable_shading(true);
        opts.structure_aligned_shading = structure_aligned;
        opts.shading_levels = 3;

        let res = trace_dynamic_image(&grad, &opts).unwrap();
        let shading = &res.layers()[0];
        assert_eq!(shading.name, LAYER_SHADING);
        assert!(!shading.strokes.is_empty());

        let bounds = res.mapped_bounds;
        let dark_limit = bounds.min_x + bounds.width * 0.30;
        let mid_limit = bounds.min_x + bounds.width * 0.60;
        let highlight_start = bounds.min_x + bounds.width * 0.88;

        let mut dark_pts = 0usize;
        let mut mid_pts = 0usize;
        let mut highlight_pts = 0usize;
        for stroke in &shading.strokes {
            for pt in &stroke.line.points {
                if pt.x < dark_limit {
                    dark_pts += 1;
                } else if pt.x < mid_limit {
                    mid_pts += 1;
                } else if pt.x > highlight_start {
                    highlight_pts += 1;
                }
            }
        }

        assert!(
            dark_pts > mid_pts,
            "aligned={structure_aligned}: shadows ({dark_pts}) should be denser than midtones ({mid_pts})"
        );
        assert_eq!(
            highlight_pts, 0,
            "aligned={structure_aligned}: highlight band should remain clean paper"
        );
    }
}

#[test]
fn contain_vs_cover_margins_orientation_and_working_resolution_cap() {
    // Wide 640x160 (4:1) image with high-contrast stripes across the entire width.
    let mut wide = RgbaImage::from_pixel(640, 160, ImgRgba([255, 255, 255, 255]));
    for y in 20..140 {
        for x in 0..640 {
            if (x / 20) % 2 == 0 {
                wide.put_pixel(x, y, ImgRgba([25, 25, 25, 255]));
            }
        }
    }
    let dyn_wide = DynamicImage::ImageRgba8(wide);
    let margins = PageMargins::symmetric(80.0, 100.0);

    let contain_opts = TraceOptions::for_preset(CanvasProfile::PaperPro, TracePreset::LineArt)
        .orientation(Orientation::Portrait)
        .fit_mode(FitMode::Contain)
        .margins(margins)
        .max_working_dim(160);
    let contain = trace_dynamic_image(&dyn_wide, &contain_opts).unwrap();
    assert_eq!(contain.source_dimensions, (640, 160));
    assert!(contain.working_dimensions.0 <= 160 && contain.working_dimensions.1 <= 160);
    // 1620 - 160 = 1460 width -> 4:1 contain height is 365.
    assert!((contain.mapped_bounds.width - 1460.0).abs() < 1.0);
    assert!((contain.mapped_bounds.height - 365.0).abs() < 1.0);
    assert!(contain.mapped_bounds.min_y > 100.0);

    let cover_opts = TraceOptions::for_preset(CanvasProfile::PaperPro, TracePreset::LineArt)
        .orientation(Orientation::Portrait)
        .fit_mode(FitMode::Cover)
        .margins(margins)
        .max_working_dim(160);
    let cover = trace_dynamic_image(&dyn_wide, &cover_opts).unwrap();
    assert_eq!(cover.source_dimensions, (640, 160));
    assert!(cover.working_dimensions.0 <= 160 && cover.working_dimensions.1 <= 160);
    // Cover fills the full printable margin box (1460 x 1960).
    assert!((cover.mapped_bounds.width - 1460.0).abs() < 1.0);
    assert!((cover.mapped_bounds.height - 1960.0).abs() < 1.0);
    assert!((cover.mapped_bounds.min_y - 100.0).abs() < 1.0);

    // Landscape orientation with zero margins on PaperProMove.
    let landscape_opts =
        TraceOptions::for_preset(CanvasProfile::PaperProMove, TracePreset::LineArt)
            .orientation(Orientation::Landscape)
            .margins(PageMargins::none())
            .fit_mode(FitMode::Cover);
    let landscape = trace_dynamic_image(&dyn_wide, &landscape_opts).unwrap();
    let move_land = CanvasProfile::PaperProMove.dimensions(Orientation::Landscape);
    assert!((landscape.mapped_bounds.width - move_land.width).abs() < 1.0);
    assert!((landscape.mapped_bounds.height - move_land.height).abs() < 1.0);
}

#[test]
fn linework_simplification_modes_and_pressure_modulation() {
    let img = synthetic_composition();

    // Pure RDP (`curvature_weight = 0.0`) with Calligraphy brush and custom ink color.
    let mut rdp_opts = TraceOptions::for_preset(CanvasProfile::PaperPro, TracePreset::LineArt)
        .linework_tool(BrushTool::Calligraphy);
    rdp_opts.curvature_weight = 0.0;
    rdp_opts.simplify_tolerance = 2.0;
    rdp_opts.linework_color = Some(InkColor::Named(NamedColor::Blue));
    let rdp = trace_dynamic_image(&img, &rdp_opts).unwrap();
    let lw = &rdp.layers()[0];
    assert!(!lw.strokes.is_empty());

    let mut min_p = u8::MAX;
    let mut max_p = 0u8;
    for s in &lw.strokes {
        assert_eq!(s.line.tool, BrushTool::Calligraphy.pen_tool());
        assert_eq!(s.line.color, NamedColor::Blue.pen_color());
        for pt in &s.line.points {
            min_p = min_p.min(pt.pressure);
            max_p = max_p.max(pt.pressure);
        }
    }
    assert!(
        max_p > min_p,
        "expected pressure modulation across contours, got constant {min_p}"
    );

    // Unsimplified linework (`simplify_tolerance = 0.0`) with Paintbrush and 3-pass washes.
    let mut raw_opts = TraceOptions::for_preset(CanvasProfile::PaperPro, TracePreset::Painterly)
        .linework_tool(BrushTool::Paintbrush);
    raw_opts.simplify_tolerance = 0.0;
    raw_opts.wash_passes = 3;
    let raw = trace_dynamic_image(&img, &raw_opts).unwrap();
    assert!(raw.report().final_strokes > 0);
    assert!(rmscene::parse(raw.as_bytes()).is_ok());
}

#[test]
fn strict_stroke_point_and_byte_budgets_are_enforced() {
    let img = synthetic_composition();

    let stroke_cap = TraceOptions::for_preset(CanvasProfile::PaperPro, TracePreset::Painterly)
        .budget(StrokeBudget::unlimited().max_strokes(24));
    let r1 = trace_dynamic_image(&img, &stroke_cap).unwrap();
    assert!(r1.report().within_budget);
    assert!(r1.report().final_strokes <= 24);
    assert!(rmscene::parse(r1.as_bytes()).unwrap().line_items().count() <= 24);

    let point_cap = TraceOptions::for_preset(CanvasProfile::PaperPro, TracePreset::Painterly)
        .budget(StrokeBudget::unlimited().max_points(350));
    let r2 = trace_dynamic_image(&img, &point_cap).unwrap();
    assert!(r2.report().within_budget);
    assert!(r2.report().final_points <= 350);

    let byte_cap = TraceOptions::for_preset(CanvasProfile::PaperPro, TracePreset::Painterly)
        .budget(StrokeBudget::unlimited().max_bytes(4_000));
    let r3 = trace_dynamic_image(&img, &byte_cap).unwrap();
    assert!(r3.report().within_budget);
    assert!(r3.as_bytes().len() <= 4_000);
    assert_eq!(r3.report().actual_bytes, Some(r3.as_bytes().len()));

    // Impossible byte cap still produces a valid parseable scene and reports within_budget = false.
    let impossible = TraceOptions::for_preset(CanvasProfile::PaperPro, TracePreset::Painterly)
        .budget(StrokeBudget::unlimited().max_bytes(64));
    let r4 = trace_dynamic_image(&img, &impossible).unwrap();
    assert!(!r4.report().within_budget);
    assert!(rmscene::parse(r4.as_bytes()).is_ok());
}

#[test]
fn determinism_transparent_alpha_and_file_loading() {
    let img = synthetic_composition();
    let png = encode_bytes(&img, ImageFormat::Png);

    let opts = TraceOptions::for_preset(CanvasProfile::PaperPro, TracePreset::Painterly)
        .seed(0xCAFE_BABE)
        .author_uuid([0x42; 16]);
    let run_a = trace_image_bytes(&png, &opts).unwrap();
    let run_b = trace_image_bytes(&png, &opts).unwrap();
    assert_eq!(run_a.as_bytes(), run_b.as_bytes());
    assert_eq!(run_a.report(), run_b.report());
    assert_eq!(run_a.mapped_bounds, run_b.mapped_bounds);
    assert_eq!(run_a.scene().blocks.len(), run_b.scene().blocks.len());

    // Different seed changes jittered output while staying valid.
    let run_c = trace_image_bytes(&png, &opts.clone().seed(0x1234_5678)).unwrap();
    assert_ne!(run_a.as_bytes(), run_c.as_bytes());
    assert!(rmscene::parse(&run_c.into_bytes()).is_ok());

    // Fully transparent PNG composites to white paper -> 0 strokes.
    let transparent =
        DynamicImage::ImageRgba8(RgbaImage::from_pixel(40, 40, ImgRgba([10, 20, 30, 0])));
    let trans_res = trace_dynamic_image(&transparent, &opts).unwrap();
    assert_eq!(trans_res.report().final_strokes, 0);

    // File loading round-trip with guaranteed cleanup.
    let unique = format!("remarkable-ink-raster-test-{}.png", std::process::id());
    let path = std::env::temp_dir().join(unique);
    let _guard = TempFileGuard(path.clone());
    std::fs::write(&path, &png).unwrap();

    let from_file = trace_image_file(&path, &opts).unwrap();
    assert_eq!(from_file.as_bytes(), run_a.as_bytes());

    let missing = std::env::temp_dir().join("remarkable-ink-definitely-missing-file.png");
    assert!(matches!(
        trace_image_file(&missing, &opts),
        Err(Error::Image(_))
    ));
}
