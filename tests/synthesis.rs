use remarkable_ink::{
    BrushConfig, BrushTool, CanvasProfile, CubicBezier, DevicePalette, DynamicsCurve, InkColor,
    InkLayer, JitterConfig, NamedColor, Orientation, QuadraticBezier, ROOT_GROUP_ID, Rgba,
    SceneBuilder, TaperEnvelope, ThicknessTier, Vec2, decode_rgba_extension,
    generate_calibration_swatch, generate_calibration_swatch_bytes,
};
use std::collections::{HashMap, HashSet};

#[test]
fn calibration_swatch_roundtrips_and_satisfies_invariants_for_all_profiles_and_orientations() {
    for &profile in CanvasProfile::ALL {
        for &orientation in Orientation::ALL {
            let swatch = generate_calibration_swatch(profile, orientation).unwrap();
            let swatch_repeat = generate_calibration_swatch(profile, orientation).unwrap();
            assert_eq!(
                swatch.rm_bytes, swatch_repeat.rm_bytes,
                "calibration swatch must be deterministic for {profile:?}/{orientation:?}"
            );

            let bytes_only = generate_calibration_swatch_bytes(profile, orientation).unwrap();
            assert_eq!(bytes_only, swatch.as_bytes());
            assert_eq!(swatch.clone().into_bytes(), bytes_only);

            let parsed = rmscene::parse(swatch.as_bytes()).unwrap();
            assert_eq!(parsed.to_bytes().unwrap(), swatch.as_bytes());

            // Verify required v6 block structure.
            assert!(matches!(
                parsed.blocks.first().unwrap().data,
                rmscene::BlockData::Authors(_)
            ));
            assert!(
                parsed
                    .blocks
                    .iter()
                    .any(|b| matches!(b.data, rmscene::BlockData::Migration(_)))
            );
            assert!(
                parsed
                    .blocks
                    .iter()
                    .any(|b| matches!(b.data, rmscene::BlockData::Page(_)))
            );
            assert!(
                parsed
                    .blocks
                    .iter()
                    .any(|b| matches!(b.data, rmscene::BlockData::SceneInfo(_)))
            );

            // Verify named layers and root group linkage.
            let mut node_labels = HashMap::new();
            for block in &parsed.blocks {
                if let rmscene::BlockData::Node(group) = &block.data {
                    node_labels.insert(group.node_id, group.label.value.clone());
                }
            }
            assert!(node_labels.contains_key(&ROOT_GROUP_ID));

            let mut layer_ids = Vec::new();
            let mut expected_left = remarkable_ink::END_MARKER;
            for block in &parsed.blocks {
                if let rmscene::BlockData::Group(group_item) = &block.data {
                    assert_eq!(group_item.parent_id, ROOT_GROUP_ID);
                    assert_eq!(group_item.item.left_id, expected_left);
                    expected_left = group_item.item.item_id;
                    layer_ids.push(group_item.item.value.unwrap());
                }
            }
            assert_eq!(layer_ids.len(), 5);
            let parsed_layer_names: Vec<String> = layer_ids
                .iter()
                .map(|id| node_labels.get(id).cloned().unwrap())
                .collect();
            assert_eq!(parsed_layer_names, swatch.layer_names);

            // Verify every tool is represented and every stroke satisfies geometry, CRDT, and palette invariants.
            let dims = profile.dimensions(orientation);
            let mut tools_seen = HashSet::new();
            let mut prev_per_layer: HashMap<rmscene::CrdtId, rmscene::CrdtId> = HashMap::new();
            let mut rgba_extensions = 0usize;
            let mut stroke_count = 0usize;
            let mut point_count = 0usize;

            for item in parsed.line_items() {
                stroke_count += 1;
                assert!(layer_ids.contains(&item.parent_id));
                let expected_prev = prev_per_layer
                    .get(&item.parent_id)
                    .copied()
                    .unwrap_or(remarkable_ink::END_MARKER);
                assert_eq!(item.item.left_id, expected_prev);
                assert_eq!(item.item.right_id, remarkable_ink::END_MARKER);
                prev_per_layer.insert(item.parent_id, item.item.item_id);

                let line = item.item.value.as_ref().unwrap();
                tools_seen.insert(line.tool.0);
                assert!(!line.points.is_empty());
                assert!(line.thickness_scale > 0.0 && line.thickness_scale.is_finite());

                if profile.supports_color() {
                    if line.tool.is_highlighter() {
                        let decoded = decode_rgba_extension(&item.extra_value_data)
                            .expect("color profile shader/highlighter must carry BGRA extension");
                        assert!((1..=254).contains(&decoded.a));
                        rgba_extensions += 1;
                    } else {
                        assert!(item.extra_value_data.is_empty());
                    }
                } else {
                    assert!(
                        item.extra_value_data.is_empty(),
                        "Remarkable2 strokes must not carry Paper Pro RGBA extensions"
                    );
                    assert!(
                        matches!(line.color.0, 0 | 1 | 2 | 8),
                        "Remarkable2 stroke used non-grayscale PenColor({})",
                        line.color.0
                    );
                }

                for pt in &line.points {
                    point_count += 1;
                    let v = Vec2::new(pt.x, pt.y);
                    assert!(
                        dims.contains(v),
                        "point ({}, {}) outside {profile:?}/{orientation:?} bounds [{}, {}] x [0, {}]",
                        pt.x,
                        pt.y,
                        dims.min_x(),
                        dims.max_x(),
                        dims.height
                    );
                }
            }

            assert_eq!(stroke_count, swatch.stroke_count);
            assert_eq!(point_count, swatch.point_count);
            for tool in BrushTool::ALL {
                assert!(
                    tools_seen.contains(&tool.pen_tool().0),
                    "missing tool {tool:?} in calibration swatch for {profile:?}/{orientation:?}"
                );
            }
            if profile.supports_color() {
                assert!(rgba_extensions >= 12);
            }

            // Verify SVG preview round-trip succeeds cleanly.
            let svg = rmscene::render_rm_to_svg(swatch.as_bytes(), &rmscene::SvgOptions::default())
                .unwrap();
            assert!(svg.contains("<svg"));
            assert!(svg.contains("id=\"highlighters\""));
            assert!(svg.contains("id=\"pen_strokes\""));
            assert!(svg.contains("<polyline"));
        }
    }
}

#[test]
fn brush_dynamics_taper_pressure_tilt_and_jitter_produce_expected_telemetry() {
    let line = [Vec2::new(-200.0, 300.0), Vec2::new(200.0, 300.0)];

    // 1. Pressure ramp without jitter or taper monotonically increases pressure.
    let press_brush = BrushConfig::preset(BrushTool::Pencil)
        .pressure(DynamicsCurve::linear(0.1, 0.95))
        .taper(TaperEnvelope::none())
        .jitter(JitterConfig::none());
    let press_stroke = press_brush
        .synthesize_polyline(CanvasProfile::PaperPro, &line, 0)
        .unwrap();
    let pressures: Vec<u8> = press_stroke
        .line
        .points
        .iter()
        .map(|p| p.pressure)
        .collect();
    assert!(pressures.first().unwrap() < pressures.last().unwrap());
    assert!(pressures.windows(2).all(|w| w[0] <= w[1]));

    // 2. Taper envelope narrows tips relative to stroke midpoint.
    let taper_brush = BrushConfig::preset(BrushTool::Paintbrush)
        .base_width(8.0)
        .taper(TaperEnvelope::symmetric(0.25, 0.2))
        .jitter(JitterConfig::none());
    let taper_stroke = taper_brush
        .synthesize_polyline(CanvasProfile::PaperPro, &line, 1)
        .unwrap();
    let mid = taper_stroke.line.points.len() / 2;
    assert!(taper_stroke.line.points[0].width < taper_stroke.line.points[mid].width);
    assert!(taper_stroke.line.points.last().unwrap().width < taper_stroke.line.points[mid].width);

    // 3. Tilt sweep without tangent following increases direction across [0, PI].
    let tilt_brush = BrushConfig::preset(BrushTool::Calligraphy)
        .tilt(DynamicsCurve::linear(0.0, std::f32::consts::PI))
        .follow_tangent(false)
        .jitter(JitterConfig::none());
    let tilt_stroke = tilt_brush
        .synthesize_polyline(CanvasProfile::PaperPro, &line, 2)
        .unwrap();
    assert!(tilt_stroke.line.points.first().unwrap().direction < 5);
    assert!((i16::from(tilt_stroke.line.points.last().unwrap().direction) - 128).abs() <= 2);

    // 4. Tangent-following curve rotates direction along a quadratic arc.
    let arc = QuadraticBezier::new(
        Vec2::new(-150.0, 400.0),
        Vec2::new(0.0, 200.0),
        Vec2::new(150.0, 400.0),
    );
    let follow_brush = BrushConfig::preset(BrushTool::Marker)
        .tilt(DynamicsCurve::constant(0.0))
        .follow_tangent(true)
        .jitter(JitterConfig::none());
    let arc_stroke = follow_brush
        .synthesize_quadratic(CanvasProfile::PaperPro, arc, 3)
        .unwrap();
    assert_ne!(
        arc_stroke.line.points.first().unwrap().direction,
        arc_stroke.line.points.last().unwrap().direction
    );

    // 5. Seeded organic jitter perturbs interior samples while anchoring exact endpoints.
    let jitter_brush = BrushConfig::preset(BrushTool::Pencil)
        .base_width(6.0)
        .pressure(DynamicsCurve::constant(0.7))
        .taper(TaperEnvelope::none())
        .jitter(JitterConfig::sketchy())
        .seed(999);
    let j1 = jitter_brush
        .synthesize_polyline(CanvasProfile::PaperPro, &line, 4)
        .unwrap();
    let j2 = jitter_brush
        .synthesize_polyline(CanvasProfile::PaperPro, &line, 4)
        .unwrap();
    assert_eq!(j1, j2);
    assert_eq!(j1.line.points[0].x, -200.0);
    assert_eq!(j1.line.points[0].y, 300.0);
    assert_eq!(j1.line.points.last().unwrap().x, 200.0);
    assert_eq!(j1.line.points.last().unwrap().y, 300.0);
    assert!(j1.line.points.iter().any(|p| (p.y - 300.0).abs() > 0.1));
}

#[test]
fn bezier_multi_layer_scene_roundtrips_and_serializes_brush_configs() {
    let brush = BrushConfig::with_tier(BrushTool::Paintbrush, ThicknessTier::Thick)
        .color(InkColor::Named(NamedColor::Red))
        .pressure(DynamicsCurve::sine(0.65, 0.25, 2.0, 0.0))
        .speed(DynamicsCurve::ease_in_out(10.0, 30.0))
        .seed(777);

    let json = serde_json::to_string(&brush).unwrap();
    let decoded: BrushConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, brush);

    let cubic = CubicBezier::new(
        Vec2::new(-240.0, 500.0),
        Vec2::new(-80.0, 320.0),
        Vec2::new(80.0, 680.0),
        Vec2::new(240.0, 500.0),
    );
    let s1 = decoded
        .synthesize_cubic(CanvasProfile::PaperProMove, cubic, 0)
        .unwrap();
    let s2 = BrushConfig::preset(BrushTool::Shader)
        .color(InkColor::Rgba(Rgba::new(24, 190, 140, 100)))
        .synthesize_cubic(CanvasProfile::PaperProMove, cubic, 1)
        .unwrap();

    let mut builder = SceneBuilder::new();
    let mut wash = InkLayer::new("Underwash");
    wash.push_stroke(s2);
    let mut ink = InkLayer::new("Hero Stroke");
    ink.push_stroke(s1);
    builder.add_layer(wash);
    builder.add_layer(ink);

    let bytes = builder.to_rm_bytes().unwrap();
    let parsed = rmscene::parse(&bytes).unwrap();
    assert_eq!(parsed.lines().count(), 1);
    assert_eq!(parsed.highlighters().count(), 1);

    let svg = rmscene::render_rm_to_svg(&bytes, &rmscene::SvgOptions::default()).unwrap();
    assert!(svg.contains("rgb(24,190,140)"));
}

#[test]
fn palette_named_colors_and_device_swatches_are_complete() {
    assert_eq!(NamedColor::ALL.len(), 14);
    for &c in NamedColor::ALL {
        assert!(!c.short_label().is_empty());
        let resolved = DevicePalette::resolve_color(
            CanvasProfile::PaperPro,
            BrushTool::Fineliner,
            InkColor::Named(c),
        );
        assert_eq!(resolved.pen_color, c.pen_color());
    }
    assert!(DevicePalette::pen_swatches(CanvasProfile::PaperPro).len() >= 10);
    assert_eq!(
        DevicePalette::pen_swatches(CanvasProfile::Remarkable2).len(),
        4
    );
    assert!(DevicePalette::shader_swatches(CanvasProfile::PaperProMove).len() >= 3);
    assert_eq!(
        DevicePalette::shader_swatches(CanvasProfile::Remarkable2).len(),
        3
    );
}
