use remarkable_ink::{
    BrushConfig, BrushRef, BrushTool, CanvasProfile, CoordinateSpace, Error, FillPattern, FillSpec,
    GradientRamp, InkColor, InkLayer, InkScene, MergeStrategy, NamedColor, Orientation, Rgba,
    SceneElement, SceneLayer, StrokeBudget, SymmetryRepeat, SynthesizedStroke, ThicknessTier,
    Transform2D, Vec2, decode_rgba_extension, estimate_scene_bytes, extract_layers,
    extract_layers_from_rm, generate_fill_paths, merge_rm_bytes, merge_rm_bytes_with_strategy,
    merge_scenes, patch_rm_layer, patch_scene_layer, perpendicular_distance, point_in_polygon,
    polygon_bounds, polygon_signed_area, sample_arc, sample_catmull_rom, sample_circle,
    sample_ellipse, sample_rect, simplify_polyline_adaptive, simplify_polyline_rdp,
    validate_polygon,
};

#[test]
fn declarative_json_all_primitives_and_symmetry_groups_compile_and_roundtrip() {
    let scene_json = r#"{
        "profile": "paper-pro",
        "orientation": "portrait",
        "coordinate_space": "native",
        "brushes": {
            "line": { "tool": "fineliner", "tier": "thin", "color": { "named": "black" } },
            "accent": { "tool": "calligraphy", "tier": "medium", "color": { "named": "blue" } },
            "pencil": { "tool": "pencil", "color": { "named": "gray" }, "spacing": 6.0 },
            "wash": { "tool": "shader", "color": { "rgba": { "r": 64, "g": 175, "b": 225, "a": 82 } }, "spacing": 8.0 }
        },
        "layers": [
            {
                "name": "Primitives",
                "visible": true,
                "elements": [
                    {
                        "type": "polyline",
                        "points": [[-300, 120], [-200, 160], [-100, 120]],
                        "closed": false,
                        "brush": "line"
                    },
                    {
                        "type": "polyline",
                        "points": [{"x": -260, "y": 200}, {"x": -140, "y": 200}, {"x": -200, "y": 280}],
                        "closed": true,
                        "brush": "line",
                        "fill": {
                            "pattern": { "kind": "parallel-hatch", "angle_deg": 35, "spacing": 16 },
                            "brush": "pencil"
                        }
                    },
                    {
                        "type": "quadratic-bezier",
                        "p0": [-280, 340],
                        "p1": [0, 260],
                        "p2": [280, 340],
                        "brush": "accent"
                    },
                    {
                        "type": "cubic-bezier",
                        "p0": [-280, 420],
                        "p1": [-100, 360],
                        "p2": [100, 480],
                        "p3": [280, 420],
                        "brush": { "tool": "paintbrush", "color": { "named": "red" } }
                    },
                    {
                        "type": "smooth-spline",
                        "points": [[-220, 520], [-80, 490], [80, 550], [220, 520]],
                        "closed": false,
                        "tension": 0.5,
                        "brush": "accent"
                    },
                    {
                        "type": "smooth-spline",
                        "points": [[-60, 620], [60, 620], [80, 720], [-80, 720]],
                        "closed": true,
                        "tension": 0.6,
                        "brush": "line",
                        "fill": {
                            "pattern": { "kind": "contour-hatch", "spacing": 18, "max_rings": 3 },
                            "brush": "pencil"
                        }
                    },
                    {
                        "type": "arc",
                        "center": [0, 820],
                        "radius": 90,
                        "start_angle_deg": 0,
                        "end_angle_deg": 180,
                        "brush": "line"
                    },
                    {
                        "type": "arc",
                        "center": [240, 820],
                        "radius_x": 70,
                        "radius_y": 40,
                        "start_angle_deg": -45,
                        "end_angle_deg": 135,
                        "rotation_deg": 20,
                        "brush": "accent"
                    },
                    {
                        "type": "circle",
                        "center": [-240, 920],
                        "radius": 65,
                        "brush": "line",
                        "fill": {
                            "pattern": { "kind": "cross-hatch", "primary_angle_deg": 45, "secondary_angle_deg": -45, "spacing": 18, "density": 1.0 },
                            "brush": "pencil"
                        }
                    },
                    {
                        "type": "ellipse",
                        "center": [0, 960],
                        "radius_x": 110,
                        "radius_y": 55,
                        "rotation_deg": 15,
                        "brush": "line",
                        "fill": {
                            "pattern": { "kind": "stipple", "spacing": 18, "seed": 77 },
                            "brush": "pencil"
                        }
                    },
                    {
                        "type": "rect",
                        "x": 150,
                        "y": 900,
                        "width": 160,
                        "height": 110,
                        "corner_radius": 18,
                        "rotation_deg": 10,
                        "brush": "line",
                        "fill": {
                            "pattern": { "kind": "shader-wash", "angle_deg": 10, "spacing": 18, "passes": 2 },
                            "brush": "wash"
                        }
                    },
                    {
                        "type": "polygon",
                        "points": [[-320, 1100], [-200, 1080], [-180, 1180], [-300, 1200]],
                        "brush": "line"
                    }
                ]
            },
            {
                "name": "Symmetry",
                "transform": { "translate": [0, 1300], "scale": 1.0, "rotate_deg": 0 },
                "elements": [
                    {
                        "type": "group",
                        "repeat": { "kind": "mirror-x", "axis_x": 0 },
                        "elements": [
                            { "type": "polyline", "points": [[40, 0], [140, 60]], "brush": "line" }
                        ]
                    },
                    {
                        "type": "group",
                        "repeat": { "kind": "mirror-y", "axis_y": 120, "include_original": true },
                        "elements": [
                            { "type": "polyline", "points": [[-80, 90], [80, 105]], "brush": "line" }
                        ]
                    },
                    {
                        "type": "group",
                        "repeat": { "kind": "mirror-xy", "origin": [0, 240] },
                        "elements": [
                            { "type": "polyline", "points": [[20, 210], [70, 225]], "brush": "accent" }
                        ]
                    },
                    {
                        "type": "group",
                        "repeat": { "kind": "radial", "center": [0, 420], "count": 6, "mirror_alternate": true },
                        "elements": [
                            { "type": "polyline", "points": [[0, 360], [20, 320], [0, 290]], "brush": "accent" }
                        ]
                    },
                    {
                        "type": "group",
                        "repeat": { "kind": "grid", "columns": 3, "rows": 2, "step_x": 60, "step_y": 50 },
                        "elements": [
                            { "type": "circle", "center": [-60, 560], "radius": 12, "brush": "line" }
                        ]
                    },
                    {
                        "type": "group",
                        "repeat": { "kind": "translate", "count": 4, "dx": 40, "dy": 0 },
                        "elements": [
                            { "type": "rect", "x": -80, "y": 680, "width": 20, "height": 20, "brush": "line" }
                        ]
                    },
                    {
                        "type": "group",
                        "transform": { "a": 1, "b": 0, "c": 0, "d": 1, "tx": 0, "ty": 740 },
                        "repeat": {
                            "kind": "transforms",
                            "items": [
                                { "translate": [-40, 0] },
                                { "translate": [40, 0], "scale": [1.1, 1.1], "origin": [0, 0] }
                            ]
                        },
                        "elements": [
                            { "type": "polyline", "points": [[-10, 0], [10, 0]], "brush": "line" }
                        ]
                    }
                ]
            }
        ]
    }"#;

    let scene = InkScene::from_json(scene_json).unwrap();
    let compiled = scene.compile().unwrap();
    let compiled_again = scene.compile().unwrap();
    assert_eq!(compiled.rm_bytes, compiled_again.rm_bytes);
    assert_eq!(compiled.report.layer_count, 2);
    assert!(compiled.report.within_budget);

    // Exact expected stroke count in Symmetry layer: 2 + 2 + 4 + 6 + 6 + 4 + 2 = 26.
    assert_eq!(compiled.layers[1].name, "Symmetry");
    assert_eq!(compiled.layers[1].strokes.len(), 26);

    // Verify v6 binary round-trip and SVG rendering.
    let parsed = rmscene::parse(compiled.as_bytes()).unwrap();
    assert_eq!(parsed.to_bytes().unwrap(), compiled.rm_bytes);

    let mut shader_rgba_count = 0usize;
    for item in parsed.line_items() {
        let line = item.item.value.as_ref().unwrap();
        assert!(!line.points.is_empty());
        if line.tool == BrushTool::Shader.pen_tool() {
            let decoded = decode_rgba_extension(&item.extra_value_data).unwrap();
            assert_eq!(decoded, Rgba::new(64, 175, 225, 82));
            shader_rgba_count += 1;
        }
    }
    assert!(shader_rgba_count >= 6);

    let svg =
        rmscene::render_rm_to_svg(compiled.as_bytes(), &rmscene::SvgOptions::default()).unwrap();
    assert!(svg.contains("<svg"));
    assert!(svg.contains("rgb(64,175,225)"));
    assert!(svg.contains("<polyline"));
}

#[test]
fn all_five_fill_patterns_work_through_dispatch_and_respect_profile_palettes() {
    let polygon = vec![
        Vec2::new(-120.0, 200.0),
        Vec2::new(120.0, 200.0),
        Vec2::new(120.0, 440.0),
        Vec2::new(-120.0, 440.0),
    ];

    let patterns = vec![
        FillPattern::ParallelHatch {
            angle_deg: 45.0,
            spacing: 20.0,
            jitter: 1.0,
            seed: 1,
            gradient: Some(GradientRamp::linear(0.0, 0.4, 1.5)),
        },
        FillPattern::CrossHatch {
            primary_angle_deg: 30.0,
            secondary_angle_deg: -60.0,
            spacing: 24.0,
            secondary_spacing: Some(30.0),
            density: 1.2,
            jitter: 0.5,
            seed: 2,
            gradient: None,
        },
        FillPattern::ContourHatch {
            spacing: 22.0,
            inset_start: 12.0,
            max_rings: Some(4),
        },
        FillPattern::Stipple {
            spacing: 22.0,
            min_distance: Some(12.0),
            jitter: 0.85,
            dot_length: 1.6,
            seed: 3,
            gradient: Some(GradientRamp::linear(90.0, 0.2, 1.2)),
        },
        FillPattern::ShaderWash {
            angle_deg: 15.0,
            spacing: 24.0,
            passes: 2,
            pass_angle_step_deg: 20.0,
            jitter: 0.5,
            seed: 4,
            gradient: Some(GradientRamp::linear(45.0, 0.2, 1.0)),
        },
    ];

    for pattern in &patterns {
        let json = serde_json::to_string(pattern).unwrap();
        let decoded: FillPattern = serde_json::from_str(&json).unwrap();
        assert_eq!(&decoded, pattern);

        let paths = generate_fill_paths(&polygon, pattern).unwrap();
        assert!(!paths.is_empty(), "empty fill for {pattern:?}");
        for stroke in &paths {
            assert!(stroke.len() >= 2);
            let mid = stroke[0].lerp(*stroke.last().unwrap(), 0.5);
            assert!(point_in_polygon(mid, &polygon));
        }
    }

    // Verify Remarkable2 compiles ShaderWash into grayscale without RGBA extensions.
    let rm2_scene = InkScene::new(CanvasProfile::Remarkable2, Orientation::Portrait)
        .with_brush(
            "wash",
            BrushConfig::preset(BrushTool::Shader)
                .color(InkColor::Rgba(Rgba::new(220, 40, 120, 90))),
        )
        .with_layer(SceneLayer::new("Wash").with_elements([SceneElement::Rect {
            x: -100.0,
            y: 200.0,
            width: 200.0,
            height: 200.0,
            corner_radius: 0.0,
            rotation_deg: 0.0,
            brush: None,
            fill: Some(FillSpec::new(patterns[4].clone(), "wash")),
        }]));
    let rm2_compiled = rm2_scene.compile().unwrap();
    let rm2_parsed = rmscene::parse(rm2_compiled.as_bytes()).unwrap();
    assert!(rm2_parsed.line_items().count() > 4);
    for item in rm2_parsed.line_items() {
        assert!(item.extra_value_data.is_empty());
    }
}

#[test]
fn per_layer_compile_patch_and_merge_preserve_siblings_and_unknown_blocks() {
    let base_scene = InkScene::new(CanvasProfile::PaperPro, Orientation::Portrait)
        .coordinate_space(CoordinateSpace::TopLeft)
        .with_brush(
            "ink",
            BrushConfig::with_tier(BrushTool::Fineliner, ThicknessTier::Medium),
        )
        .with_brush(
            "shade",
            BrushConfig::preset(BrushTool::Pencil).color(InkColor::Named(NamedColor::Gray)),
        )
        .with_layer(
            SceneLayer::new("Background").with_elements([SceneElement::Rect {
                x: 100.0,
                y: 100.0,
                width: 400.0,
                height: 300.0,
                corner_radius: 16.0,
                rotation_deg: 0.0,
                brush: Some(BrushRef::named("ink")),
                fill: None,
            }]),
        )
        .with_layer(
            SceneLayer::new("Foreground").with_elements([SceneElement::Circle {
                center: Vec2::new(810.0, 800.0),
                radius: 120.0,
                brush: Some(BrushRef::named("ink")),
                fill: Some(FillSpec::new(
                    FillPattern::ParallelHatch {
                        angle_deg: 45.0,
                        spacing: 30.0,
                        jitter: 0.0,
                        seed: 10,
                        gradient: None,
                    },
                    "shade",
                )),
            }]),
        );

    let compiled = base_scene.compile().unwrap();
    let standalone_fg = base_scene.compile_layer("Foreground").unwrap();
    assert_eq!(standalone_fg.strokes, compiled.layers[1].strokes);

    // Inject a synthetic Unknown block into parsed scene to prove patching preserves unknown blocks.
    let mut parsed_with_unknown = rmscene::parse(compiled.as_bytes()).unwrap();
    parsed_with_unknown.blocks.insert(
        3,
        rmscene::Block {
            info: rmscene::BlockInfo {
                offset: 0,
                size: 0,
                unknown: 0,
                min_version: 1,
                current_version: 1,
            },
            data: rmscene::BlockData::Unknown {
                block_type: 99,
                bytes: vec![1, 2, 3, 4],
            },
            extra_data: Vec::new(),
        },
    );
    let orig_bg_layer = extract_layers(&parsed_with_unknown).unwrap()[0].clone();

    // Revise Foreground in a new scene and patch it into the existing scene.
    let mut revised_scene = base_scene.clone();
    revised_scene.layers[1] =
        SceneLayer::new("Foreground")
            .visible(true)
            .with_elements([SceneElement::Polygon {
                points: vec![
                    Vec2::new(700.0, 700.0),
                    Vec2::new(920.0, 700.0),
                    Vec2::new(810.0, 920.0),
                ],
                brush: Some(BrushRef::named("ink")),
                fill: None,
            }]);
    let revised_fg = revised_scene.compile_layer("Foreground").unwrap();
    let patched_scene = patch_scene_layer(&parsed_with_unknown, revised_fg).unwrap();

    assert!(patched_scene.blocks.iter().any(|b| matches!(
        &b.data,
        rmscene::BlockData::Unknown {
            block_type: 99,
            bytes
        } if bytes == &[1, 2, 3, 4]
    )));

    let patched_bytes = patched_scene.to_bytes().unwrap();
    let reparsed = rmscene::parse(&patched_bytes).unwrap();
    let reparsed_layers = extract_layers(&reparsed).unwrap();
    assert_eq!(reparsed_layers.len(), 2);
    assert_eq!(reparsed_layers[0].name, "Background");
    assert_eq!(
        reparsed_layers[0].strokes.len(),
        orig_bg_layer.strokes.len()
    );
    assert_eq!(
        reparsed_layers[0].strokes[0].line.points,
        orig_bg_layer.strokes[0].line.points
    );
    assert_eq!(reparsed_layers[1].name, "Foreground");
    assert_eq!(reparsed_layers[1].strokes.len(), 1);

    // Patch directly via InkScene::patch_layer_in_rm and empty-buffer edge case.
    let patched_via_scene = revised_scene
        .patch_layer_in_rm(compiled.as_bytes(), "Foreground")
        .unwrap();
    let via_layers = extract_layers_from_rm(&patched_via_scene).unwrap();
    assert_eq!(via_layers.len(), 2);
    assert_eq!(via_layers[1].strokes.len(), 1);

    let from_empty = patch_rm_layer(&[], base_scene.compile_layer("Background").unwrap()).unwrap();
    assert_eq!(extract_layers_from_rm(&from_empty).unwrap().len(), 1);
    assert!(extract_layers_from_rm(&[]).unwrap().is_empty());

    // Multi-scene merge across all strategies.
    let other_scene = InkScene::new(CanvasProfile::PaperPro, Orientation::Portrait)
        .with_brush(
            "red",
            BrushConfig::preset(BrushTool::Marker).color(InkColor::Named(NamedColor::Red)),
        )
        .with_layer(
            SceneLayer::new("Foreground").with_elements([SceneElement::Polyline {
                points: vec![Vec2::new(-100.0, 500.0), Vec2::new(100.0, 500.0)],
                closed: false,
                brush: Some(BrushRef::named("red")),
                fill: None,
            }]),
        )
        .with_layer(
            SceneLayer::new("Annotations").with_elements([SceneElement::Circle {
                center: Vec2::new(0.0, 1200.0),
                radius: 50.0,
                brush: Some(BrushRef::named("red")),
                fill: None,
            }]),
        )
        .compile()
        .unwrap();

    let merged_append = merge_rm_bytes(&[&patched_via_scene, other_scene.as_bytes()]).unwrap();
    assert_eq!(extract_layers_from_rm(&merged_append).unwrap().len(), 4);

    let merged_combine = merge_rm_bytes_with_strategy(
        &[&patched_via_scene, other_scene.as_bytes()],
        MergeStrategy::MergeMatching,
    )
    .unwrap();
    let combined_layers = extract_layers_from_rm(&merged_combine).unwrap();
    assert_eq!(combined_layers.len(), 3);
    assert_eq!(combined_layers[1].name, "Foreground");
    assert_eq!(combined_layers[1].strokes.len(), 2);
    assert_eq!(combined_layers[2].name, "Annotations");

    let empty_merge = merge_scenes(&[]).unwrap();
    assert!(extract_layers(&empty_merge).unwrap().is_empty());

    let svg = rmscene::render_rm_to_svg(&merged_combine, &rmscene::SvgOptions::default()).unwrap();
    assert!(svg.contains("<polyline"));
}

#[test]
fn simplification_and_scene_budget_enforce_limits_without_corrupting_geometry() {
    // 1. RDP collapses collinear runs to exact endpoints.
    let straight: Vec<Vec2> = (0..=50).map(|i| Vec2::new(i as f32 * 4.0, 100.0)).collect();
    let rdp = simplify_polyline_rdp(&straight, 0.5).unwrap();
    assert_eq!(rdp, vec![Vec2::new(0.0, 100.0), Vec2::new(200.0, 100.0)]);

    // 2. Curvature-adaptive preserves sharp bend vertices better than flat RDP at same tolerance.
    let mut curve = Vec::new();
    for i in 0..=20 {
        let t = i as f32 / 20.0;
        let x = t * 200.0;
        let y = if i < 10 {
            t * 5.0
        } else if i == 10 {
            18.0
        } else {
            (1.0 - t) * 5.0
        };
        curve.push(Vec2::new(x, y));
    }
    let flat_rdp = simplify_polyline_rdp(&curve, 4.0).unwrap();
    let adaptive = simplify_polyline_adaptive(&curve, 4.0, 2.5).unwrap();
    assert!(adaptive.len() >= flat_rdp.len());
    assert_eq!(adaptive[0], curve[0]);
    assert_eq!(adaptive.last(), curve.last());

    // 3. Full declarative scene under strict max_strokes + max_points + max_bytes budget.
    let heavy_scene = InkScene::new(CanvasProfile::PaperPro, Orientation::Portrait)
        .with_seed(555)
        .with_brush(
            "pen",
            BrushConfig::preset(BrushTool::Fineliner).spacing(3.0),
        )
        .with_layer(
            SceneLayer::new("DenseHatch").with_elements([SceneElement::Rect {
                x: -300.0,
                y: 200.0,
                width: 600.0,
                height: 600.0,
                corner_radius: 20.0,
                rotation_deg: 0.0,
                brush: Some(BrushRef::named("pen")),
                fill: Some(FillSpec::new(
                    FillPattern::CrossHatch {
                        primary_angle_deg: 45.0,
                        secondary_angle_deg: -45.0,
                        spacing: 16.0,
                        secondary_spacing: None,
                        density: 1.0,
                        jitter: 0.0,
                        seed: 1,
                        gradient: None,
                    },
                    "pen",
                )),
            }]),
        )
        .with_layer(
            SceneLayer::new("Rings").with_elements([SceneElement::Circle {
                center: Vec2::new(0.0, 1200.0),
                radius: 240.0,
                brush: Some(BrushRef::named("pen")),
                fill: Some(FillSpec::new(
                    FillPattern::ContourHatch {
                        spacing: 24.0,
                        inset_start: 0.0,
                        max_rings: Some(8),
                    },
                    "pen",
                )),
            }]),
        )
        .with_budget(
            StrokeBudget::unlimited()
                .max_strokes(25)
                .max_points(400)
                .max_bytes(9_000)
                .simplify_tolerance(0.8)
                .curvature_weight(0.75)
                .min_points_per_stroke(2),
        );

    let compiled = heavy_scene.compile().unwrap();
    assert!(compiled.report.budget_applied);
    assert!(compiled.report.within_budget);
    assert!(compiled.report.original_strokes > 60);
    assert!(compiled.report.final_strokes <= 25);
    assert!(compiled.report.final_points <= 400);
    assert!(compiled.report.actual_bytes.unwrap() <= 9_000);
    assert!(estimate_scene_bytes(&compiled.layers) <= 9_000);
    assert!(compiled.report.strokes_dropped > 0);
    assert!(compiled.report.points_simplified > 0);
    // Both layers retained proportional representation.
    assert!(!compiled.layers[0].strokes.is_empty());
    assert!(!compiled.layers[1].strokes.is_empty());

    // Every remaining stroke parses cleanly and renders to SVG.
    let parsed = rmscene::parse(compiled.as_bytes()).unwrap();
    assert_eq!(parsed.to_bytes().unwrap(), compiled.rm_bytes);
    for item in parsed.line_items() {
        let line = item.item.value.as_ref().unwrap();
        assert!(line.points.len() >= 2);
        assert!(
            line.points
                .iter()
                .all(|p| p.x.is_finite() && p.y.is_finite())
        );
    }
    let svg =
        rmscene::render_rm_to_svg(compiled.as_bytes(), &rmscene::SvgOptions::default()).unwrap();
    assert!(svg.contains("<polyline"));

    // Verify SceneReport serializes cleanly to JSON.
    let report_json = serde_json::to_string(&compiled.report).unwrap();
    assert!(report_json.contains("\"within_budget\":true"));
}

#[test]
fn geometry_utilities_and_error_paths_are_well_behaved() {
    assert_eq!(
        perpendicular_distance(
            Vec2::new(5.0, 5.0),
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 0.0)
        ),
        (50.0_f32).sqrt()
    );
    assert_eq!(polygon_signed_area(&[Vec2::new(0.0, 0.0)]), 0.0);
    assert!(polygon_bounds(&[]).is_none());
    assert!(!point_in_polygon(
        Vec2::new(0.0, 0.0),
        &[Vec2::new(0.0, 0.0)]
    ));
    assert!(validate_polygon(&[Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0)]).is_err());
    assert!(validate_polygon(&[Vec2::new(f32::NAN, 0.0)]).is_err());

    assert!(sample_catmull_rom(&[Vec2::new(0.0, 0.0)], false, 0.5, 4.0).is_err());
    assert!(
        sample_catmull_rom(
            &[Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0)],
            false,
            2.0,
            4.0
        )
        .is_err()
    );
    assert_eq!(
        sample_catmull_rom(&[Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0)], true, 0.5, 4.0)
            .unwrap()
            .len(),
        3
    );

    assert!(sample_arc(Vec2::new(0.0, 0.0), -1.0, 10.0, 0.0, 90.0, 0.0, 4.0).is_err());
    assert!(sample_arc(Vec2::new(0.0, 0.0), 10.0, 10.0, f32::NAN, 90.0, 0.0, 4.0).is_err());
    assert!(sample_circle(Vec2::new(0.0, 0.0), 20.0, 5.0).unwrap().len() >= 9);
    assert!(
        sample_ellipse(Vec2::new(0.0, 0.0), 30.0, 15.0, 45.0, 5.0)
            .unwrap()
            .len()
            >= 9
    );
    assert!(sample_rect(0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 4.0).is_err());
    assert!(sample_rect(0.0, 0.0, 10.0, 10.0, -1.0, 0.0, 4.0).is_err());

    assert!(simplify_polyline_rdp(&[Vec2::new(0.0, 0.0)], -1.0).is_err());
    assert!(simplify_polyline_adaptive(&[Vec2::new(0.0, 0.0)], 1.0, 20.0).is_err());
    assert!(simplify_polyline_rdp(&[Vec2::new(f32::INFINITY, 0.0)], 1.0).is_err());

    // Transform2D composition and mirror checks.
    let tf = Transform2D::mirror_x(50.0).then(Transform2D::mirror_y(100.0));
    assert_eq!(tf.apply(Vec2::new(30.0, 80.0)), Vec2::new(70.0, 120.0));
    let trs: Transform2D = serde_json::from_str(
        r#"{"translate":[10,20],"rotate_deg":90,"scale":2.0,"origin":[0,0],"mirror_x":true,"mirror_y":false}"#,
    )
    .unwrap();
    assert!(trs.is_finite());
    assert!((trs.max_scale() - 2.0).abs() < 1e-4);

    // SymmetryRepeat validation error checks.
    assert!(
        SymmetryRepeat::MirrorX {
            axis_x: f32::NAN,
            include_original: true
        }
        .transforms()
        .is_err()
    );
    assert!(
        SymmetryRepeat::MirrorY {
            axis_y: f32::INFINITY,
            include_original: false
        }
        .transforms()
        .is_err()
    );
    assert!(
        SymmetryRepeat::MirrorXy {
            origin: Vec2::new(f32::NAN, 0.0),
            include_original: true
        }
        .transforms()
        .is_err()
    );
    assert!(
        SymmetryRepeat::Radial {
            center: Vec2::default(),
            count: 0,
            start_angle_deg: 0.0,
            span_deg: 360.0,
            mirror_alternate: false
        }
        .transforms()
        .is_err()
    );
    assert!(
        SymmetryRepeat::Grid {
            columns: 0,
            rows: 2,
            step_x: 10.0,
            step_y: 10.0
        }
        .transforms()
        .is_err()
    );
    assert!(
        SymmetryRepeat::Translate {
            count: 0,
            dx: 1.0,
            dy: 1.0
        }
        .transforms()
        .is_err()
    );
    assert!(
        SymmetryRepeat::Transforms { items: vec![] }
            .transforms()
            .is_err()
    );

    // Patching invalid layer returns InvalidParameter.
    let mut bad_layer = InkLayer::new("Bad");
    bad_layer.push_stroke(SynthesizedStroke {
        line: rmscene::Line::default(),
        extra_value_data: Vec::new(),
    });
    assert!(matches!(
        patch_rm_layer(&[], bad_layer),
        Err(Error::InvalidParameter(_))
    ));
}
