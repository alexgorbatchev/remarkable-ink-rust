//! Declarative JSON/Rust scene schema and compiler to native v6 `.rm` scenes.

use crate::brush::{BrushConfig, SynthesizedStroke};
use crate::budget::{SceneReport, StrokeBudget, apply_stroke_budget};
use crate::compose::patch_rm_layer;
use crate::emitter::{DEFAULT_AUTHOR_UUID, InkLayer, SceneBuilder};
use crate::fill::{FillPattern, generate_fill_paths};
use crate::geometry::{
    CubicBezier, QuadraticBezier, Transform2D, Vec2, sample_arc, sample_catmull_rom, sample_circle,
    sample_ellipse, sample_rect, validate_polygon,
};
use crate::{CanvasDimensions, CanvasProfile, Error, Orientation, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const MAX_GROUP_DEPTH: usize = 64;
const MAX_REPEAT_INSTANCES: usize = 1024;
const DEFAULT_SCENE_SEED: u64 = 0x524D_5343_454E_4501;

fn default_true() -> bool {
    true
}

fn default_spline_tension() -> f32 {
    0.5
}

fn default_span_deg() -> f32 {
    360.0
}

fn default_scene_seed() -> u64 {
    DEFAULT_SCENE_SEED
}

/// Coordinate system used by points inside an [`InkScene`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CoordinateSpace {
    /// Native v6 `.rm` coordinates: `x` in `[-width/2, width/2]`, `y` in `[0, height]`.
    #[default]
    Native,
    /// Top-left page coordinates: `x` in `[0, width]`, `y` in `[0, height]`.
    TopLeft,
}

/// Reference to a brush either by name in [`InkScene::brushes`] or as an inline [`BrushConfig`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum BrushRef {
    /// Name referencing a key in [`InkScene::brushes`].
    Named(String),
    /// Inline brush configuration (supports compact preset JSON with `tool` + overrides).
    Inline(Box<BrushConfig>),
}

impl BrushRef {
    /// References a named brush style from the scene's brush table.
    pub fn named(name: impl Into<String>) -> Self {
        Self::Named(name.into())
    }

    /// Embeds an inline [`BrushConfig`].
    pub fn inline(config: BrushConfig) -> Self {
        Self::Inline(Box::new(config))
    }
}

impl From<&str> for BrushRef {
    fn from(name: &str) -> Self {
        Self::Named(name.to_owned())
    }
}

impl From<String> for BrushRef {
    fn from(name: String) -> Self {
        Self::Named(name)
    }
}

impl From<BrushConfig> for BrushRef {
    fn from(config: BrushConfig) -> Self {
        Self::Inline(Box::new(config))
    }
}

/// Procedural fill specification pairing a [`FillPattern`] with a [`BrushRef`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FillSpec {
    pub pattern: FillPattern,
    pub brush: BrushRef,
}

impl FillSpec {
    /// Creates a new fill specification.
    pub fn new(pattern: FillPattern, brush: impl Into<BrushRef>) -> Self {
        Self {
            pattern,
            brush: brush.into(),
        }
    }
}

/// Symmetry or repetition generator applied to a [`SceneElement::Group`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "kind")]
pub enum SymmetryRepeat {
    /// Reflect across the vertical line `x = axis_x`.
    MirrorX {
        #[serde(default)]
        axis_x: f32,
        #[serde(default = "default_true")]
        include_original: bool,
    },
    /// Reflect across the horizontal line `y = axis_y`.
    MirrorY {
        #[serde(default)]
        axis_y: f32,
        #[serde(default = "default_true")]
        include_original: bool,
    },
    /// Four-way reflection across both axes passing through `origin`.
    MirrorXy {
        #[serde(default)]
        origin: Vec2,
        #[serde(default = "default_true")]
        include_original: bool,
    },
    /// N-fold radial rotational symmetry around `center`.
    Radial {
        #[serde(default)]
        center: Vec2,
        count: usize,
        #[serde(default)]
        start_angle_deg: f32,
        #[serde(default = "default_span_deg")]
        span_deg: f32,
        #[serde(default)]
        mirror_alternate: bool,
    },
    /// Regular 2D grid repetition (`columns * rows` copies).
    Grid {
        columns: usize,
        rows: usize,
        step_x: f32,
        step_y: f32,
    },
    /// Linear translation repetition (`count` copies spaced by `(dx, dy)`).
    Translate { count: usize, dx: f32, dy: f32 },
    /// Explicit sequence of affine transforms.
    Transforms { items: Vec<Transform2D> },
}

impl SymmetryRepeat {
    /// Expands this repeater into its deterministic sequence of [`Transform2D`] instances.
    pub fn transforms(&self) -> Result<Vec<Transform2D>> {
        match self {
            Self::MirrorX {
                axis_x,
                include_original,
            } => {
                if !axis_x.is_finite() {
                    return Err(Error::InvalidParameter(
                        "mirror-x axis_x must be finite".into(),
                    ));
                }
                let mut out = Vec::with_capacity(2);
                if *include_original {
                    out.push(Transform2D::identity());
                }
                out.push(Transform2D::mirror_x(*axis_x));
                Ok(out)
            }
            Self::MirrorY {
                axis_y,
                include_original,
            } => {
                if !axis_y.is_finite() {
                    return Err(Error::InvalidParameter(
                        "mirror-y axis_y must be finite".into(),
                    ));
                }
                let mut out = Vec::with_capacity(2);
                if *include_original {
                    out.push(Transform2D::identity());
                }
                out.push(Transform2D::mirror_y(*axis_y));
                Ok(out)
            }
            Self::MirrorXy {
                origin,
                include_original,
            } => {
                if !origin.is_finite() {
                    return Err(Error::InvalidParameter(
                        "mirror-xy origin must be finite".into(),
                    ));
                }
                let mx = Transform2D::mirror_x(origin.x);
                let my = Transform2D::mirror_y(origin.y);
                let mut out = Vec::with_capacity(4);
                if *include_original {
                    out.push(Transform2D::identity());
                }
                out.push(mx);
                out.push(my);
                out.push(mx.then(my));
                Ok(out)
            }
            Self::Radial {
                center,
                count,
                start_angle_deg,
                span_deg,
                mirror_alternate,
            } => {
                if !center.is_finite() || !start_angle_deg.is_finite() || !span_deg.is_finite() {
                    return Err(Error::InvalidParameter(
                        "radial repeat center and angles must be finite".into(),
                    ));
                }
                if *count == 0 || *count > MAX_REPEAT_INSTANCES {
                    return Err(Error::InvalidParameter(format!(
                        "radial repeat count must be within 1..={MAX_REPEAT_INSTANCES}, got {count}"
                    )));
                }
                let step = *span_deg / *count as f32;
                let mut out = Vec::with_capacity(*count);
                for i in 0..*count {
                    let angle = *start_angle_deg + step * i as f32;
                    let mut tf = Transform2D::identity();
                    if *mirror_alternate && i % 2 == 1 {
                        tf = tf.then(Transform2D::mirror_x(center.x));
                    }
                    tf = tf.then(Transform2D::rotate_around(*center, angle));
                    out.push(tf);
                }
                Ok(out)
            }
            Self::Grid {
                columns,
                rows,
                step_x,
                step_y,
            } => {
                if !step_x.is_finite() || !step_y.is_finite() {
                    return Err(Error::InvalidParameter(
                        "grid repeat steps must be finite".into(),
                    ));
                }
                let total = columns.checked_mul(*rows).unwrap_or(usize::MAX);
                if *columns == 0 || *rows == 0 || total > MAX_REPEAT_INSTANCES {
                    return Err(Error::InvalidParameter(format!(
                        "grid repeat columns*rows must be within 1..={MAX_REPEAT_INSTANCES}"
                    )));
                }
                let mut out = Vec::with_capacity(total);
                for r in 0..*rows {
                    for c in 0..*columns {
                        out.push(Transform2D::translate(
                            c as f32 * *step_x,
                            r as f32 * *step_y,
                        ));
                    }
                }
                Ok(out)
            }
            Self::Translate { count, dx, dy } => {
                if !dx.is_finite() || !dy.is_finite() {
                    return Err(Error::InvalidParameter(
                        "translate repeat offsets must be finite".into(),
                    ));
                }
                if *count == 0 || *count > MAX_REPEAT_INSTANCES {
                    return Err(Error::InvalidParameter(format!(
                        "translate repeat count must be within 1..={MAX_REPEAT_INSTANCES}, got {count}"
                    )));
                }
                let mut out = Vec::with_capacity(*count);
                for i in 0..*count {
                    out.push(Transform2D::translate(i as f32 * *dx, i as f32 * *dy));
                }
                Ok(out)
            }
            Self::Transforms { items } => {
                if items.is_empty() || items.len() > MAX_REPEAT_INSTANCES {
                    return Err(Error::InvalidParameter(format!(
                        "transforms repeat must contain 1..={MAX_REPEAT_INSTANCES} entries"
                    )));
                }
                if items.iter().any(|t| !t.is_finite()) {
                    return Err(Error::InvalidParameter(
                        "transforms repeat entries must be finite".into(),
                    ));
                }
                Ok(items.clone())
            }
        }
    }
}

/// Declarative vector primitive or transform/symmetry group within a [`SceneLayer`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "type")]
pub enum SceneElement {
    /// Open or closed polyline with optional outline brush and/or procedural fill.
    Polyline {
        points: Vec<Vec2>,
        #[serde(default)]
        closed: bool,
        #[serde(default)]
        brush: Option<BrushRef>,
        #[serde(default)]
        fill: Option<FillSpec>,
    },
    /// Quadratic Bezier curve.
    QuadraticBezier {
        p0: Vec2,
        p1: Vec2,
        p2: Vec2,
        brush: BrushRef,
    },
    /// Cubic Bezier curve.
    CubicBezier {
        p0: Vec2,
        p1: Vec2,
        p2: Vec2,
        p3: Vec2,
        brush: BrushRef,
    },
    /// Smooth centripetal Catmull-Rom spline through control points.
    SmoothSpline {
        points: Vec<Vec2>,
        #[serde(default)]
        closed: bool,
        #[serde(default = "default_spline_tension")]
        tension: f32,
        #[serde(default)]
        brush: Option<BrushRef>,
        #[serde(default)]
        fill: Option<FillSpec>,
    },
    /// Circular or elliptical arc.
    Arc {
        center: Vec2,
        #[serde(alias = "radius")]
        radius_x: f32,
        #[serde(default)]
        radius_y: Option<f32>,
        start_angle_deg: f32,
        end_angle_deg: f32,
        #[serde(default)]
        rotation_deg: f32,
        brush: BrushRef,
    },
    /// Closed circle with optional outline brush and/or procedural fill.
    Circle {
        center: Vec2,
        radius: f32,
        #[serde(default)]
        brush: Option<BrushRef>,
        #[serde(default)]
        fill: Option<FillSpec>,
    },
    /// Closed ellipse with optional rotation, outline brush, and/or procedural fill.
    Ellipse {
        center: Vec2,
        radius_x: f32,
        radius_y: f32,
        #[serde(default)]
        rotation_deg: f32,
        #[serde(default)]
        brush: Option<BrushRef>,
        #[serde(default)]
        fill: Option<FillSpec>,
    },
    /// Closed axis-aligned or rotated rectangle with optional corner radius, outline, and/or fill.
    Rect {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        #[serde(default)]
        corner_radius: f32,
        #[serde(default)]
        rotation_deg: f32,
        #[serde(default)]
        brush: Option<BrushRef>,
        #[serde(default)]
        fill: Option<FillSpec>,
    },
    /// Closed polygon with optional outline brush and/or procedural fill.
    Polygon {
        points: Vec<Vec2>,
        #[serde(default)]
        brush: Option<BrushRef>,
        #[serde(default)]
        fill: Option<FillSpec>,
    },
    /// Nested element group with optional affine transform and symmetry/grid repeater.
    Group {
        #[serde(default)]
        transform: Option<Transform2D>,
        #[serde(default)]
        repeat: Option<SymmetryRepeat>,
        elements: Vec<SceneElement>,
    },
}

/// Named layer inside a declarative [`InkScene`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneLayer {
    pub name: String,
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default)]
    pub transform: Option<Transform2D>,
    #[serde(default)]
    pub elements: Vec<SceneElement>,
}

impl SceneLayer {
    /// Creates a new visible empty scene layer.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            visible: true,
            transform: None,
            elements: Vec::new(),
        }
    }

    /// Sets initial layer visibility.
    pub fn visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    /// Sets an optional 2D affine transform applied to all elements in this layer.
    pub fn transform(mut self, transform: Transform2D) -> Self {
        self.transform = Some(transform);
        self
    }

    /// Appends a single [`SceneElement`] to this layer.
    pub fn push(&mut self, element: SceneElement) -> &mut Self {
        self.elements.push(element);
        self
    }

    /// Builder helper adding elements to this layer.
    pub fn with_elements(mut self, elements: impl IntoIterator<Item = SceneElement>) -> Self {
        self.elements.extend(elements);
        self
    }
}

/// Compact declarative scene schema compiled into valid v6 `.rm` scenes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InkScene {
    pub profile: CanvasProfile,
    #[serde(default)]
    pub orientation: Orientation,
    #[serde(default)]
    pub coordinate_space: CoordinateSpace,
    #[serde(default)]
    pub brushes: BTreeMap<String, BrushConfig>,
    #[serde(default)]
    pub layers: Vec<SceneLayer>,
    #[serde(default)]
    pub budget: Option<StrokeBudget>,
    #[serde(default = "default_true")]
    pub background_visible: bool,
    #[serde(default = "default_true")]
    pub root_document_visible: bool,
    #[serde(default)]
    pub author_uuid: Option<[u8; 16]>,
    #[serde(default = "default_scene_seed")]
    pub seed: u64,
}

impl InkScene {
    /// Creates a new empty declarative scene for `profile` and `orientation`.
    pub fn new(profile: CanvasProfile, orientation: Orientation) -> Self {
        Self {
            profile,
            orientation,
            coordinate_space: CoordinateSpace::Native,
            brushes: BTreeMap::new(),
            layers: Vec::new(),
            budget: None,
            background_visible: true,
            root_document_visible: true,
            author_uuid: None,
            seed: DEFAULT_SCENE_SEED,
        }
    }

    /// Sets the coordinate system for scene geometry.
    pub fn coordinate_space(mut self, space: CoordinateSpace) -> Self {
        self.coordinate_space = space;
        self
    }

    /// Registers a named reusable brush preset in `self.brushes`.
    pub fn with_brush(mut self, name: impl Into<String>, brush: BrushConfig) -> Self {
        self.brushes.insert(name.into(), brush);
        self
    }

    /// Appends a named [`SceneLayer`] to the scene.
    pub fn with_layer(mut self, layer: SceneLayer) -> Self {
        self.layers.push(layer);
        self
    }

    /// Sets an optional [`StrokeBudget`] enforced during [`InkScene::compile`].
    pub fn with_budget(mut self, budget: StrokeBudget) -> Self {
        self.budget = Some(budget);
        self
    }

    /// Sets the deterministic base seed for this scene.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Deserializes an [`InkScene`] from JSON.
    pub fn from_json(json: &str) -> Result<Self> {
        Ok(serde_json::from_str(json)?)
    }

    /// Serializes this [`InkScene`] to compact JSON.
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    /// Serializes this [`InkScene`] to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Returns hardware canvas dimensions for this scene's profile and orientation.
    pub const fn dimensions(&self) -> CanvasDimensions {
        self.profile.dimensions(self.orientation)
    }

    /// Compiles a single named layer from this scene into an [`InkLayer`].
    pub fn compile_layer(&self, layer_name: &str) -> Result<InkLayer> {
        let layer = self
            .layers
            .iter()
            .find(|l| l.name == layer_name)
            .ok_or_else(|| Error::LayerNotFound(layer_name.to_owned()))?;
        self.compile_scene_layer(layer)
    }

    /// Compiles an arbitrary [`SceneLayer`] using this scene's canvas profile, coordinate space,
    /// brush style table, and seed.
    pub fn compile_scene_layer(&self, layer: &SceneLayer) -> Result<InkLayer> {
        let to_native = self.to_native_transform();
        let layer_tf = match layer.transform {
            Some(tf) => {
                if !tf.is_finite() {
                    return Err(Error::InvalidParameter(format!(
                        "layer '{}' transform contains non-finite values",
                        layer.name
                    )));
                }
                tf.then(to_native)
            }
            None => to_native,
        };

        let mut out = InkLayer::new(layer.name.clone()).visible(layer.visible);
        let mut stroke_salt = mix_layer_seed(self.seed, &layer.name);
        for element in &layer.elements {
            self.compile_element(element, layer_tf, 0, &mut stroke_salt, &mut out.strokes)?;
        }
        Ok(out)
    }

    /// Compiles this scene into a [`CompiledScene`] using `self.budget` if set.
    pub fn compile(&self) -> Result<CompiledScene> {
        let budget = self.budget.clone().unwrap_or_default();
        self.compile_with_budget(&budget)
    }

    /// Compiles this scene into a [`CompiledScene`] while enforcing `budget`.
    pub fn compile_with_budget(&self, budget: &StrokeBudget) -> Result<CompiledScene> {
        budget.validate()?;
        for (name, brush) in &self.brushes {
            brush.validate().map_err(|err| {
                Error::InvalidParameter(format!("brush '{name}' is invalid: {err}"))
            })?;
        }

        let mut compiled_layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            compiled_layers.push(self.compile_scene_layer(layer)?);
        }

        let mut report =
            apply_stroke_budget(&mut compiled_layers, budget, self.profile, self.orientation)?;

        let mut builder =
            SceneBuilder::new().with_author_uuid(self.author_uuid.unwrap_or(DEFAULT_AUTHOR_UUID));
        builder.background_visible = self.background_visible;
        builder.root_document_visible = self.root_document_visible;
        for layer in &compiled_layers {
            builder.add_layer(layer.clone());
        }

        let scene = builder.build_scene()?;
        let rm_bytes = scene.to_bytes()?;
        report.actual_bytes = Some(rm_bytes.len());
        if let Some(max_bytes) = budget.max_bytes
            && rm_bytes.len() > max_bytes
        {
            report.within_budget = false;
        }

        Ok(CompiledScene {
            layers: compiled_layers,
            scene,
            rm_bytes,
            report,
        })
    }

    /// Compiles `layer_name` from this scene and patches it into an existing `.rm` byte buffer
    /// while preserving all sibling layers.
    pub fn patch_layer_in_rm(&self, rm_bytes: &[u8], layer_name: &str) -> Result<Vec<u8>> {
        let layer = self.compile_layer(layer_name)?;
        patch_rm_layer(rm_bytes, layer)
    }

    fn to_native_transform(&self) -> Transform2D {
        match self.coordinate_space {
            CoordinateSpace::Native => Transform2D::identity(),
            CoordinateSpace::TopLeft => {
                let dims = self.dimensions();
                Transform2D::translate(-dims.width * 0.5, 0.0)
            }
        }
    }

    fn resolve_brush<'a>(&'a self, brush_ref: &'a BrushRef) -> Result<&'a BrushConfig> {
        match brush_ref {
            BrushRef::Named(name) => self
                .brushes
                .get(name)
                .ok_or_else(|| Error::UnknownBrush(name.clone())),
            BrushRef::Inline(cfg) => Ok(cfg.as_ref()),
        }
    }

    fn compile_element(
        &self,
        element: &SceneElement,
        current_tf: Transform2D,
        depth: usize,
        stroke_salt: &mut u64,
        out: &mut Vec<SynthesizedStroke>,
    ) -> Result<()> {
        if depth > MAX_GROUP_DEPTH {
            return Err(Error::InvalidParameter(format!(
                "scene group nesting exceeded maximum depth {MAX_GROUP_DEPTH}"
            )));
        }

        let scale_hint = current_tf.max_scale().max(0.05);

        match element {
            SceneElement::Polyline {
                points,
                closed,
                brush,
                fill,
            } => {
                if brush.is_none() && fill.is_none() {
                    return Err(Error::InvalidParameter(
                        "polyline must specify at least a brush or fill".into(),
                    ));
                }
                if points.is_empty() {
                    return Err(Error::InvalidParameter(
                        "polyline must contain at least one point".into(),
                    ));
                }
                if points.iter().any(|p| !p.is_finite()) {
                    return Err(Error::InvalidParameter(
                        "polyline points must be finite".into(),
                    ));
                }
                if let Some(fill_spec) = fill {
                    self.emit_fill(points, fill_spec, current_tf, stroke_salt, out)?;
                }
                if let Some(brush_ref) = brush {
                    let mut path = points.clone();
                    if *closed
                        && path.len() >= 2
                        && path[0].distance(*path.last().unwrap_or(&path[0])) > 1e-4
                    {
                        path.push(path[0]);
                    }
                    self.emit_polyline(&path, brush_ref, current_tf, stroke_salt, out)?;
                }
            }
            SceneElement::QuadraticBezier { p0, p1, p2, brush } => {
                let cfg = self.resolve_brush(brush)?;
                let curve = QuadraticBezier::new(
                    current_tf.apply(*p0),
                    current_tf.apply(*p1),
                    current_tf.apply(*p2),
                );
                let stroke =
                    cfg.synthesize_quadratic(self.profile, curve, next_salt(stroke_salt))?;
                out.push(stroke);
            }
            SceneElement::CubicBezier {
                p0,
                p1,
                p2,
                p3,
                brush,
            } => {
                let cfg = self.resolve_brush(brush)?;
                let curve = CubicBezier::new(
                    current_tf.apply(*p0),
                    current_tf.apply(*p1),
                    current_tf.apply(*p2),
                    current_tf.apply(*p3),
                );
                let stroke = cfg.synthesize_cubic(self.profile, curve, next_salt(stroke_salt))?;
                out.push(stroke);
            }
            SceneElement::SmoothSpline {
                points,
                closed,
                tension,
                brush,
                fill,
            } => {
                if brush.is_none() && fill.is_none() {
                    return Err(Error::InvalidParameter(
                        "smooth-spline must specify at least a brush or fill".into(),
                    ));
                }
                let step = self.sampling_step(brush.as_ref(), fill.as_ref(), scale_hint)?;
                let sampled = sample_catmull_rom(points, *closed, *tension, step)?;
                if let Some(fill_spec) = fill {
                    self.emit_fill(&sampled, fill_spec, current_tf, stroke_salt, out)?;
                }
                if let Some(brush_ref) = brush {
                    self.emit_polyline(&sampled, brush_ref, current_tf, stroke_salt, out)?;
                }
            }
            SceneElement::Arc {
                center,
                radius_x,
                radius_y,
                start_angle_deg,
                end_angle_deg,
                rotation_deg,
                brush,
            } => {
                let cfg = self.resolve_brush(brush)?;
                cfg.validate()?;
                let step = (cfg.spacing / scale_hint).max(0.25);
                let ry = radius_y.unwrap_or(*radius_x);
                let pts = sample_arc(
                    *center,
                    *radius_x,
                    ry,
                    *start_angle_deg,
                    *end_angle_deg,
                    *rotation_deg,
                    step,
                )?;
                self.emit_polyline(&pts, brush, current_tf, stroke_salt, out)?;
            }
            SceneElement::Circle {
                center,
                radius,
                brush,
                fill,
            } => {
                if brush.is_none() && fill.is_none() {
                    return Err(Error::InvalidParameter(
                        "circle must specify at least a brush or fill".into(),
                    ));
                }
                let step = self.sampling_step(brush.as_ref(), fill.as_ref(), scale_hint)?;
                let pts = sample_circle(*center, *radius, step)?;
                self.emit_closed_shape(
                    &pts,
                    brush.as_ref(),
                    fill.as_ref(),
                    current_tf,
                    stroke_salt,
                    out,
                )?;
            }
            SceneElement::Ellipse {
                center,
                radius_x,
                radius_y,
                rotation_deg,
                brush,
                fill,
            } => {
                if brush.is_none() && fill.is_none() {
                    return Err(Error::InvalidParameter(
                        "ellipse must specify at least a brush or fill".into(),
                    ));
                }
                let step = self.sampling_step(brush.as_ref(), fill.as_ref(), scale_hint)?;
                let pts = sample_ellipse(*center, *radius_x, *radius_y, *rotation_deg, step)?;
                self.emit_closed_shape(
                    &pts,
                    brush.as_ref(),
                    fill.as_ref(),
                    current_tf,
                    stroke_salt,
                    out,
                )?;
            }
            SceneElement::Rect {
                x,
                y,
                width,
                height,
                corner_radius,
                rotation_deg,
                brush,
                fill,
            } => {
                if brush.is_none() && fill.is_none() {
                    return Err(Error::InvalidParameter(
                        "rect must specify at least a brush or fill".into(),
                    ));
                }
                let step = self.sampling_step(brush.as_ref(), fill.as_ref(), scale_hint)?;
                let pts =
                    sample_rect(*x, *y, *width, *height, *corner_radius, *rotation_deg, step)?;
                self.emit_closed_shape(
                    &pts,
                    brush.as_ref(),
                    fill.as_ref(),
                    current_tf,
                    stroke_salt,
                    out,
                )?;
            }
            SceneElement::Polygon {
                points,
                brush,
                fill,
            } => {
                if brush.is_none() && fill.is_none() {
                    return Err(Error::InvalidParameter(
                        "polygon must specify at least a brush or fill".into(),
                    ));
                }
                let ring = validate_polygon(points)?;
                let mut closed = ring.clone();
                closed.push(ring[0]);
                self.emit_closed_shape(
                    &closed,
                    brush.as_ref(),
                    fill.as_ref(),
                    current_tf,
                    stroke_salt,
                    out,
                )?;
            }
            SceneElement::Group {
                transform,
                repeat,
                elements,
            } => {
                let group_tf = match transform {
                    Some(tf) => {
                        if !tf.is_finite() {
                            return Err(Error::InvalidParameter(
                                "group transform contains non-finite values".into(),
                            ));
                        }
                        tf.then(current_tf)
                    }
                    None => current_tf,
                };
                let instances = match repeat {
                    Some(rep) => rep.transforms()?,
                    None => vec![Transform2D::identity()],
                };
                for instance_tf in instances {
                    let effective_tf = instance_tf.then(group_tf);
                    for child in elements {
                        self.compile_element(child, effective_tf, depth + 1, stroke_salt, out)?;
                    }
                }
            }
        }

        Ok(())
    }

    fn sampling_step(
        &self,
        brush: Option<&BrushRef>,
        fill: Option<&FillSpec>,
        scale_hint: f32,
    ) -> Result<f32> {
        let base_spacing = if let Some(b) = brush {
            let cfg = self.resolve_brush(b)?;
            cfg.validate()?;
            cfg.spacing
        } else if let Some(f) = fill {
            let cfg = self.resolve_brush(&f.brush)?;
            cfg.validate()?;
            cfg.spacing
        } else {
            4.0
        };
        Ok((base_spacing / scale_hint).max(0.25))
    }

    fn emit_closed_shape(
        &self,
        closed_ring: &[Vec2],
        brush: Option<&BrushRef>,
        fill: Option<&FillSpec>,
        current_tf: Transform2D,
        stroke_salt: &mut u64,
        out: &mut Vec<SynthesizedStroke>,
    ) -> Result<()> {
        if let Some(fill_spec) = fill {
            self.emit_fill(closed_ring, fill_spec, current_tf, stroke_salt, out)?;
        }
        if let Some(brush_ref) = brush {
            self.emit_polyline(closed_ring, brush_ref, current_tf, stroke_salt, out)?;
        }
        Ok(())
    }

    fn emit_fill(
        &self,
        polygon: &[Vec2],
        fill_spec: &FillSpec,
        current_tf: Transform2D,
        stroke_salt: &mut u64,
        out: &mut Vec<SynthesizedStroke>,
    ) -> Result<()> {
        let cfg = self.resolve_brush(&fill_spec.brush)?;
        cfg.validate()?;
        let paths = generate_fill_paths(polygon, &fill_spec.pattern)?;
        for path in paths {
            let transformed: Vec<Vec2> = path.into_iter().map(|p| current_tf.apply(p)).collect();
            let stroke =
                cfg.synthesize_polyline(self.profile, &transformed, next_salt(stroke_salt))?;
            out.push(stroke);
        }
        Ok(())
    }

    fn emit_polyline(
        &self,
        points: &[Vec2],
        brush_ref: &BrushRef,
        current_tf: Transform2D,
        stroke_salt: &mut u64,
        out: &mut Vec<SynthesizedStroke>,
    ) -> Result<()> {
        let cfg = self.resolve_brush(brush_ref)?;
        let transformed: Vec<Vec2> = points.iter().map(|&p| current_tf.apply(p)).collect();
        let stroke = cfg.synthesize_polyline(self.profile, &transformed, next_salt(stroke_salt))?;
        out.push(stroke);
        Ok(())
    }
}

/// Output of compiling a declarative [`InkScene`].
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledScene {
    /// Compiled layers after any stroke/point/byte budget enforcement.
    pub layers: Vec<InkLayer>,
    /// Constructed valid v6 [`rmscene::Scene`].
    pub scene: rmscene::Scene,
    /// Encoded binary v6 `.rm` payload ready to write or upload.
    pub rm_bytes: Vec<u8>,
    /// Structured compilation and budgeting diagnostics.
    pub report: SceneReport,
}

impl CompiledScene {
    /// Borrows the encoded v6 `.rm` bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.rm_bytes
    }

    /// Consumes this compiled scene and returns its v6 `.rm` bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.rm_bytes
    }
}

fn mix_layer_seed(scene_seed: u64, layer_name: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64 ^ scene_seed;
    for byte in layer_name.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn next_salt(counter: &mut u64) -> u64 {
    let current = *counter;
    *counter = counter.wrapping_add(1);
    current
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brush::BrushTool;
    use crate::palette::{InkColor, NamedColor, Rgba};

    #[test]
    fn compact_json_scene_deserializes_and_compiles_deterministically() {
        let json = r#"{
            "profile": "paper-pro",
            "orientation": "portrait",
            "coordinate_space": "top-left",
            "brushes": {
                "ink": { "tool": "fineliner", "tier": "thin", "color": { "named": "black" } },
                "wash": { "tool": "shader", "color": { "rgba": { "r": 50, "g": 170, "b": 220, "a": 76 } } }
            },
            "layers": [
                {
                    "name": "Art",
                    "transform": { "translate": [0, 20] },
                    "elements": [
                        {
                            "type": "circle",
                            "center": [810, 500],
                            "radius": 140,
                            "brush": "ink",
                            "fill": {
                                "pattern": { "kind": "shader-wash", "angle_deg": 20, "spacing": 18, "passes": 2 },
                                "brush": "wash"
                            }
                        },
                        {
                            "type": "rect",
                            "x": 660,
                            "y": 720,
                            "width": 300,
                            "height": 180,
                            "corner_radius": 24,
                            "brush": "ink"
                        }
                    ]
                }
            ]
        }"#;

        let scene = InkScene::from_json(json).unwrap();
        let a = scene.compile().unwrap();
        let b = scene.compile().unwrap();
        assert_eq!(a.rm_bytes, b.rm_bytes);
        assert_eq!(a.report.layer_count, 1);
        assert!(a.report.final_strokes >= 10);
        assert_eq!(a.report.actual_bytes, Some(a.rm_bytes.len()));

        let parsed = rmscene::parse(a.as_bytes()).unwrap();
        assert_eq!(parsed.to_bytes().unwrap(), a.rm_bytes);

        // Verify top-left (810, 500) + translate(0, 20) mapped to native x ~= 0, y ~= 520.
        let min_x = parsed
            .line_items()
            .flat_map(|l| l.item.value.iter())
            .flat_map(|l| l.points.iter())
            .map(|p| p.x)
            .fold(f32::INFINITY, f32::min);
        let max_x = parsed
            .line_items()
            .flat_map(|l| l.item.value.iter())
            .flat_map(|l| l.points.iter())
            .map(|p| p.x)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(min_x < -100.0 && max_x > 100.0);
        assert!((min_x + max_x).abs() < 15.0);
    }

    #[test]
    fn unknown_brush_and_missing_layer_return_typed_errors() {
        let scene = InkScene::new(CanvasProfile::PaperPro, Orientation::Portrait).with_layer(
            SceneLayer::new("L1").with_elements([SceneElement::Circle {
                center: Vec2::new(0.0, 400.0),
                radius: 50.0,
                brush: Some(BrushRef::named("missing")),
                fill: None,
            }]),
        );
        assert!(matches!(scene.compile(), Err(Error::UnknownBrush(name)) if name == "missing"));
        assert!(
            matches!(scene.compile_layer("NoSuchLayer"), Err(Error::LayerNotFound(name)) if name == "NoSuchLayer")
        );

        let empty_shape = InkScene::new(CanvasProfile::Remarkable2, Orientation::Portrait)
            .with_brush("pen", BrushConfig::preset(BrushTool::Fineliner))
            .with_layer(SceneLayer::new("L1").with_elements([SceneElement::Polygon {
                points: vec![
                    Vec2::new(0.0, 0.0),
                    Vec2::new(10.0, 0.0),
                    Vec2::new(10.0, 10.0),
                ],
                brush: None,
                fill: None,
            }]));
        assert!(matches!(
            empty_shape.compile(),
            Err(Error::InvalidParameter(_))
        ));

        let valid_roundtrip = InkScene::new(CanvasProfile::PaperProMove, Orientation::Landscape)
            .with_brush(
                "p",
                BrushConfig::preset(BrushTool::Calligraphy)
                    .color(InkColor::Rgba(Rgba::rgb(20, 40, 200))),
            )
            .with_layer(
                SceneLayer::new("Main").with_elements([SceneElement::Polyline {
                    points: vec![Vec2::new(-50.0, 100.0), Vec2::new(50.0, 100.0)],
                    closed: false,
                    brush: Some(BrushRef::inline(
                        BrushConfig::preset(BrushTool::Fineliner)
                            .color(InkColor::Named(NamedColor::Black)),
                    )),
                    fill: None,
                }]),
            );
        let pretty = valid_roundtrip.to_json_pretty().unwrap();
        let compact = valid_roundtrip.to_json().unwrap();
        assert_eq!(InkScene::from_json(&pretty).unwrap(), valid_roundtrip);
        assert_eq!(InkScene::from_json(&compact).unwrap(), valid_roundtrip);
    }
}
