//! Stroke-count, point-count, and byte-size budgeting with curvature-adaptive simplification.

use crate::brush::SynthesizedStroke;
use crate::emitter::InkLayer;
use crate::geometry::{Vec2, simplify_indices_adaptive};
use crate::{CanvasProfile, Error, Orientation, Result};
use serde::{Deserialize, Serialize};

/// Conservative base byte overhead for v6 `.rm` file header, authors, migration, page, root node, and scene info.
pub const SCENE_HEADER_OVERHEAD_BYTES: usize = 220;
/// Conservative byte overhead per layer (`Tree`, `GroupItem`, `Node` blocks, excluding name bytes).
pub const LAYER_OVERHEAD_BYTES: usize = 112;
/// Conservative byte overhead per v2 `LineItem` stroke block (excluding point payload and extension bytes).
pub const STROKE_OVERHEAD_BYTES: usize = 72;
/// Exact encoded size in bytes of one v2 `rmscene::Point`.
pub const BYTES_PER_POINT_V2: usize = 14;

fn default_curvature_weight() -> f32 {
    0.5
}

fn default_min_points_per_stroke() -> usize {
    2
}

/// Resource caps and simplification policy applied to compiled ink layers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StrokeBudget {
    /// Maximum total strokes across all layers (`None` = unlimited).
    #[serde(default)]
    pub max_strokes: Option<usize>,
    /// Maximum total points across all layers (`None` = unlimited).
    #[serde(default)]
    pub max_points: Option<usize>,
    /// Maximum estimated/encoded `.rm` byte size (`None` = unlimited).
    #[serde(default)]
    pub max_bytes: Option<usize>,
    /// Baseline simplification tolerance in native `.rm` units (`0.0` disables proactive simplification).
    #[serde(default)]
    pub simplify_tolerance: f32,
    /// Curvature weighting factor in `[0.0, 10.0]` (`0.0` = pure Douglas-Peucker).
    #[serde(default = "default_curvature_weight")]
    pub curvature_weight: f32,
    /// Minimum points retained per non-trivial stroke (`>= 2`).
    #[serde(default = "default_min_points_per_stroke")]
    pub min_points_per_stroke: usize,
}

impl Default for StrokeBudget {
    fn default() -> Self {
        Self::unlimited()
    }
}

impl StrokeBudget {
    /// Unbounded budget with no proactive simplification.
    pub const fn unlimited() -> Self {
        Self {
            max_strokes: None,
            max_points: None,
            max_bytes: None,
            simplify_tolerance: 0.0,
            curvature_weight: 0.5,
            min_points_per_stroke: 2,
        }
    }

    /// Sets the maximum stroke cap.
    pub const fn max_strokes(mut self, limit: usize) -> Self {
        self.max_strokes = Some(limit);
        self
    }

    /// Sets the maximum point cap.
    pub const fn max_points(mut self, limit: usize) -> Self {
        self.max_points = Some(limit);
        self
    }

    /// Sets the maximum `.rm` byte-size cap.
    pub const fn max_bytes(mut self, limit: usize) -> Self {
        self.max_bytes = Some(limit);
        self
    }

    /// Sets baseline simplification tolerance in native `.rm` units.
    pub const fn simplify_tolerance(mut self, tolerance: f32) -> Self {
        self.simplify_tolerance = tolerance;
        self
    }

    /// Sets curvature weighting factor in `[0.0, 10.0]`.
    pub const fn curvature_weight(mut self, weight: f32) -> Self {
        self.curvature_weight = weight;
        self
    }

    /// Sets the minimum retained points per stroke (`>= 2`).
    pub const fn min_points_per_stroke(mut self, min_points: usize) -> Self {
        self.min_points_per_stroke = min_points;
        self
    }

    /// Returns true if any cap or baseline simplification is configured.
    pub fn has_constraints(&self) -> bool {
        self.max_strokes.is_some()
            || self.max_points.is_some()
            || self.max_bytes.is_some()
            || self.simplify_tolerance > 0.0
    }

    /// Validates all budget parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.simplify_tolerance.is_finite() || self.simplify_tolerance < 0.0 {
            return Err(Error::InvalidParameter(format!(
                "budget simplify_tolerance must be finite and non-negative, got {}",
                self.simplify_tolerance
            )));
        }
        if !self.curvature_weight.is_finite() || !(0.0..=10.0).contains(&self.curvature_weight) {
            return Err(Error::InvalidParameter(format!(
                "budget curvature_weight must be within 0.0..=10.0, got {}",
                self.curvature_weight
            )));
        }
        if self.min_points_per_stroke < 2 {
            return Err(Error::InvalidParameter(format!(
                "budget min_points_per_stroke must be at least 2, got {}",
                self.min_points_per_stroke
            )));
        }
        Ok(())
    }
}

/// Per-layer compilation and budgeting diagnostics.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerReport {
    pub name: String,
    pub visible: bool,
    pub original_strokes: usize,
    pub final_strokes: usize,
    pub original_points: usize,
    pub final_points: usize,
    pub estimated_bytes: usize,
}

/// Structured compilation and budgeting diagnostics for a synthesized scene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneReport {
    pub profile: CanvasProfile,
    pub orientation: Orientation,
    pub layer_count: usize,
    pub original_strokes: usize,
    pub final_strokes: usize,
    pub original_points: usize,
    pub final_points: usize,
    pub estimated_bytes: usize,
    pub actual_bytes: Option<usize>,
    pub points_simplified: usize,
    pub strokes_dropped: usize,
    pub budget_applied: bool,
    pub within_budget: bool,
    pub applied_tolerance: f32,
    pub layers: Vec<LayerReport>,
}

/// Conservatively estimates the encoded v6 `.rm` byte footprint of a single stroke.
pub fn estimate_stroke_bytes(stroke: &SynthesizedStroke) -> usize {
    STROKE_OVERHEAD_BYTES
        + stroke.line.points.len() * BYTES_PER_POINT_V2
        + stroke.extra_value_data.len()
}

/// Conservatively estimates the encoded v6 `.rm` byte footprint of a single layer.
pub fn estimate_layer_bytes(layer: &InkLayer) -> usize {
    LAYER_OVERHEAD_BYTES
        + layer.name.len()
        + layer
            .strokes
            .iter()
            .map(estimate_stroke_bytes)
            .sum::<usize>()
}

/// Conservatively estimates the encoded v6 `.rm` byte footprint of a full scene.
pub fn estimate_scene_bytes(layers: &[InkLayer]) -> usize {
    SCENE_HEADER_OVERHEAD_BYTES + layers.iter().map(estimate_layer_bytes).sum::<usize>()
}

/// Simplifies a synthesized stroke's point sequence while preserving exact endpoint positions,
/// dynamic brush width/pressure envelopes (such as tapered bellies and calligraphic swells), and
/// native `rmscene::Point` telemetry (speed, width, direction, pressure) on every kept vertex.
pub fn simplify_synthesized_stroke(
    stroke: &SynthesizedStroke,
    tolerance: f32,
    curvature_weight: f32,
    min_points: usize,
) -> Result<SynthesizedStroke> {
    let min_keep = min_points.max(2);
    let n = stroke.line.points.len();
    if n <= min_keep || tolerance <= 0.0 {
        return Ok(stroke.clone());
    }

    let coords: Vec<Vec2> = stroke
        .line
        .points
        .iter()
        .map(|p| Vec2::new(p.x, p.y))
        .collect();
    let kept = simplify_indices_adaptive(&coords, tolerance, curvature_weight)?;
    let kept = preserve_stroke_dynamics(&stroke.line.points, &kept, tolerance);
    if kept.len() >= n {
        return Ok(stroke.clone());
    }
    if kept.len() < min_keep {
        return Ok(decimate_synthesized_stroke(stroke, min_keep));
    }

    let mut out = stroke.clone();
    out.line.points = kept.into_iter().map(|i| stroke.line.points[i]).collect();
    Ok(out)
}

/// Re-inserts interior points whose brush width or pressure deviates materially from linear
/// interpolation between adjacent kept vertices, so simplifying straight tapered brushstrokes
/// never collapses a wide belly down to its thin feathered endpoints.
fn preserve_stroke_dynamics(
    points: &[rmscene::Point],
    initial_kept: &[usize],
    tolerance: f32,
) -> Vec<usize> {
    let n = points.len();
    if n <= 2 || initial_kept.len() < 2 {
        return initial_kept.to_vec();
    }

    let mut keep_mask = vec![false; n];
    for &idx in initial_kept {
        if idx < n {
            keep_mask[idx] = true;
        }
    }
    keep_mask[0] = true;
    keep_mask[n - 1] = true;

    let width_tol = (tolerance * 0.65).max(0.5);
    let pressure_tol = 0.14_f32;

    let mut stack: Vec<(usize, usize)> = Vec::new();
    for pair in initial_kept.windows(2) {
        if pair[1] > pair[0] + 1 {
            stack.push((pair[0], pair[1]));
        }
    }

    while let Some((a, b)) = stack.pop() {
        if b <= a + 1 {
            continue;
        }
        let span = (b - a) as f32;
        let wa = f32::from(points[a].width) * 0.25;
        let wb = f32::from(points[b].width) * 0.25;
        let pa = f32::from(points[a].pressure) / 255.0;
        let pb = f32::from(points[b].pressure) / 255.0;

        let mut best_idx = None;
        let mut best_ratio = 1.0_f32;
        for (idx, pt) in points.iter().enumerate().take(b).skip(a + 1) {
            let t = (idx - a) as f32 / span;
            let w_err = (f32::from(pt.width) * 0.25 - (wa + t * (wb - wa))).abs();
            let p_err = (f32::from(pt.pressure) / 255.0 - (pa + t * (pb - pa))).abs();
            let ratio = (w_err / width_tol).max(p_err / pressure_tol);
            if ratio > best_ratio {
                best_ratio = ratio;
                best_idx = Some(idx);
            }
        }
        if let Some(mid) = best_idx {
            keep_mask[mid] = true;
            if mid > a + 1 {
                stack.push((a, mid));
            }
            if b > mid + 1 {
                stack.push((mid, b));
            }
        }
    }

    keep_mask
        .into_iter()
        .enumerate()
        .filter_map(|(i, keep)| keep.then_some(i))
        .collect()
}

/// Uniformly decimates a stroke down to at most `target_points`, always preserving first and last points.
pub fn decimate_synthesized_stroke(
    stroke: &SynthesizedStroke,
    target_points: usize,
) -> SynthesizedStroke {
    let n = stroke.line.points.len();
    let keep = target_points.max(2);
    if n <= keep {
        return stroke.clone();
    }
    let indices = uniform_keep_indices(n, keep);
    let mut out = stroke.clone();
    out.line.points = indices.into_iter().map(|i| stroke.line.points[i]).collect();
    out
}

/// Enforces `budget` across `layers` in-place and returns a structured [`SceneReport`].
///
/// Simplification runs first (curvature-adaptive Douglas-Peucker, then uniform point decimation),
/// followed by deterministic proportional stroke thinning only if caps remain exceeded.
pub fn apply_stroke_budget(
    layers: &mut [InkLayer],
    budget: &StrokeBudget,
    profile: CanvasProfile,
    orientation: Orientation,
) -> Result<SceneReport> {
    budget.validate()?;

    let orig_per_layer: Vec<(usize, usize)> = layers
        .iter()
        .map(|l| (l.strokes.len(), l.point_count()))
        .collect();
    let original_strokes: usize = orig_per_layer.iter().map(|&(s, _)| s).sum();
    let original_points: usize = orig_per_layer.iter().map(|&(_, p)| p).sum();

    let mut applied_tolerance = 0.0_f32;
    let mut budget_applied = false;

    // Stage 1: Baseline simplification tolerance.
    if budget.simplify_tolerance > 0.0 {
        applied_tolerance = budget.simplify_tolerance;
        for layer in layers.iter_mut() {
            for stroke in &mut layer.strokes {
                let simplified = simplify_synthesized_stroke(
                    stroke,
                    budget.simplify_tolerance,
                    budget.curvature_weight,
                    budget.min_points_per_stroke,
                )?;
                if simplified.line.points.len() < stroke.line.points.len() {
                    budget_applied = true;
                }
                *stroke = simplified;
            }
        }
    }

    // Stage 2: Escalating curvature-adaptive simplification to satisfy point/byte caps before dropping strokes.
    if exceeds_points_or_bytes(layers, budget) {
        let mut tol = budget.simplify_tolerance.max(0.5);
        for _ in 0..14 {
            if !exceeds_points_or_bytes(layers, budget) {
                break;
            }
            applied_tolerance = tol;
            let mut removed_any = false;
            for layer in layers.iter_mut() {
                for stroke in &mut layer.strokes {
                    let before = stroke.line.points.len();
                    if before <= budget.min_points_per_stroke {
                        continue;
                    }
                    let simplified = simplify_synthesized_stroke(
                        stroke,
                        tol,
                        budget.curvature_weight,
                        budget.min_points_per_stroke,
                    )?;
                    if simplified.line.points.len() < before {
                        removed_any = true;
                        budget_applied = true;
                        *stroke = simplified;
                    }
                }
            }
            if tol >= 64.0 && !removed_any {
                break;
            }
            tol = (tol * 1.5).min(64.0);
        }
    }

    // Stage 2b: Proportional point decimation if still over point/byte cap while strokes have spare points.
    if exceeds_points_or_bytes(layers, budget) {
        let target_pts = target_points_for_caps(layers, budget);
        let cur_pts = total_points(layers);
        let min_possible = total_strokes(layers) * budget.min_points_per_stroke;
        if cur_pts > min_possible && target_pts < cur_pts {
            let ratio = target_pts as f32 / cur_pts.max(1) as f32;
            for layer in layers.iter_mut() {
                for stroke in &mut layer.strokes {
                    let n = stroke.line.points.len();
                    if n <= budget.min_points_per_stroke {
                        continue;
                    }
                    let desired = ((n as f32 * ratio).floor() as usize)
                        .max(budget.min_points_per_stroke)
                        .min(n);
                    if desired < n {
                        *stroke = decimate_synthesized_stroke(stroke, desired);
                        budget_applied = true;
                    }
                }
            }
            // If rounding still left us slightly above target_pts, trim longest strokes down toward min_points_per_stroke.
            while exceeds_points_or_bytes(layers, budget) {
                let mut longest: Option<(usize, usize, usize)> = None;
                for (li, layer) in layers.iter().enumerate() {
                    for (si, stroke) in layer.strokes.iter().enumerate() {
                        let len = stroke.line.points.len();
                        if len > budget.min_points_per_stroke
                            && longest.is_none_or(|(_, _, best)| len > best)
                        {
                            longest = Some((li, si, len));
                        }
                    }
                }
                let Some((li, si, len)) = longest else {
                    break;
                };
                let next_len = (len / 2).max(budget.min_points_per_stroke).min(len - 1);
                layers[li].strokes[si] =
                    decimate_synthesized_stroke(&layers[li].strokes[si], next_len);
                budget_applied = true;
            }
        }
    }

    // Stage 3: Deterministic proportional stroke thinning across layers to satisfy all caps.
    if let Some(max_strokes) = budget.max_strokes
        && total_strokes(layers) > max_strokes
    {
        thin_layers_to_stroke_count(layers, max_strokes);
        budget_applied = true;
    }

    while exceeds_points_or_bytes(layers, budget) {
        let cur_strokes = total_strokes(layers);
        if cur_strokes == 0 {
            break;
        }
        let target = compute_reduced_stroke_target(layers, budget, cur_strokes);
        thin_layers_to_stroke_count(layers, target);
        budget_applied = true;
    }

    let mut layer_reports = Vec::with_capacity(layers.len());
    for (layer, &(orig_s, orig_p)) in layers.iter().zip(&orig_per_layer) {
        layer_reports.push(LayerReport {
            name: layer.name.clone(),
            visible: layer.visible,
            original_strokes: orig_s,
            final_strokes: layer.strokes.len(),
            original_points: orig_p,
            final_points: layer.point_count(),
            estimated_bytes: estimate_layer_bytes(layer),
        });
    }

    let final_strokes = total_strokes(layers);
    let final_points = total_points(layers);
    let estimated_bytes = estimate_scene_bytes(layers);
    let within_budget = budget.max_strokes.is_none_or(|m| final_strokes <= m)
        && budget.max_points.is_none_or(|m| final_points <= m)
        && budget.max_bytes.is_none_or(|m| estimated_bytes <= m);

    Ok(SceneReport {
        profile,
        orientation,
        layer_count: layers.len(),
        original_strokes,
        final_strokes,
        original_points,
        final_points,
        estimated_bytes,
        actual_bytes: None,
        points_simplified: original_points.saturating_sub(final_points),
        strokes_dropped: original_strokes.saturating_sub(final_strokes),
        budget_applied,
        within_budget,
        applied_tolerance,
        layers: layer_reports,
    })
}

fn total_strokes(layers: &[InkLayer]) -> usize {
    layers.iter().map(|l| l.strokes.len()).sum()
}

fn total_points(layers: &[InkLayer]) -> usize {
    layers.iter().map(InkLayer::point_count).sum()
}

fn exceeds_points_or_bytes(layers: &[InkLayer], budget: &StrokeBudget) -> bool {
    budget.max_points.is_some_and(|m| total_points(layers) > m)
        || budget
            .max_bytes
            .is_some_and(|m| estimate_scene_bytes(layers) > m)
}

fn target_points_for_caps(layers: &[InkLayer], budget: &StrokeBudget) -> usize {
    let mut target = total_points(layers);
    if let Some(mp) = budget.max_points {
        target = target.min(mp);
    }
    if let Some(mb) = budget.max_bytes {
        let fixed_overhead = SCENE_HEADER_OVERHEAD_BYTES
            + layers
                .iter()
                .map(|l| LAYER_OVERHEAD_BYTES + l.name.len())
                .sum::<usize>()
            + layers
                .iter()
                .flat_map(|l| l.strokes.iter())
                .map(|s| STROKE_OVERHEAD_BYTES + s.extra_value_data.len())
                .sum::<usize>();
        let available_point_bytes = mb.saturating_sub(fixed_overhead);
        target = target.min(available_point_bytes / BYTES_PER_POINT_V2);
    }
    target
}

fn compute_reduced_stroke_target(
    layers: &[InkLayer],
    budget: &StrokeBudget,
    cur_strokes: usize,
) -> usize {
    let mut target = cur_strokes.saturating_sub(1);
    if let Some(mp) = budget.max_points {
        let cur_pts = total_points(layers).max(1);
        let scaled = ((cur_strokes as f64) * (mp as f64) / (cur_pts as f64)).floor() as usize;
        target = target.min(scaled);
    }
    if let Some(mb) = budget.max_bytes {
        let base = SCENE_HEADER_OVERHEAD_BYTES
            + layers
                .iter()
                .map(|l| LAYER_OVERHEAD_BYTES + l.name.len())
                .sum::<usize>();
        if mb <= base {
            return 0;
        }
        let stroke_bytes = estimate_scene_bytes(layers).saturating_sub(base).max(1);
        let budget_for_strokes = mb - base;
        let scaled = ((cur_strokes as f64) * (budget_for_strokes as f64) / (stroke_bytes as f64))
            .floor() as usize;
        target = target.min(scaled);
    }
    target.min(cur_strokes.saturating_sub(1))
}

fn thin_layers_to_stroke_count(layers: &mut [InkLayer], target: usize) {
    let total = total_strokes(layers);
    if target >= total {
        return;
    }
    if target == 0 {
        for layer in layers.iter_mut() {
            layer.strokes.clear();
        }
        return;
    }

    // Proportional quotas with largest-remainder distribution so every non-empty layer retains
    // fair representation deterministically.
    let mut quotas = vec![0usize; layers.len()];
    let mut remainders: Vec<(usize, f64)> = Vec::with_capacity(layers.len());
    let mut assigned = 0usize;

    for (i, layer) in layers.iter().enumerate() {
        let exact = (layer.strokes.len() as f64) * (target as f64) / (total as f64);
        let base = (exact.floor() as usize).min(layer.strokes.len());
        quotas[i] = base;
        assigned += base;
        remainders.push((i, exact - base as f64));
    }

    remainders.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut remaining = target.saturating_sub(assigned);
    for (idx, _) in remainders {
        if remaining == 0 {
            break;
        }
        if quotas[idx] < layers[idx].strokes.len() {
            quotas[idx] += 1;
            remaining -= 1;
        }
    }

    for (layer, keep) in layers.iter_mut().zip(quotas) {
        if keep < layer.strokes.len() {
            let indices = uniform_keep_indices(layer.strokes.len(), keep);
            let mut next = Vec::with_capacity(indices.len());
            for idx in indices {
                next.push(layer.strokes[idx].clone());
            }
            layer.strokes = next;
        }
    }
}

fn uniform_keep_indices(len: usize, keep: usize) -> Vec<usize> {
    if keep == 0 || len == 0 {
        return Vec::new();
    }
    if keep >= len {
        return (0..len).collect();
    }
    if keep == 1 {
        return vec![0];
    }
    let mut out = Vec::with_capacity(keep);
    for i in 0..keep {
        let idx = (i * (len - 1) + (keep - 1) / 2) / (keep - 1);
        out.push(idx.min(len - 1));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brush::{BrushConfig, BrushTool};
    use crate::emitter::SceneBuilder;

    fn sample_layers(stroke_count: usize) -> Vec<InkLayer> {
        let brush = BrushConfig::preset(BrushTool::Fineliner).spacing(4.0);
        let mut layer = InkLayer::new("Hatch");
        for i in 0..stroke_count {
            let y = 100.0 + i as f32 * 10.0;
            let s = brush
                .synthesize_polyline(
                    CanvasProfile::PaperPro,
                    &[
                        Vec2::new(-200.0, y),
                        Vec2::new(0.0, y + 12.0),
                        Vec2::new(200.0, y),
                    ],
                    i as u64,
                )
                .unwrap();
            layer.push_stroke(s);
        }
        vec![layer]
    }

    #[test]
    fn budget_simplifies_points_before_dropping_strokes() {
        let mut layers = sample_layers(10);
        let orig_points = layers[0].point_count();
        assert!(orig_points > 500);

        // Set point cap that can be satisfied purely by simplifying points without dropping strokes.
        let budget = StrokeBudget::unlimited().max_points(60);
        let report = apply_stroke_budget(
            &mut layers,
            &budget,
            CanvasProfile::PaperPro,
            Orientation::Portrait,
        )
        .unwrap();
        assert!(report.budget_applied);
        assert!(report.within_budget);
        assert_eq!(report.final_strokes, 10);
        assert_eq!(report.strokes_dropped, 0);
        assert!(report.final_points <= 60);
        assert!(report.points_simplified > 400);
        for s in &layers[0].strokes {
            assert!(s.line.points.len() >= 2);
            assert_eq!(s.line.points[0].x, -200.0);
            assert_eq!(s.line.points.last().unwrap().x, 200.0);
        }
    }

    #[test]
    fn budget_enforces_max_strokes_and_max_bytes_deterministically() {
        let mut layers_a = sample_layers(30);
        let mut layers_b = layers_a.clone();
        let budget = StrokeBudget::unlimited()
            .max_strokes(12)
            .max_bytes(2_500)
            .simplify_tolerance(0.5);

        let report_a = apply_stroke_budget(
            &mut layers_a,
            &budget,
            CanvasProfile::PaperPro,
            Orientation::Portrait,
        )
        .unwrap();
        let report_b = apply_stroke_budget(
            &mut layers_b,
            &budget,
            CanvasProfile::PaperPro,
            Orientation::Portrait,
        )
        .unwrap();

        assert_eq!(layers_a, layers_b);
        assert_eq!(report_a, report_b);
        assert!(report_a.within_budget);
        assert!(report_a.final_strokes <= 12);
        assert!(report_a.estimated_bytes <= 2_500);

        let mut builder = SceneBuilder::new();
        for layer in layers_a {
            builder.add_layer(layer);
        }
        let actual_bytes = builder.to_rm_bytes().unwrap();
        assert!(
            actual_bytes.len() <= 2_500,
            "actual {} exceeded budget 2500",
            actual_bytes.len()
        );
    }

    #[test]
    fn impossible_byte_budget_reports_not_within_budget_without_corrupting() {
        let mut layers = sample_layers(5);
        let budget = StrokeBudget::unlimited().max_bytes(50);
        let report = apply_stroke_budget(
            &mut layers,
            &budget,
            CanvasProfile::Remarkable2,
            Orientation::Portrait,
        )
        .unwrap();
        assert_eq!(report.final_strokes, 0);
        assert!(!report.within_budget);
    }

    #[test]
    fn budget_validation_rejects_invalid_values() {
        assert!(
            StrokeBudget::unlimited()
                .simplify_tolerance(-1.0)
                .validate()
                .is_err()
        );
        assert!(
            StrokeBudget::unlimited()
                .curvature_weight(20.0)
                .validate()
                .is_err()
        );
        assert!(
            StrokeBudget::unlimited()
                .min_points_per_stroke(1)
                .validate()
                .is_err()
        );
    }

    #[test]
    fn simplify_preserves_tapered_belly_and_collapses_uniform_line() {
        let make_pt = |x: f32, width: u16, pressure: u8| rmscene::Point {
            x,
            y: 100.0,
            speed: 40,
            width,
            direction: 0,
            pressure,
        };
        let mut tapered = BrushConfig::preset(BrushTool::Paintbrush)
            .synthesize_polyline(
                CanvasProfile::PaperPro,
                &[Vec2::new(0.0, 100.0), Vec2::new(40.0, 100.0)],
                1,
            )
            .unwrap();
        tapered.line.points = vec![
            make_pt(0.0, 4, 50),
            make_pt(10.0, 24, 180),
            make_pt(20.0, 40, 245),
            make_pt(30.0, 24, 180),
            make_pt(40.0, 4, 50),
        ];

        let simplified_tapered = simplify_synthesized_stroke(&tapered, 1.0, 0.5, 2).unwrap();
        assert!(
            simplified_tapered.line.points.len() >= 3,
            "straight tapered brushstroke must retain its wide belly point"
        );
        let peak_width = simplified_tapered
            .line
            .points
            .iter()
            .map(|p| p.width)
            .max()
            .unwrap();
        let peak_pressure = simplified_tapered
            .line
            .points
            .iter()
            .map(|p| p.pressure)
            .max()
            .unwrap();
        assert_eq!(peak_width, 40);
        assert_eq!(peak_pressure, 245);

        let mut uniform = tapered.clone();
        uniform.line.points = vec![
            make_pt(0.0, 16, 200),
            make_pt(10.0, 16, 200),
            make_pt(20.0, 16, 200),
            make_pt(30.0, 16, 200),
            make_pt(40.0, 16, 200),
        ];
        let simplified_uniform = simplify_synthesized_stroke(&uniform, 1.0, 0.5, 2).unwrap();
        assert_eq!(simplified_uniform.line.points.len(), 2);
    }
}
