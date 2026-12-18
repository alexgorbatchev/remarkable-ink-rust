//! Procedural fill and shading generators for closed polygons and shapes.

use crate::geometry::{
    SeededRng, Vec2, point_in_polygon, polygon_bounds, polygon_signed_area, validate_polygon,
};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f32::consts::TAU;

const MAX_HATCH_LINES: usize = 4096;
const MAX_STIPPLE_DOTS: usize = 20_000;
const MAX_CONTOUR_RINGS: usize = 256;

fn default_one() -> f32 {
    1.0
}

fn default_stipple_jitter() -> f32 {
    0.85
}

fn default_dot_length() -> f32 {
    1.5
}

fn default_wash_passes() -> usize {
    2
}

fn default_pass_angle_step() -> f32 {
    15.0
}

/// Directional density ramp applied across a filled polygon.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GradientRamp {
    /// Gradient direction in degrees (`0` = left-to-right, `90` = top-to-bottom).
    #[serde(default)]
    pub angle_deg: f32,
    /// Relative density at the start edge along `angle_deg` (`>= 0.0`).
    pub start_density: f32,
    /// Relative density at the end edge along `angle_deg` (`>= 0.0`).
    pub end_density: f32,
    /// Nonlinear shaping exponent (`> 0.0`, default `1.0` linear).
    #[serde(default = "default_one")]
    pub power: f32,
}

impl GradientRamp {
    /// Creates a linear gradient ramp along `angle_deg`.
    pub const fn linear(angle_deg: f32, start_density: f32, end_density: f32) -> Self {
        Self {
            angle_deg,
            start_density,
            end_density,
            power: 1.0,
        }
    }

    /// Validates all gradient parameters.
    pub fn validate(self) -> Result<()> {
        if !self.angle_deg.is_finite() {
            return Err(Error::InvalidParameter(
                "gradient angle_deg must be finite".into(),
            ));
        }
        if !self.start_density.is_finite()
            || !self.end_density.is_finite()
            || self.start_density < 0.0
            || self.end_density < 0.0
        {
            return Err(Error::InvalidParameter(
                "gradient start_density and end_density must be finite and non-negative".into(),
            ));
        }
        if !self.power.is_finite() || self.power <= 0.0 {
            return Err(Error::InvalidParameter(
                "gradient power must be finite and positive".into(),
            ));
        }
        Ok(())
    }

    /// Evaluates density at normalized ramp progress `t` in `[0.0, 1.0]`.
    pub fn eval(self, t: f32) -> f32 {
        let shaped = t.clamp(0.0, 1.0).powf(self.power);
        self.start_density + (self.end_density - self.start_density) * shaped
    }
}

/// Procedural fill and shading algorithm specification for closed shapes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", tag = "kind")]
pub enum FillPattern {
    /// Parallel scanline hatching clipped to the polygon boundary.
    ParallelHatch {
        #[serde(default)]
        angle_deg: f32,
        spacing: f32,
        #[serde(default)]
        jitter: f32,
        #[serde(default)]
        seed: u64,
        #[serde(default)]
        gradient: Option<GradientRamp>,
    },
    /// Dual-angle cross-hatching clipped to the polygon boundary.
    CrossHatch {
        primary_angle_deg: f32,
        secondary_angle_deg: f32,
        spacing: f32,
        #[serde(default)]
        secondary_spacing: Option<f32>,
        #[serde(default = "default_one")]
        density: f32,
        #[serde(default)]
        jitter: f32,
        #[serde(default)]
        seed: u64,
        #[serde(default)]
        gradient: Option<GradientRamp>,
    },
    /// Concentric inward offset rings following the polygon contour.
    ContourHatch {
        spacing: f32,
        #[serde(default)]
        inset_start: f32,
        #[serde(default)]
        max_rings: Option<usize>,
    },
    /// Deterministic seeded jittered/Poisson-like dots distributed inside the polygon.
    Stipple {
        spacing: f32,
        #[serde(default)]
        min_distance: Option<f32>,
        #[serde(default = "default_stipple_jitter")]
        jitter: f32,
        #[serde(default = "default_dot_length")]
        dot_length: f32,
        #[serde(default)]
        seed: u64,
        #[serde(default)]
        gradient: Option<GradientRamp>,
    },
    /// Multi-pass translucent shader/highlighter scanline wash.
    ShaderWash {
        #[serde(default)]
        angle_deg: f32,
        spacing: f32,
        #[serde(default = "default_wash_passes")]
        passes: usize,
        #[serde(default = "default_pass_angle_step")]
        pass_angle_step_deg: f32,
        #[serde(default)]
        jitter: f32,
        #[serde(default)]
        seed: u64,
        #[serde(default)]
        gradient: Option<GradientRamp>,
    },
}

/// Dispatches a [`FillPattern`] to generate clipped fill polylines for a closed `polygon`.
pub fn generate_fill_paths(polygon: &[Vec2], pattern: &FillPattern) -> Result<Vec<Vec<Vec2>>> {
    match pattern {
        FillPattern::ParallelHatch {
            angle_deg,
            spacing,
            jitter,
            seed,
            gradient,
        } => generate_parallel_hatch(polygon, *angle_deg, *spacing, *jitter, *seed, *gradient),
        FillPattern::CrossHatch {
            primary_angle_deg,
            secondary_angle_deg,
            spacing,
            secondary_spacing,
            density,
            jitter,
            seed,
            gradient,
        } => generate_cross_hatch(
            polygon,
            *primary_angle_deg,
            *secondary_angle_deg,
            *spacing,
            *secondary_spacing,
            *density,
            *jitter,
            *seed,
            *gradient,
        ),
        FillPattern::ContourHatch {
            spacing,
            inset_start,
            max_rings,
        } => generate_contour_hatch(polygon, *spacing, *inset_start, *max_rings),
        FillPattern::Stipple {
            spacing,
            min_distance,
            jitter,
            dot_length,
            seed,
            gradient,
        } => generate_stipple(
            polygon,
            *spacing,
            *min_distance,
            *jitter,
            *dot_length,
            *seed,
            *gradient,
        ),
        FillPattern::ShaderWash {
            angle_deg,
            spacing,
            passes,
            pass_angle_step_deg,
            jitter,
            seed,
            gradient,
        } => generate_shader_wash(
            polygon,
            *angle_deg,
            *spacing,
            *passes,
            *pass_angle_step_deg,
            *jitter,
            *seed,
            *gradient,
        ),
    }
}

struct GradientProjector {
    ramp: GradientRamp,
    dir: Vec2,
    min_proj: f32,
    inv_span: f32,
}

impl GradientProjector {
    fn new(polygon: &[Vec2], ramp: GradientRamp) -> Result<Self> {
        ramp.validate()?;
        let (s, c) = ramp.angle_deg.to_radians().sin_cos();
        let dir = Vec2::new(c, s);
        let mut min_proj = f32::INFINITY;
        let mut max_proj = f32::NEG_INFINITY;
        for &p in polygon {
            let proj = p.dot(dir);
            min_proj = min_proj.min(proj);
            max_proj = max_proj.max(proj);
        }
        let span = (max_proj - min_proj).max(1e-5);
        Ok(Self {
            ramp,
            dir,
            min_proj,
            inv_span: 1.0 / span,
        })
    }

    fn density_at(&self, point: Vec2) -> f32 {
        let t = ((point.dot(self.dir) - self.min_proj) * self.inv_span).clamp(0.0, 1.0);
        self.ramp.eval(t)
    }
}

fn rotate_point(p: Vec2, cos_a: f32, sin_a: f32) -> Vec2 {
    Vec2::new(p.x * cos_a - p.y * sin_a, p.x * sin_a + p.y * cos_a)
}

fn scanline_intersections(rotated: &[Vec2], y: f32) -> Vec<f32> {
    let n = rotated.len();
    let mut xs = Vec::new();
    for i in 0..n {
        let a = rotated[i];
        let b = rotated[(i + 1) % n];
        if (a.y <= y && b.y > y) || (b.y <= y && a.y > y) {
            let t = (y - a.y) / (b.y - a.y);
            xs.push(a.x + t * (b.x - a.x));
        }
    }
    xs.sort_by(f32::total_cmp);
    xs
}

fn validate_spacing_and_jitter(spacing: f32, jitter: f32) -> Result<()> {
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err(Error::InvalidParameter(format!(
            "fill spacing must be finite and positive, got {spacing}"
        )));
    }
    if !jitter.is_finite() || jitter < 0.0 {
        return Err(Error::InvalidParameter(format!(
            "fill jitter must be finite and non-negative, got {jitter}"
        )));
    }
    Ok(())
}

/// Generates parallel hatch lines clipped to `polygon`.
pub fn generate_parallel_hatch(
    polygon: &[Vec2],
    angle_deg: f32,
    spacing: f32,
    jitter: f32,
    seed: u64,
    gradient: Option<GradientRamp>,
) -> Result<Vec<Vec<Vec2>>> {
    generate_parallel_hatch_with_phase(
        polygon, angle_deg, spacing, jitter, seed, gradient, 0.0, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn generate_parallel_hatch_with_phase(
    polygon: &[Vec2],
    angle_deg: f32,
    spacing: f32,
    jitter: f32,
    seed: u64,
    gradient: Option<GradientRamp>,
    phase_offset: f32,
    density_threshold: Option<f32>,
) -> Result<Vec<Vec<Vec2>>> {
    let ring = validate_polygon(polygon)?;
    if !angle_deg.is_finite() {
        return Err(Error::InvalidParameter(
            "hatch angle_deg must be finite".into(),
        ));
    }
    validate_spacing_and_jitter(spacing, jitter)?;

    let grad = gradient
        .map(|g| GradientProjector::new(&ring, g))
        .transpose()?;

    let rad = angle_deg.to_radians();
    let (sin_pos, cos_pos) = rad.sin_cos();
    let sin_neg = -sin_pos;
    let cos_neg = cos_pos;

    let rotated: Vec<Vec2> = ring
        .iter()
        .map(|&p| rotate_point(p, cos_neg, sin_neg))
        .collect();

    let Some((min_b, max_b)) = polygon_bounds(&rotated) else {
        return Ok(Vec::new());
    };
    let mid_x = (min_b.x + max_b.x) * 0.5;

    let mut rng = SeededRng::new(seed);
    let mut out = Vec::new();
    let mut y = min_b.y + spacing * 0.5 + phase_offset;
    let mut line_idx = 0usize;

    while y < max_b.y && line_idx < MAX_HATCH_LINES {
        let jitter_y = if jitter > 0.0 {
            rng.next_signed_f32() * jitter.min(spacing * 0.45)
        } else {
            0.0
        };
        let sample_y = y + jitter_y;
        let xs = scanline_intersections(&rotated, sample_y);

        let local_density = if let Some(ref g) = grad {
            let world_mid = rotate_point(Vec2::new(mid_x, sample_y), cos_pos, sin_pos);
            g.density_at(world_mid)
        } else {
            1.0
        };

        for pair in xs.as_chunks::<2>().0 {
            let x0 = pair[0];
            let x1 = pair[1];
            if x1 - x0 < 0.5 {
                continue;
            }
            let p0 = rotate_point(Vec2::new(x0, sample_y), cos_pos, sin_pos);
            let p1 = rotate_point(Vec2::new(x1, sample_y), cos_pos, sin_pos);

            if let Some(ref g) = grad {
                let seg_mid = p0.lerp(p1, 0.5);
                let seg_density = g.density_at(seg_mid);
                if let Some(thresh) = density_threshold {
                    if seg_density <= thresh {
                        continue;
                    }
                } else if seg_density <= 0.02 {
                    continue;
                }
            }

            if line_idx % 2 == 1 {
                out.push(vec![p1, p0]);
            } else {
                out.push(vec![p0, p1]);
            }
        }

        let step = if density_threshold.is_some() {
            spacing
        } else {
            spacing / local_density.clamp(0.15, 8.0)
        };
        y += step.max(0.5);
        line_idx += 1;
    }

    Ok(out)
}

/// Generates dual-angle cross-hatch lines clipped to `polygon`.
#[allow(clippy::too_many_arguments)]
pub fn generate_cross_hatch(
    polygon: &[Vec2],
    primary_angle_deg: f32,
    secondary_angle_deg: f32,
    spacing: f32,
    secondary_spacing: Option<f32>,
    density: f32,
    jitter: f32,
    seed: u64,
    gradient: Option<GradientRamp>,
) -> Result<Vec<Vec<Vec2>>> {
    if !density.is_finite() || density <= 0.0 {
        return Err(Error::InvalidParameter(format!(
            "cross-hatch density must be finite and positive, got {density}"
        )));
    }
    validate_spacing_and_jitter(spacing, jitter)?;
    let primary_step = spacing / density;
    let secondary_step = match secondary_spacing {
        Some(s) => {
            if !s.is_finite() || s <= 0.0 {
                return Err(Error::InvalidParameter(format!(
                    "cross-hatch secondary_spacing must be finite and positive, got {s}"
                )));
            }
            s / density
        }
        None => primary_step,
    };

    let mut out = generate_parallel_hatch(
        polygon,
        primary_angle_deg,
        primary_step,
        jitter,
        seed,
        gradient,
    )?;
    let secondary_seed = SeededRng::new(seed).fork(1).next_u64();
    let second = generate_parallel_hatch(
        polygon,
        secondary_angle_deg,
        secondary_step,
        jitter,
        secondary_seed,
        gradient,
    )?;
    out.extend(second);
    Ok(out)
}

/// Generates concentric inward offset rings following the polygon contour.
pub fn generate_contour_hatch(
    polygon: &[Vec2],
    spacing: f32,
    inset_start: f32,
    max_rings: Option<usize>,
) -> Result<Vec<Vec<Vec2>>> {
    let ring = validate_polygon(polygon)?;
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err(Error::InvalidParameter(format!(
            "contour hatch spacing must be finite and positive, got {spacing}"
        )));
    }
    if !inset_start.is_finite() || inset_start < 0.0 {
        return Err(Error::InvalidParameter(format!(
            "contour hatch inset_start must be finite and non-negative, got {inset_start}"
        )));
    }

    let base_area = polygon_signed_area(&ring);
    if base_area.abs() < 1.0 {
        return Ok(Vec::new());
    }
    let sign = if base_area > 0.0 { 1.0_f32 } else { -1.0_f32 };
    let start_offset = if inset_start > 0.0 {
        inset_start
    } else {
        spacing
    };
    let limit = max_rings
        .unwrap_or(MAX_CONTOUR_RINGS)
        .min(MAX_CONTOUR_RINGS);

    let mut out = Vec::new();
    let mut prev_abs_area = base_area.abs();

    for k in 0..limit {
        let offset = start_offset + k as f32 * spacing;
        let Some(candidate) = inset_ring(&ring, offset, sign) else {
            break;
        };
        let area = polygon_signed_area(&candidate);
        if area * base_area <= 0.0 || area.abs() >= prev_abs_area || area.abs() < 2.0 {
            break;
        }

        // Verify vertices and edge midpoints remain strictly inside the original polygon.
        let mut all_inside = true;
        for i in 0..candidate.len() {
            let a = candidate[i];
            let b = candidate[(i + 1) % candidate.len()];
            if !point_in_polygon(a, &ring) || !point_in_polygon(a.lerp(b, 0.5), &ring) {
                all_inside = false;
                break;
            }
        }
        if !all_inside || ring_self_intersects(&candidate) {
            // Clip interior segments cleanly for concave polygons, then stop further offsetting.
            let clipped = clip_ring_segments_to_polygon(&candidate, &ring);
            out.extend(clipped);
            break;
        }

        let mut closed = candidate.clone();
        closed.push(candidate[0]);
        out.push(closed);
        prev_abs_area = area.abs();
    }

    Ok(out)
}

fn inset_ring(ring: &[Vec2], offset: f32, sign: f32) -> Option<Vec<Vec2>> {
    let n = ring.len();
    if n < 3 {
        return None;
    }

    let mut normals = Vec::with_capacity(n);
    let mut offsets = Vec::with_capacity(n);
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let u = (b - a).normalized_or_x();
        // When signed_area > 0, (-u.y, u.x) points inward; when < 0, (u.y, -u.x) points inward.
        let normal = Vec2::new(-u.y * sign, u.x * sign);
        normals.push(normal);
        offsets.push(a.dot(normal) + offset);
    }

    let miter_limit = offset * 3.0;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = (i + n - 1) % n;
        let n1 = normals[prev];
        let d1 = offsets[prev];
        let n2 = normals[i];
        let d2 = offsets[i];
        let det = n1.x * n2.y - n1.y * n2.x;
        let pt = if det.abs() > 1e-4 {
            let candidate = Vec2::new((d1 * n2.y - n1.y * d2) / det, (n1.x * d2 - d1 * n2.x) / det);
            if candidate.is_finite() && candidate.distance(ring[i]) <= miter_limit {
                candidate
            } else {
                let bisector = (n1 + n2).normalized_or_x();
                ring[i] + bisector.scale(miter_limit)
            }
        } else {
            ring[i] + n2.scale(offset)
        };
        if !pt.is_finite() {
            return None;
        }
        out.push(pt);
    }

    // Reject if any edge flipped direction completely relative to the original edge.
    let mut flipped_edges = 0usize;
    for i in 0..n {
        let orig = ring[(i + 1) % n] - ring[i];
        let next = out[(i + 1) % n] - out[i];
        if orig.dot(next) <= 0.0 {
            flipped_edges += 1;
        }
    }
    if flipped_edges == n {
        return None;
    }

    Some(out)
}

fn segments_intersect_strict(a1: Vec2, a2: Vec2, b1: Vec2, b2: Vec2) -> bool {
    let cross = |o: Vec2, p: Vec2, q: Vec2| (p.x - o.x) * (q.y - o.y) - (p.y - o.y) * (q.x - o.x);
    let d1 = cross(a1, a2, b1);
    let d2 = cross(a1, a2, b2);
    let d3 = cross(b1, b2, a1);
    let d4 = cross(b1, b2, a2);
    ((d1 > 1e-5 && d2 < -1e-5) || (d1 < -1e-5 && d2 > 1e-5))
        && ((d3 > 1e-5 && d4 < -1e-5) || (d3 < -1e-5 && d4 > 1e-5))
}

fn ring_self_intersects(ring: &[Vec2]) -> bool {
    let n = ring.len();
    if !(4..=256).contains(&n) {
        return false;
    }
    for i in 0..n {
        let a1 = ring[i];
        let a2 = ring[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let b1 = ring[j];
            let b2 = ring[(j + 1) % n];
            if segments_intersect_strict(a1, a2, b1, b2) {
                return true;
            }
        }
    }
    false
}

fn clip_ring_segments_to_polygon(candidate: &[Vec2], polygon: &[Vec2]) -> Vec<Vec<Vec2>> {
    let n = candidate.len();
    let mut out = Vec::new();
    for i in 0..n {
        let a = candidate[i];
        let b = candidate[(i + 1) % n];
        if point_in_polygon(a, polygon)
            && point_in_polygon(b, polygon)
            && point_in_polygon(a.lerp(b, 0.5), polygon)
            && a.distance(b) > 1.0
        {
            out.push(vec![a, b]);
        }
    }
    out
}

/// Generates deterministic seeded jittered/Poisson-like stipple micro-strokes inside `polygon`.
pub fn generate_stipple(
    polygon: &[Vec2],
    spacing: f32,
    min_distance: Option<f32>,
    jitter: f32,
    dot_length: f32,
    seed: u64,
    gradient: Option<GradientRamp>,
) -> Result<Vec<Vec<Vec2>>> {
    let ring = validate_polygon(polygon)?;
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err(Error::InvalidParameter(format!(
            "stipple spacing must be finite and positive, got {spacing}"
        )));
    }
    if !jitter.is_finite() || !(0.0..=1.0).contains(&jitter) {
        return Err(Error::InvalidParameter(format!(
            "stipple jitter must be within 0.0..=1.0, got {jitter}"
        )));
    }
    if !dot_length.is_finite() || dot_length <= 0.0 {
        return Err(Error::InvalidParameter(format!(
            "stipple dot_length must be finite and positive, got {dot_length}"
        )));
    }
    let min_dist = match min_distance {
        Some(d) => {
            if !d.is_finite() || d < 0.0 {
                return Err(Error::InvalidParameter(format!(
                    "stipple min_distance must be finite and non-negative, got {d}"
                )));
            }
            d
        }
        None => spacing * 0.55,
    };

    let grad = gradient
        .map(|g| GradientProjector::new(&ring, g))
        .transpose()?;

    let Some((min_b, max_b)) = polygon_bounds(&ring) else {
        return Ok(Vec::new());
    };
    let cols = (((max_b.x - min_b.x) / spacing).ceil() as usize).clamp(1, 2048);
    let rows = (((max_b.y - min_b.y) / spacing).ceil() as usize).clamp(1, 2048);

    let hash_cell = min_dist.max(spacing * 0.25);
    let mut grid: HashMap<(i32, i32), Vec<Vec2>> = HashMap::new();
    let mut rng = SeededRng::new(seed);
    let mut out = Vec::new();

    for row in 0..rows {
        for col in 0..cols {
            if out.len() >= MAX_STIPPLE_DOTS {
                return Ok(out);
            }
            let base_x = min_b.x + (col as f32 + 0.5) * spacing;
            let base_y = min_b.y + (row as f32 + 0.5) * spacing;

            let cell_density = grad
                .as_ref()
                .map_or(1.0, |g| g.density_at(Vec2::new(base_x, base_y)));
            if cell_density <= 0.0 {
                continue;
            }
            let attempts = if cell_density > 1.0 {
                (cell_density.ceil() as usize).min(6)
            } else {
                1
            };
            let local_min_dist = if cell_density > 1.0 {
                min_dist / cell_density.sqrt()
            } else {
                min_dist
            };
            let local_min_dist_sq = local_min_dist * local_min_dist;

            for _ in 0..attempts {
                if out.len() >= MAX_STIPPLE_DOTS {
                    break;
                }
                let jx = (rng.next_f32() - 0.5) * spacing * jitter;
                let jy = (rng.next_f32() - 0.5) * spacing * jitter;
                let pt = Vec2::new(base_x + jx, base_y + jy);
                if !point_in_polygon(pt, &ring) {
                    continue;
                }
                if let Some(ref g) = grad {
                    let d = g.density_at(pt);
                    if d <= 0.0 || (d < 1.0 && rng.next_f32() > d) {
                        continue;
                    }
                }

                let gx = (pt.x / hash_cell).floor() as i32;
                let gy = (pt.y / hash_cell).floor() as i32;
                let mut too_close = false;
                if local_min_dist > 0.0 {
                    'neighbor: for ny in (gy - 1)..=(gy + 1) {
                        for nx in (gx - 1)..=(gx + 1) {
                            if let Some(bucket) = grid.get(&(nx, ny)) {
                                for &existing in bucket {
                                    if (existing - pt).length_sq() < local_min_dist_sq {
                                        too_close = true;
                                        break 'neighbor;
                                    }
                                }
                            }
                        }
                    }
                }
                if too_close {
                    continue;
                }

                grid.entry((gx, gy)).or_default().push(pt);
                let angle = rng.next_f32() * TAU;
                let (s, c) = angle.sin_cos();
                let half = dot_length * 0.5;
                let p0 = Vec2::new(pt.x - c * half, pt.y - s * half);
                let p1 = Vec2::new(pt.x + c * half, pt.y + s * half);
                out.push(vec![p0, p1]);
            }
        }
    }

    Ok(out)
}

/// Generates multi-pass translucent shader/highlighter scanline washes clipped to `polygon`.
#[allow(clippy::too_many_arguments)]
pub fn generate_shader_wash(
    polygon: &[Vec2],
    angle_deg: f32,
    spacing: f32,
    passes: usize,
    pass_angle_step_deg: f32,
    jitter: f32,
    seed: u64,
    gradient: Option<GradientRamp>,
) -> Result<Vec<Vec<Vec2>>> {
    if passes == 0 || passes > 16 {
        return Err(Error::InvalidParameter(format!(
            "shader wash passes must be within 1..=16, got {passes}"
        )));
    }
    if !angle_deg.is_finite() || !pass_angle_step_deg.is_finite() {
        return Err(Error::InvalidParameter(
            "shader wash angles must be finite".into(),
        ));
    }
    validate_spacing_and_jitter(spacing, jitter)?;

    let mut out = Vec::new();
    let base_rng = SeededRng::new(seed);
    for pass in 0..passes {
        let pass_angle = angle_deg + pass as f32 * pass_angle_step_deg;
        let phase = (pass as f32 / passes as f32) * spacing * 0.5;
        let pass_seed = base_rng.fork(pass as u64).next_u64();
        let threshold = gradient.map(|_| pass as f32 / passes as f32);
        let lines = generate_parallel_hatch_with_phase(
            polygon, pass_angle, spacing, jitter, pass_seed, gradient, phase, threshold,
        )?;
        out.extend(lines);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(size: f32) -> Vec<Vec2> {
        vec![
            Vec2::new(-size, 100.0),
            Vec2::new(size, 100.0),
            Vec2::new(size, 100.0 + size * 2.0),
            Vec2::new(-size, 100.0 + size * 2.0),
        ]
    }

    #[test]
    fn parallel_and_cross_hatch_clip_inside_polygon_and_honor_gradient() {
        let poly = square(100.0);
        let hatch = generate_parallel_hatch(&poly, 45.0, 20.0, 1.5, 42, None).unwrap();
        assert!(hatch.len() >= 8);
        for seg in &hatch {
            assert_eq!(seg.len(), 2);
            let mid = seg[0].lerp(seg[1], 0.5);
            assert!(point_in_polygon(mid, &poly));
        }

        let ramp = GradientRamp::linear(90.0, 0.25, 2.0);
        let grad_hatch = generate_parallel_hatch(&poly, 0.0, 25.0, 0.0, 7, Some(ramp)).unwrap();
        // Lower half (higher y, higher density) should have more scanlines than upper half.
        let top_count = grad_hatch.iter().filter(|s| s[0].y < 200.0).count();
        let bot_count = grad_hatch.iter().filter(|s| s[0].y > 200.0).count();
        assert!(bot_count > top_count, "top={top_count}, bot={bot_count}");

        let cross =
            generate_cross_hatch(&poly, 30.0, -60.0, 25.0, None, 1.0, 0.0, 11, None).unwrap();
        assert!(cross.len() > hatch.len());
    }

    #[test]
    fn contour_hatch_generates_concentric_rings_for_convex_and_concave() {
        let poly = square(100.0);
        let rings = generate_contour_hatch(&poly, 20.0, 0.0, None).unwrap();
        assert_eq!(rings.len(), 4);
        for ring in &rings {
            assert_eq!(ring.first(), ring.last());
            for &pt in ring {
                assert!(point_in_polygon(pt, &poly));
            }
        }

        // Concave L-shape should not escape original polygon.
        let l_shape = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(120.0, 0.0),
            Vec2::new(120.0, 40.0),
            Vec2::new(40.0, 40.0),
            Vec2::new(40.0, 120.0),
            Vec2::new(0.0, 120.0),
        ];
        let l_rings = generate_contour_hatch(&l_shape, 10.0, 8.0, Some(6)).unwrap();
        assert!(!l_rings.is_empty());
        for stroke in &l_rings {
            for &pt in stroke {
                assert!(point_in_polygon(pt, &l_shape));
            }
        }
    }

    #[test]
    fn stipple_is_deterministic_respects_min_distance_and_gradient() {
        let poly = square(80.0);
        let a = generate_stipple(&poly, 16.0, Some(10.0), 0.85, 1.5, 99, None).unwrap();
        let b = generate_stipple(&poly, 16.0, Some(10.0), 0.85, 1.5, 99, None).unwrap();
        assert_eq!(a, b);
        assert!(a.len() > 20);

        let centers: Vec<Vec2> = a.iter().map(|s| s[0].lerp(s[1], 0.5)).collect();
        for &c in &centers {
            assert!(point_in_polygon(c, &poly));
        }
        for i in 0..centers.len() {
            for j in (i + 1)..centers.len() {
                assert!(centers[i].distance(centers[j]) >= 9.99);
            }
        }

        let ramp = GradientRamp::linear(0.0, 0.0, 1.6);
        let grad = generate_stipple(&poly, 14.0, None, 0.8, 1.5, 123, Some(ramp)).unwrap();
        let left = grad.iter().filter(|s| s[0].x < 0.0).count();
        let right = grad.iter().filter(|s| s[0].x > 0.0).count();
        assert!(right > left, "left={left}, right={right}");
    }

    #[test]
    fn shader_wash_layers_multiple_passes_and_validates_inputs() {
        let poly = square(90.0);
        let one_pass = generate_shader_wash(&poly, 0.0, 20.0, 1, 15.0, 0.0, 5, None).unwrap();
        let three_passes = generate_shader_wash(&poly, 0.0, 20.0, 3, 15.0, 0.0, 5, None).unwrap();
        assert!(three_passes.len() >= one_pass.len() * 2);

        let ramp = GradientRamp::linear(90.0, 0.1, 1.0);
        let grad_wash =
            generate_shader_wash(&poly, 0.0, 20.0, 3, 10.0, 0.0, 5, Some(ramp)).unwrap();
        let top = grad_wash.iter().filter(|s| s[0].y < 160.0).count();
        let bottom = grad_wash.iter().filter(|s| s[0].y > 220.0).count();
        assert!(bottom > top, "top={top}, bottom={bottom}");

        assert!(generate_shader_wash(&poly, 0.0, 20.0, 0, 15.0, 0.0, 5, None).is_err());
        assert!(generate_parallel_hatch(&poly, 0.0, 0.0, 0.0, 0, None).is_err());
        assert!(generate_cross_hatch(&poly, 0.0, 90.0, 10.0, None, 0.0, 0.0, 0, None).is_err());
        assert!(generate_stipple(&poly, 10.0, None, 1.5, 1.0, 0, None).is_err());
        assert!(generate_contour_hatch(&poly, -5.0, 0.0, None).is_err());
    }
}
