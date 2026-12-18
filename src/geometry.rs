//! 2D geometry, Bezier curves, arc-length resampling, and deterministic PRNG.

use crate::{Error, Result};
use serde::{Deserialize, Serialize};

/// 2D point or vector in native `.rm` coordinates (center-origin X, top-origin Y).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    /// Creates a new 2D vector.
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    /// Returns true if both coordinates are finite.
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    /// Linear interpolation between `self` and `other` by `t`.
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self::new(
            self.x + (other.x - self.x) * t,
            self.y + (other.y - self.y) * t,
        )
    }

    /// Scalar multiplication.
    pub fn scale(self, factor: f32) -> Self {
        Self::new(self.x * factor, self.y * factor)
    }

    /// Squared Euclidean norm.
    pub fn length_sq(self) -> f32 {
        self.x * self.x + self.y * self.y
    }

    /// Euclidean norm.
    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }

    /// Euclidean distance between two points.
    pub fn distance(self, other: Self) -> f32 {
        (self - other).length()
    }

    /// Unit-length vector, or `(1, 0)` when the vector has negligible length.
    pub fn normalized_or_x(self) -> Self {
        let len = self.length();
        if len > 1e-6 {
            self.scale(1.0 / len)
        } else {
            Self::new(1.0, 0.0)
        }
    }

    /// Perpendicular unit normal (rotated 90 degrees counter-clockwise in screen space).
    pub fn perpendicular(self) -> Self {
        let u = self.normalized_or_x();
        Self::new(-u.y, u.x)
    }

    /// Direction angle in radians `[-PI, PI]` via `atan2(y, x)`.
    pub fn angle(self) -> f32 {
        self.y.atan2(self.x)
    }

    /// Dot product.
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y
    }
}

impl std::ops::Add for Vec2 {
    type Output = Self;

    fn add(self, other: Self) -> Self::Output {
        Self::new(self.x + other.x, self.y + other.y)
    }
}

impl std::ops::Sub for Vec2 {
    type Output = Self;

    fn sub(self, other: Self) -> Self::Output {
        Self::new(self.x - other.x, self.y - other.y)
    }
}

/// Quadratic Bezier curve defined by three control points.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuadraticBezier {
    pub p0: Vec2,
    pub p1: Vec2,
    pub p2: Vec2,
}

impl QuadraticBezier {
    /// Creates a new quadratic Bezier curve.
    pub const fn new(p0: Vec2, p1: Vec2, p2: Vec2) -> Self {
        Self { p0, p1, p2 }
    }

    /// Evaluates the position at parameter `t` in `[0, 1]`.
    pub fn eval(self, t: f32) -> Vec2 {
        let u = 1.0 - t;
        let a = u * u;
        let b = 2.0 * u * t;
        let c = t * t;
        Vec2::new(
            a * self.p0.x + b * self.p1.x + c * self.p2.x,
            a * self.p0.y + b * self.p1.y + c * self.p2.y,
        )
    }

    /// Elevates this quadratic Bezier into an exact equivalent cubic Bezier.
    pub fn to_cubic(self) -> CubicBezier {
        let c1 = self.p0.lerp(self.p1, 2.0 / 3.0);
        let c2 = self.p2.lerp(self.p1, 2.0 / 3.0);
        CubicBezier::new(self.p0, c1, c2, self.p2)
    }

    /// Validates that all control points are finite.
    fn validate(self) -> Result<()> {
        if self.p0.is_finite() && self.p1.is_finite() && self.p2.is_finite() {
            Ok(())
        } else {
            Err(Error::InvalidParameter(
                "quadratic bezier control points must be finite".into(),
            ))
        }
    }
}

/// Cubic Bezier curve defined by four control points.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CubicBezier {
    pub p0: Vec2,
    pub p1: Vec2,
    pub p2: Vec2,
    pub p3: Vec2,
}

impl CubicBezier {
    /// Creates a new cubic Bezier curve.
    pub const fn new(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2) -> Self {
        Self { p0, p1, p2, p3 }
    }

    /// Evaluates the position at parameter `t` in `[0, 1]`.
    pub fn eval(self, t: f32) -> Vec2 {
        let u = 1.0 - t;
        let u2 = u * u;
        let t2 = t * t;
        let a = u2 * u;
        let b = 3.0 * u2 * t;
        let c = 3.0 * u * t2;
        let d = t2 * t;
        Vec2::new(
            a * self.p0.x + b * self.p1.x + c * self.p2.x + d * self.p3.x,
            a * self.p0.y + b * self.p1.y + c * self.p2.y + d * self.p3.y,
        )
    }

    /// Evaluates the unnormalized first derivative vector at parameter `t`.
    pub fn derivative(self, t: f32) -> Vec2 {
        let u = 1.0 - t;
        let d0 = (self.p1 - self.p0).scale(3.0 * u * u);
        let d1 = (self.p2 - self.p1).scale(6.0 * u * t);
        let d2 = (self.p3 - self.p2).scale(3.0 * t * t);
        d0 + d1 + d2
    }

    /// Validates that all control points are finite.
    fn validate(self) -> Result<()> {
        if self.p0.is_finite() && self.p1.is_finite() && self.p2.is_finite() && self.p3.is_finite()
        {
            Ok(())
        } else {
            Err(Error::InvalidParameter(
                "cubic bezier control points must be finite".into(),
            ))
        }
    }
}

/// A point resampled along a path by uniform arc length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampledPoint {
    /// Point position in native `.rm` coordinates.
    pub position: Vec2,
    /// Cumulative arc length from the start of the stroke.
    pub arc_length: f32,
    /// Normalized arc-length progress in `[0.0, 1.0]`.
    pub t: f32,
    /// Unit tangent direction at this sample.
    pub tangent: Vec2,
    /// Local unsigned turning angle in radians `[0.0, PI]`.
    pub turn_angle: f32,
}

/// Computes the total Euclidean arc length of a polyline.
pub fn polyline_length(points: &[Vec2]) -> f32 {
    points.windows(2).map(|w| w[0].distance(w[1])).sum()
}

/// Validates resampling step size.
fn validate_step(step: f32) -> Result<()> {
    if !step.is_finite() || step <= 0.0 {
        return Err(Error::InvalidParameter(format!(
            "resampling step must be finite and positive, got {step}"
        )));
    }
    Ok(())
}

/// Resamples a polyline at approximately uniform arc-length spacing `step`.
///
/// Always preserves the exact start and end points. Single-point or zero-length
/// polylines produce a two-point micro-dot sample so reMarkable renders a visible mark.
pub fn resample_polyline(points: &[Vec2], step: f32) -> Result<Vec<SampledPoint>> {
    validate_step(step)?;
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

    // Remove consecutive duplicate points while preserving the first point.
    let mut cleaned = Vec::with_capacity(points.len());
    cleaned.push(points[0]);
    for &pt in &points[1..] {
        if let Some(&last) = cleaned.last()
            && last.distance(pt) > 1e-5
        {
            cleaned.push(pt);
        }
    }

    if cleaned.len() == 1 {
        let p = cleaned[0];
        return Ok(vec![
            SampledPoint {
                position: p,
                arc_length: 0.0,
                t: 0.0,
                tangent: Vec2::new(1.0, 0.0),
                turn_angle: 0.0,
            },
            SampledPoint {
                position: Vec2::new(p.x + 0.25, p.y),
                arc_length: 0.25,
                t: 1.0,
                tangent: Vec2::new(1.0, 0.0),
                turn_angle: 0.0,
            },
        ]);
    }

    let mut cumulative = Vec::with_capacity(cleaned.len());
    cumulative.push(0.0_f32);
    let mut total = 0.0_f32;
    for seg in cleaned.windows(2) {
        total += seg[0].distance(seg[1]);
        cumulative.push(total);
    }

    let segments = (total / step).ceil().max(1.0) as usize;
    let actual_step = total / segments as f32;

    let mut positions = Vec::with_capacity(segments + 1);
    let mut lengths = Vec::with_capacity(segments + 1);
    positions.push(cleaned[0]);
    lengths.push(0.0);

    let mut seg_idx = 0usize;
    for i in 1..segments {
        let target = i as f32 * actual_step;
        while seg_idx + 1 < cumulative.len() - 1 && cumulative[seg_idx + 1] < target {
            seg_idx += 1;
        }
        let seg_start = cumulative[seg_idx];
        let seg_end = cumulative[seg_idx + 1];
        let seg_len = (seg_end - seg_start).max(1e-6);
        let local_t = ((target - seg_start) / seg_len).clamp(0.0, 1.0);
        positions.push(cleaned[seg_idx].lerp(cleaned[seg_idx + 1], local_t));
        lengths.push(target);
    }

    positions.push(*cleaned.last().unwrap_or(&cleaned[0]));
    lengths.push(total);

    Ok(compute_sample_kinematics(&positions, &lengths, total))
}

/// Resamples a quadratic Bezier curve by uniform arc length.
pub fn resample_quadratic_bezier(curve: QuadraticBezier, step: f32) -> Result<Vec<SampledPoint>> {
    curve.validate()?;
    resample_cubic_bezier(curve.to_cubic(), step)
}

/// Resamples a cubic Bezier curve by uniform arc length.
pub fn resample_cubic_bezier(curve: CubicBezier, step: f32) -> Result<Vec<SampledPoint>> {
    validate_step(step)?;
    curve.validate()?;

    // Estimate upper-bound length from control polygon and oversample densely
    // before uniform arc-length resampling.
    let poly_len =
        curve.p0.distance(curve.p1) + curve.p1.distance(curve.p2) + curve.p2.distance(curve.p3);
    let dense_steps = ((poly_len / (step * 0.25)).ceil() as usize).clamp(16, 4096);

    let mut dense = Vec::with_capacity(dense_steps + 1);
    for i in 0..=dense_steps {
        let t = i as f32 / dense_steps as f32;
        dense.push(curve.eval(t));
    }

    resample_polyline(&dense, step)
}

fn compute_sample_kinematics(positions: &[Vec2], lengths: &[f32], total: f32) -> Vec<SampledPoint> {
    let n = positions.len();
    let mut out = Vec::with_capacity(n);
    let inv_total = if total > 1e-6 { 1.0 / total } else { 0.0 };

    for i in 0..n {
        let tangent = if n == 1 {
            Vec2::new(1.0, 0.0)
        } else if i == 0 {
            (positions[1] - positions[0]).normalized_or_x()
        } else if i + 1 == n {
            (positions[n - 1] - positions[n - 2]).normalized_or_x()
        } else {
            (positions[i + 1] - positions[i - 1]).normalized_or_x()
        };

        let turn_angle = if i == 0 || i + 1 == n {
            0.0
        } else {
            let prev = (positions[i] - positions[i - 1]).normalized_or_x();
            let next = (positions[i + 1] - positions[i]).normalized_or_x();
            prev.dot(next).clamp(-1.0, 1.0).acos()
        };

        let arc_length = lengths[i];
        let t = if i + 1 == n {
            1.0
        } else {
            (arc_length * inv_total).clamp(0.0, 1.0)
        };

        out.push(SampledPoint {
            position: positions[i],
            arc_length,
            t,
            tangent,
            turn_angle,
        });
    }
    out
}

/// Deterministic SplitMix64 PRNG for reproducible organic stroke dynamics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeededRng {
    state: u64,
}

impl SeededRng {
    /// Creates a new generator from a 64-bit seed.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Derives an independent deterministic substream for a stroke or channel salt.
    pub fn fork(&self, salt: u64) -> Self {
        let mut mixed = Self::new(
            self.state ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9,
        );
        let next = mixed.next_u64();
        Self::new(next)
    }

    /// Generates the next pseudo-random `u64` using SplitMix64.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generates a uniform `f32` in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        // Use top 24 bits for exact IEEE 754 f32 mantissa precision.
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Generates a uniform `f32` in `[-1.0, 1.0)`.
    pub fn next_signed_f32(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }

    /// Generates a bell-shaped pseudo-normal sample in `[-1.0, 1.0]` (Irwin-Hall order 3).
    pub fn next_organic(&mut self) -> f32 {
        (self.next_signed_f32() + self.next_signed_f32() + self.next_signed_f32()) / 3.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec2_operations_and_resampling_invariants() {
        let a = Vec2::new(0.0, 0.0);
        let b = Vec2::new(100.0, 0.0);
        assert_eq!(a.distance(b), 100.0);
        assert_eq!((b - a).perpendicular(), Vec2::new(0.0, 1.0));
        assert_eq!(Vec2::default().normalized_or_x(), Vec2::new(1.0, 0.0));
        assert!((Vec2::new(0.0, 1.0).angle() - std::f32::consts::FRAC_PI_2).abs() < 1e-6);

        let samples = resample_polyline(&[a, b], 10.0).unwrap();
        assert_eq!(samples.len(), 11);
        assert_eq!(samples[0].position, a);
        assert_eq!(samples[10].position, b);
        assert_eq!(samples[0].t, 0.0);
        assert_eq!(samples[10].t, 1.0);
        for pair in samples.windows(2) {
            let spacing = pair[0].position.distance(pair[1].position);
            assert!((spacing - 10.0).abs() < 1e-3);
        }
    }

    #[test]
    fn bezier_resampling_preserves_endpoints_and_uniform_spacing() {
        let quad = QuadraticBezier::new(
            Vec2::new(-100.0, 50.0),
            Vec2::new(0.0, -80.0),
            Vec2::new(100.0, 50.0),
        );
        let mid = quad.eval(0.5);
        assert!(mid.y < 50.0);
        let q_samples = resample_quadratic_bezier(quad, 8.0).unwrap();
        assert!(q_samples.len() > 10);
        assert!(q_samples[0].position.distance(quad.p0) < 1e-4);
        assert!(q_samples.last().unwrap().position.distance(quad.p2) < 1e-4);

        let cubic = CubicBezier::new(
            Vec2::new(0.0, 0.0),
            Vec2::new(40.0, 120.0),
            Vec2::new(120.0, -40.0),
            Vec2::new(180.0, 80.0),
        );
        assert!(cubic.derivative(0.5).length() > 0.0);
        let c_samples = resample_cubic_bezier(cubic, 6.0).unwrap();
        let total = polyline_length(&c_samples.iter().map(|s| s.position).collect::<Vec<_>>());
        assert!(total > 180.0);
        let spacings: Vec<f32> = c_samples
            .windows(2)
            .map(|w| w[0].position.distance(w[1].position))
            .collect();
        let min_s = spacings.iter().copied().fold(f32::INFINITY, f32::min);
        let max_s = spacings.iter().copied().fold(0.0_f32, f32::max);
        assert!(
            max_s - min_s < 0.75,
            "non-uniform spacing: {min_s}..{max_s}"
        );
    }

    #[test]
    fn degenerate_and_invalid_inputs_are_handled_safely() {
        assert!(resample_polyline(&[], 5.0).is_err());
        assert!(resample_polyline(&[Vec2::new(0.0, 0.0)], 0.0).is_err());
        assert!(resample_polyline(&[Vec2::new(0.0, 0.0)], f32::NAN).is_err());
        assert!(resample_polyline(&[Vec2::new(f32::INFINITY, 0.0)], 5.0).is_err());
        assert!(
            resample_quadratic_bezier(
                QuadraticBezier::new(
                    Vec2::new(f32::NAN, 0.0),
                    Vec2::new(1.0, 1.0),
                    Vec2::new(2.0, 0.0),
                ),
                5.0,
            )
            .is_err()
        );
        assert!(
            resample_cubic_bezier(
                CubicBezier::new(
                    Vec2::new(0.0, 0.0),
                    Vec2::new(1.0, f32::INFINITY),
                    Vec2::new(2.0, 0.0),
                    Vec2::new(3.0, 0.0),
                ),
                5.0,
            )
            .is_err()
        );

        let single = resample_polyline(&[Vec2::new(12.0, 34.0)], 5.0).unwrap();
        assert_eq!(single.len(), 2);
        assert_eq!(single[0].position, Vec2::new(12.0, 34.0));
    }

    #[test]
    fn seeded_rng_is_deterministic_and_bounded() {
        let mut a = SeededRng::new(42);
        let mut b = SeededRng::new(42);
        for _ in 0..32 {
            assert_eq!(a.next_u64(), b.next_u64());
            let v = a.next_organic();
            let v2 = b.next_organic();
            assert_eq!(v, v2);
            assert!((-1.0..=1.0).contains(&v));
        }
        assert_ne!(a.fork(1), a.fork(2));
        assert_eq!(a.fork(7), a.fork(7));
    }
}
