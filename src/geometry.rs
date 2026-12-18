//! 2D geometry, affine transforms, curves, polygons, arc-length resampling, simplification, and deterministic PRNG.

use crate::{Error, Result};
use serde::{Deserialize, Deserializer, Serialize, de};
use std::f32::consts::FRAC_PI_2;

/// 2D point or vector in native `.rm` coordinates (center-origin X, top-origin Y).
///
/// Deserializes from either `{"x": 10, "y": 20}` or a compact two-element array `[10, 20]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl<'de> Deserialize<'de> for Vec2 {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct Vec2Visitor;

        impl<'de> de::Visitor<'de> for Vec2Visitor {
            type Value = Vec2;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a 2D point object {\"x\", \"y\"} or pair [x, y]")
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: de::SeqAccess<'de>,
            {
                let x: f32 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let y: f32 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                Ok(Vec2 { x, y })
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: de::MapAccess<'de>,
            {
                let mut x = None;
                let mut y = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "x" => x = Some(map.next_value()?),
                        "y" => y = Some(map.next_value()?),
                        _ => {
                            let _ = map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }
                let x = x.ok_or_else(|| de::Error::missing_field("x"))?;
                let y = y.ok_or_else(|| de::Error::missing_field("y"))?;
                Ok(Vec2 { x, y })
            }
        }

        deserializer.deserialize_any(Vec2Visitor)
    }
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

/// 2D affine transformation matrix:
/// `x' = a * x + c * y + tx`
/// `y' = b * x + d * y + ty`
///
/// Deserializes from either explicit matrix components (`a`, `b`, `c`, `d`, `tx`, `ty`) or a
/// compact TRS form (`translate`, `rotate_deg`, `scale`, `origin`, `mirror_x`, `mirror_y`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Transform2D {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub tx: f32,
    pub ty: f32,
}

impl Default for Transform2D {
    fn default() -> Self {
        Self::identity()
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ScaleInput {
    Uniform(f32),
    Pair(Vec2),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Transform2DInput {
    Matrix {
        a: f32,
        b: f32,
        c: f32,
        d: f32,
        tx: f32,
        ty: f32,
    },
    Decomposed {
        #[serde(default)]
        translate: Option<Vec2>,
        #[serde(default)]
        rotate_deg: Option<f32>,
        #[serde(default)]
        scale: Option<ScaleInput>,
        #[serde(default)]
        origin: Option<Vec2>,
        #[serde(default)]
        mirror_x: bool,
        #[serde(default)]
        mirror_y: bool,
    },
}

impl<'de> Deserialize<'de> for Transform2D {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        match Transform2DInput::deserialize(deserializer)? {
            Transform2DInput::Matrix { a, b, c, d, tx, ty } => Ok(Self { a, b, c, d, tx, ty }),
            Transform2DInput::Decomposed {
                translate,
                rotate_deg,
                scale,
                origin,
                mirror_x,
                mirror_y,
            } => {
                let scale_vec = match scale {
                    Some(ScaleInput::Uniform(s)) => Vec2::new(s, s),
                    Some(ScaleInput::Pair(v)) => v,
                    None => Vec2::new(1.0, 1.0),
                };
                Ok(Self::from_trs(
                    translate.unwrap_or_default(),
                    rotate_deg.unwrap_or(0.0),
                    scale_vec,
                    origin.unwrap_or_default(),
                    mirror_x,
                    mirror_y,
                ))
            }
        }
    }
}

impl Transform2D {
    /// Identity transform leaving all points unchanged.
    pub const fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx: 0.0,
            ty: 0.0,
        }
    }

    /// Translation by `(dx, dy)`.
    pub const fn translate(dx: f32, dy: f32) -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx: dx,
            ty: dy,
        }
    }

    /// Non-uniform scaling by `(sx, sy)` around the origin.
    pub const fn scale(sx: f32, sy: f32) -> Self {
        Self {
            a: sx,
            b: 0.0,
            c: 0.0,
            d: sy,
            tx: 0.0,
            ty: 0.0,
        }
    }

    /// Rotation by `radians` around the origin.
    pub fn rotate_rad(radians: f32) -> Self {
        let (s, c) = radians.sin_cos();
        Self {
            a: c,
            b: s,
            c: -s,
            d: c,
            tx: 0.0,
            ty: 0.0,
        }
    }

    /// Rotation by `degrees` around the origin.
    pub fn rotate_deg(degrees: f32) -> Self {
        Self::rotate_rad(degrees.to_radians())
    }

    /// Rotation by `degrees` around `center`.
    pub fn rotate_around(center: Vec2, degrees: f32) -> Self {
        Self::translate(-center.x, -center.y)
            .then(Self::rotate_deg(degrees))
            .then(Self::translate(center.x, center.y))
    }

    /// Reflection across the vertical line `x = axis_x`.
    pub const fn mirror_x(axis_x: f32) -> Self {
        Self {
            a: -1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx: 2.0 * axis_x,
            ty: 0.0,
        }
    }

    /// Reflection across the horizontal line `y = axis_y`.
    pub const fn mirror_y(axis_y: f32) -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: -1.0,
            tx: 0.0,
            ty: 2.0 * axis_y,
        }
    }

    /// Constructs a transform from origin-anchored mirror, scale, rotation (degrees), and translation.
    pub fn from_trs(
        translate: Vec2,
        rotate_deg: f32,
        scale: Vec2,
        origin: Vec2,
        mirror_x: bool,
        mirror_y: bool,
    ) -> Self {
        let sx = if mirror_x { -scale.x } else { scale.x };
        let sy = if mirror_y { -scale.y } else { scale.y };
        Self::translate(-origin.x, -origin.y)
            .then(Self::scale(sx, sy))
            .then(Self::rotate_deg(rotate_deg))
            .then(Self::translate(
                origin.x + translate.x,
                origin.y + translate.y,
            ))
    }

    /// Composes `self` followed by `next` (`p -> next(self(p))`).
    pub const fn then(self, next: Self) -> Self {
        Self {
            a: next.a * self.a + next.c * self.b,
            b: next.b * self.a + next.d * self.b,
            c: next.a * self.c + next.c * self.d,
            d: next.b * self.c + next.d * self.d,
            tx: next.a * self.tx + next.c * self.ty + next.tx,
            ty: next.b * self.tx + next.d * self.ty + next.ty,
        }
    }

    /// Applies this affine transform to a 2D point.
    pub fn apply(self, p: Vec2) -> Vec2 {
        Vec2::new(
            self.a * p.x + self.c * p.y + self.tx,
            self.b * p.x + self.d * p.y + self.ty,
        )
    }

    /// Returns true if every matrix component is finite.
    pub fn is_finite(self) -> bool {
        self.a.is_finite()
            && self.b.is_finite()
            && self.c.is_finite()
            && self.d.is_finite()
            && self.tx.is_finite()
            && self.ty.is_finite()
    }

    /// Upper-bound linear scaling factor for curve sampling density adjustments.
    pub fn max_scale(self) -> f32 {
        let sx = (self.a * self.a + self.b * self.b).sqrt();
        let sy = (self.c * self.c + self.d * self.d).sqrt();
        sx.max(sy)
    }
}

/// Samples a smooth centripetal Catmull-Rom spline through `points`.
///
/// `tension` lies in `[0.0, 1.0]` (`0.5` is standard Catmull-Rom; `0.0` produces straight chords).
pub fn sample_catmull_rom(
    points: &[Vec2],
    closed: bool,
    tension: f32,
    step: f32,
) -> Result<Vec<Vec2>> {
    validate_step(step)?;
    if !tension.is_finite() || !(0.0..=1.0).contains(&tension) {
        return Err(Error::InvalidParameter(format!(
            "smooth spline tension must be within 0.0..=1.0, got {tension}"
        )));
    }
    if points.len() < 2 {
        return Err(Error::InvalidParameter(
            "smooth spline requires at least two points".into(),
        ));
    }
    if points.iter().any(|p| !p.is_finite()) {
        return Err(Error::InvalidParameter(
            "smooth spline points must be finite".into(),
        ));
    }

    // Deduplicate consecutive identical points.
    let mut pts = Vec::with_capacity(points.len());
    pts.push(points[0]);
    for &p in &points[1..] {
        if let Some(&last) = pts.last()
            && last.distance(p) > 1e-5
        {
            pts.push(p);
        }
    }
    if closed && pts.len() > 2 && pts[0].distance(*pts.last().unwrap_or(&pts[0])) <= 1e-5 {
        pts.pop();
    }
    if pts.len() < 2 {
        return Ok(pts);
    }
    if pts.len() == 2 {
        let mut out = pts.clone();
        if closed {
            out.push(pts[0]);
        }
        return Ok(out);
    }

    let n = pts.len();
    let seg_count = if closed { n } else { n - 1 };
    let tangent_scale = 2.0 * tension;
    let mut out = Vec::new();

    for i in 0..seg_count {
        let (p0, p1, p2, p3) = if closed {
            (
                pts[(i + n - 1) % n],
                pts[i],
                pts[(i + 1) % n],
                pts[(i + 2) % n],
            )
        } else {
            let p1 = pts[i];
            let p2 = pts[i + 1];
            let p0 = if i == 0 {
                Vec2::new(2.0 * p1.x - p2.x, 2.0 * p1.y - p2.y)
            } else {
                pts[i - 1]
            };
            let p3 = if i + 2 < n {
                pts[i + 2]
            } else {
                Vec2::new(2.0 * p2.x - p1.x, 2.0 * p2.y - p1.y)
            };
            (p0, p1, p2, p3)
        };

        // Centripetal knot spacing avoids cusps and loops on uneven point intervals.
        let dt01 = p0.distance(p1).sqrt().max(1e-4);
        let dt12 = p1.distance(p2).sqrt().max(1e-4);
        let dt23 = p2.distance(p3).sqrt().max(1e-4);

        let m1 = ((p1 - p0).scale(1.0 / dt01) - (p2 - p0).scale(1.0 / (dt01 + dt12))
            + (p2 - p1).scale(1.0 / dt12))
        .scale(dt12 * 0.5 * tangent_scale);
        let m2 = ((p2 - p1).scale(1.0 / dt12) - (p3 - p1).scale(1.0 / (dt12 + dt23))
            + (p3 - p2).scale(1.0 / dt23))
        .scale(dt12 * 0.5 * tangent_scale);

        let c1 = p1 + m1.scale(1.0 / 3.0);
        let c2 = p2 - m2.scale(1.0 / 3.0);
        let cubic = CubicBezier::new(p1, c1, c2, p2);

        let est_len = p1.distance(c1) + c1.distance(c2) + c2.distance(p2);
        let subdivs = ((est_len / step).ceil() as usize).clamp(4, 256);
        let start_k = if i == 0 { 0 } else { 1 };
        for k in start_k..=subdivs {
            let t = k as f32 / subdivs as f32;
            out.push(cubic.eval(t));
        }
    }

    Ok(out)
}

/// Samples a circular or elliptical arc into a polyline.
pub fn sample_arc(
    center: Vec2,
    radius_x: f32,
    radius_y: f32,
    start_angle_deg: f32,
    end_angle_deg: f32,
    rotation_deg: f32,
    step: f32,
) -> Result<Vec<Vec2>> {
    validate_step(step)?;
    if !center.is_finite()
        || !radius_x.is_finite()
        || !radius_y.is_finite()
        || radius_x <= 0.0
        || radius_y <= 0.0
    {
        return Err(Error::InvalidParameter(
            "arc center must be finite and radii must be finite and positive".into(),
        ));
    }
    if !start_angle_deg.is_finite() || !end_angle_deg.is_finite() || !rotation_deg.is_finite() {
        return Err(Error::InvalidParameter("arc angles must be finite".into()));
    }

    let start = start_angle_deg.to_radians();
    let end = end_angle_deg.to_radians();
    let sweep = end - start;
    let max_r = radius_x.max(radius_y);
    let arc_len = sweep.abs() * max_r;
    let segments = if sweep.abs() < 1e-6 {
        1
    } else {
        ((arc_len / step).ceil() as usize).clamp(8, 2048)
    };
    let (sin_rot, cos_rot) = rotation_deg.to_radians().sin_cos();

    let mut out = Vec::with_capacity(segments + 1);
    for i in 0..=segments {
        let t = i as f32 / segments as f32;
        let angle = start + sweep * t;
        let (s, c) = angle.sin_cos();
        let lx = radius_x * c;
        let ly = radius_y * s;
        out.push(Vec2::new(
            center.x + lx * cos_rot - ly * sin_rot,
            center.y + lx * sin_rot + ly * cos_rot,
        ));
    }
    Ok(out)
}

/// Samples a closed ellipse polygon (with final point equal to first point).
pub fn sample_ellipse(
    center: Vec2,
    radius_x: f32,
    radius_y: f32,
    rotation_deg: f32,
    step: f32,
) -> Result<Vec<Vec2>> {
    let mut pts = sample_arc(center, radius_x, radius_y, 0.0, 360.0, rotation_deg, step)?;
    if let Some(&first) = pts.first()
        && let Some(last) = pts.last_mut()
    {
        *last = first;
    }
    Ok(pts)
}

/// Samples a closed circle polygon (with final point equal to first point).
pub fn sample_circle(center: Vec2, radius: f32, step: f32) -> Result<Vec<Vec2>> {
    sample_ellipse(center, radius, radius, 0.0, step)
}

/// Samples a closed rectangle (optionally rounded and rotated around its center).
pub fn sample_rect(
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    corner_radius: f32,
    rotation_deg: f32,
    step: f32,
) -> Result<Vec<Vec2>> {
    validate_step(step)?;
    if !x.is_finite()
        || !y.is_finite()
        || !width.is_finite()
        || !height.is_finite()
        || width <= 0.0
        || height <= 0.0
    {
        return Err(Error::InvalidParameter(
            "rectangle coordinates must be finite and width/height must be positive".into(),
        ));
    }
    if !corner_radius.is_finite() || corner_radius < 0.0 || !rotation_deg.is_finite() {
        return Err(Error::InvalidParameter(
            "rectangle corner_radius must be non-negative and rotation_deg must be finite".into(),
        ));
    }

    let r = corner_radius.min(width * 0.5).min(height * 0.5);
    let mut pts = if r <= 1e-4 {
        vec![
            Vec2::new(x, y),
            Vec2::new(x + width, y),
            Vec2::new(x + width, y + height),
            Vec2::new(x, y + height),
            Vec2::new(x, y),
        ]
    } else {
        let mut ring = Vec::new();
        let corners = [
            (Vec2::new(x + width - r, y + r), -90.0_f32, 0.0_f32),
            (Vec2::new(x + width - r, y + height - r), 0.0, 90.0),
            (Vec2::new(x + r, y + height - r), 90.0, 180.0),
            (Vec2::new(x + r, y + r), 180.0, 270.0),
        ];
        for (c_center, a0, a1) in corners {
            let arc = sample_arc(c_center, r, r, a0, a1, 0.0, step)?;
            for pt in arc {
                if ring
                    .last()
                    .is_none_or(|&prev: &Vec2| prev.distance(pt) > 1e-4)
                {
                    ring.push(pt);
                }
            }
        }
        if let Some(&first) = ring.first() {
            ring.push(first);
        }
        ring
    };

    if rotation_deg.abs() > 1e-6 {
        let center = Vec2::new(x + width * 0.5, y + height * 0.5);
        let rot = Transform2D::rotate_around(center, rotation_deg);
        for p in &mut pts {
            *p = rot.apply(*p);
        }
    }

    Ok(pts)
}

/// Shortest Euclidean distance from `point` to the line segment `[start, end]`.
pub fn perpendicular_distance(point: Vec2, start: Vec2, end: Vec2) -> f32 {
    let seg = end - start;
    let len_sq = seg.length_sq();
    if len_sq <= 1e-12 {
        return point.distance(start);
    }
    let t = ((point - start).dot(seg) / len_sq).clamp(0.0, 1.0);
    let proj = start + seg.scale(t);
    point.distance(proj)
}

/// Ramer-Douglas-Peucker simplification returning the sorted indices of kept points.
pub fn simplify_indices_rdp(points: &[Vec2], epsilon: f32) -> Result<Vec<usize>> {
    simplify_indices_adaptive(points, epsilon, 0.0)
}

/// Ramer-Douglas-Peucker polyline simplification preserving exact start and end points.
pub fn simplify_polyline_rdp(points: &[Vec2], epsilon: f32) -> Result<Vec<Vec2>> {
    let indices = simplify_indices_rdp(points, epsilon)?;
    Ok(indices.into_iter().map(|i| points[i]).collect())
}

/// Curvature-adaptive Douglas-Peucker simplification returning kept point indices.
///
/// Higher `curvature_weight` preserves tighter vertices around sharp bends and inflections
/// while simplifying flat spans more aggressively. Setting `curvature_weight = 0.0` reduces
/// to standard Ramer-Douglas-Peucker simplification.
pub fn simplify_indices_adaptive(
    points: &[Vec2],
    tolerance: f32,
    curvature_weight: f32,
) -> Result<Vec<usize>> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(Error::InvalidParameter(format!(
            "simplification tolerance must be finite and non-negative, got {tolerance}"
        )));
    }
    if !curvature_weight.is_finite() || !(0.0..=10.0).contains(&curvature_weight) {
        return Err(Error::InvalidParameter(format!(
            "curvature_weight must be within 0.0..=10.0, got {curvature_weight}"
        )));
    }
    if points.iter().any(|p| !p.is_finite()) {
        return Err(Error::InvalidParameter(
            "polyline points must be finite".into(),
        ));
    }

    let n = points.len();
    if n <= 2 || tolerance == 0.0 {
        return Ok((0..n).collect());
    }

    // Precompute local unsigned turn angle at each interior vertex.
    let mut turn_angles = vec![0.0_f32; n];
    if curvature_weight > 0.0 {
        for i in 1..n - 1 {
            let v0 = points[i] - points[i - 1];
            let v1 = points[i + 1] - points[i];
            if v0.length_sq() > 1e-10 && v1.length_sq() > 1e-10 {
                let u0 = v0.normalized_or_x();
                let u1 = v1.normalized_or_x();
                turn_angles[i] = u0.dot(u1).clamp(-1.0, 1.0).acos();
            }
        }
    }

    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;

    let mut stack = Vec::with_capacity(32);
    stack.push((0usize, n - 1));

    while let Some((start, end)) = stack.pop() {
        if end <= start + 1 {
            continue;
        }
        let a = points[start];
        let b = points[end];
        let mut best_idx = start;
        let mut best_score = 0.0_f32;

        for i in (start + 1)..end {
            let dist = perpendicular_distance(points[i], a, b);
            let factor = if curvature_weight > 0.0 {
                1.0 + curvature_weight * (turn_angles[i] / FRAC_PI_2)
            } else {
                1.0
            };
            let score = dist * factor;
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }

        if best_score > tolerance && best_idx > start && best_idx < end {
            keep[best_idx] = true;
            stack.push((start, best_idx));
            stack.push((best_idx, end));
        }
    }

    Ok(keep
        .into_iter()
        .enumerate()
        .filter_map(|(idx, kept)| kept.then_some(idx))
        .collect())
}

/// Curvature-adaptive polyline simplification preserving endpoints and sharp turns.
pub fn simplify_polyline_adaptive(
    points: &[Vec2],
    tolerance: f32,
    curvature_weight: f32,
) -> Result<Vec<Vec2>> {
    let indices = simplify_indices_adaptive(points, tolerance, curvature_weight)?;
    Ok(indices.into_iter().map(|i| points[i]).collect())
}

/// Signed area of a simple polygon (shoelace formula).
///
/// Positive for counter-clockwise winding in standard Y-up math coordinates
/// (clockwise in Y-down screen coordinates).
pub fn polygon_signed_area(polygon: &[Vec2]) -> f32 {
    if polygon.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f32;
    for i in 0..polygon.len() {
        let a = polygon[i];
        let b = polygon[(i + 1) % polygon.len()];
        sum += a.x * b.y - b.x * a.y;
    }
    sum * 0.5
}

/// Axis-aligned bounding box `(min, max)` of a point slice, or `None` if empty.
pub fn polygon_bounds(points: &[Vec2]) -> Option<(Vec2, Vec2)> {
    let first = *points.first()?;
    let mut min_x = first.x;
    let mut max_x = first.x;
    let mut min_y = first.y;
    let mut max_y = first.y;
    for &p in &points[1..] {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    Some((Vec2::new(min_x, min_y), Vec2::new(max_x, max_y)))
}

/// Even-odd ray-casting point-in-polygon test.
pub fn point_in_polygon(point: Vec2, polygon: &[Vec2]) -> bool {
    let n = polygon.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let pi = polygon[i];
        let pj = polygon[j];
        let intersects = ((pi.y > point.y) != (pj.y > point.y))
            && (point.x < (pj.x - pi.x) * (point.y - pi.y) / (pj.y - pi.y) + pi.x);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Validates and cleans a polygon vertex ring (deduplicating adjacent points and removing
/// a redundant closing vertex so the returned ring has distinct consecutive vertices).
pub fn validate_polygon(polygon: &[Vec2]) -> Result<Vec<Vec2>> {
    if polygon.iter().any(|p| !p.is_finite()) {
        return Err(Error::InvalidParameter(
            "polygon vertices must be finite".into(),
        ));
    }
    let mut ring = Vec::with_capacity(polygon.len());
    for &p in polygon {
        if ring
            .last()
            .is_none_or(|&prev: &Vec2| prev.distance(p) > 1e-5)
        {
            ring.push(p);
        }
    }
    if ring.len() > 1 && ring[0].distance(*ring.last().unwrap_or(&ring[0])) <= 1e-5 {
        ring.pop();
    }
    if ring.len() < 3 {
        return Err(Error::InvalidParameter(
            "polygon requires at least three distinct vertices".into(),
        ));
    }
    Ok(ring)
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
