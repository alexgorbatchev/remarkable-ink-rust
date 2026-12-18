//! High-level reMarkable native ink synthesis built on [`rmscene`].
#![doc = include_str!("../README.md")]

use serde::{Deserialize, Serialize};

/// Errors produced during ink synthesis and scene compilation.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Scene encoding or validation failed in `rmscene`.
    #[error("scene error: {0}")]
    Scene(#[from] rmscene::Error),
    /// Declarative scene JSON failed to parse or serialize.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// Caller supplied an invalid canvas, brush, or geometry parameter.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
    /// Raster image decoding or processing failed.
    #[cfg(feature = "raster")]
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
}

/// Result alias for `remarkable-ink`.
pub type Result<T> = std::result::Result<T, Error>;

/// Target reMarkable tablet hardware profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CanvasProfile {
    /// reMarkable 1 / 2 (1404 x 1872 at 226 DPI, grayscale).
    Remarkable2,
    /// reMarkable Paper Pro (1620 x 2160 at 229 DPI, color).
    PaperPro,
    /// reMarkable Paper Pro Move (954 x 1696 at 264 DPI, color).
    PaperProMove,
}

/// Page orientation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Orientation {
    #[default]
    Portrait,
    Landscape,
}

/// Hardware canvas geometry in reMarkable `.rm` native units.
///
/// In v6 `.rm` coordinates, `x = 0` is the horizontal center of the page
/// (`x` spans `[-width / 2, width / 2]`) and `y = 0` is the top edge
/// (`y` spans `[0, height]`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CanvasDimensions {
    pub width: f32,
    pub height: f32,
    pub dpi: f32,
}

impl CanvasDimensions {
    /// Minimum X coordinate on the page.
    pub fn min_x(self) -> f32 {
        -self.width / 2.0
    }

    /// Maximum X coordinate on the page.
    pub fn max_x(self) -> f32 {
        self.width / 2.0
    }
}

impl CanvasProfile {
    /// Returns whether this tablet hardware supports color ink and shaders.
    pub const fn supports_color(self) -> bool {
        match self {
            Self::Remarkable2 => false,
            Self::PaperPro | Self::PaperProMove => true,
        }
    }

    /// Returns native `.rm` canvas dimensions for the requested orientation.
    pub const fn dimensions(self, orientation: Orientation) -> CanvasDimensions {
        let (w, h, dpi) = match self {
            Self::Remarkable2 => (1404.0, 1872.0, 226.0),
            Self::PaperPro => (1620.0, 2160.0, 229.0),
            Self::PaperProMove => (954.0, 1696.0, 264.0),
        };
        match orientation {
            Orientation::Portrait => CanvasDimensions {
                width: w,
                height: h,
                dpi,
            },
            Orientation::Landscape => CanvasDimensions {
                width: h,
                height: w,
                dpi,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_dimensions_and_bounds_match_orientation() {
        let portrait = CanvasProfile::Remarkable2.dimensions(Orientation::Portrait);
        assert_eq!(portrait.width, 1404.0);
        assert_eq!(portrait.height, 1872.0);
        assert_eq!(portrait.min_x(), -702.0);
        assert_eq!(portrait.max_x(), 702.0);
        assert!(!CanvasProfile::Remarkable2.supports_color());

        let landscape = CanvasProfile::PaperPro.dimensions(Orientation::Landscape);
        assert_eq!(landscape.width, 2160.0);
        assert_eq!(landscape.height, 1620.0);
        assert!(CanvasProfile::PaperPro.supports_color());

        let move_portrait = CanvasProfile::PaperProMove.dimensions(Orientation::Portrait);
        assert_eq!(move_portrait.width, 954.0);
        assert_eq!(move_portrait.height, 1696.0);
        assert!(CanvasProfile::PaperProMove.supports_color());
    }
}
