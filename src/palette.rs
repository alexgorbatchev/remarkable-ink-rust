//! Device-aware color palettes and Paper Pro RGBA extension encoding.

use crate::CanvasProfile;
use crate::brush::BrushTool;
use serde::{Deserialize, Serialize};

/// Two-byte header prefix introducing a 4-byte BGRA extension on `LineItem.extra_value_data`.
pub const RGBA_EXTENSION_TAG: [u8; 2] = [0x84, 0x01];

/// 8-bit sRGB color with alpha channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rgba {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba {
    /// Creates an RGBA color.
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// Creates an opaque RGB color (`a = 255`).
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    /// Returns a copy with the specified alpha byte.
    pub const fn with_alpha(self, a: u8) -> Self {
        Self { a, ..self }
    }

    /// Rec. 709 relative perceptual luminance in `[0.0, 1.0]`.
    pub fn luminance(self) -> f32 {
        (0.2126 * f32::from(self.r) + 0.7152 * f32::from(self.g) + 0.0722 * f32::from(self.b))
            / 255.0
    }

    /// Encodes this color into Paper Pro `[0x84, 0x01, B, G, R, A]` extension bytes.
    pub const fn to_bgra_extension(self) -> [u8; 6] {
        [
            RGBA_EXTENSION_TAG[0],
            RGBA_EXTENSION_TAG[1],
            self.b,
            self.g,
            self.r,
            self.a,
        ]
    }

    /// Decodes Paper Pro `[0x84, 0x01, B, G, R, A]` extension bytes if present.
    pub fn from_bgra_extension(data: &[u8]) -> Option<Self> {
        let index = data.windows(2).position(|w| w == RGBA_EXTENSION_TAG)?;
        let bgra = data.get(index + 2..index + 6)?;
        Some(Self {
            r: bgra[2],
            g: bgra[1],
            b: bgra[0],
            a: bgra[3],
        })
    }
}

/// Native reMarkable v6 pen palette identifiers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum NamedColor {
    #[default]
    Black,
    Gray,
    White,
    Yellow,
    Green,
    Pink,
    Blue,
    Red,
    GrayOverlap,
    Highlight,
    Green2,
    Cyan,
    Magenta,
    Yellow2,
}

impl NamedColor {
    /// All standard named palette entries in numeric ID order.
    pub const ALL: &'static [Self] = &[
        Self::Black,
        Self::Gray,
        Self::White,
        Self::Yellow,
        Self::Green,
        Self::Pink,
        Self::Blue,
        Self::Red,
        Self::GrayOverlap,
        Self::Highlight,
        Self::Green2,
        Self::Cyan,
        Self::Magenta,
        Self::Yellow2,
    ];

    /// Paper Pro / Paper Pro Move discrete color pen swatches.
    pub const COLOR_PEN_PALETTE: &'static [Self] = &[
        Self::Black,
        Self::Gray,
        Self::White,
        Self::Blue,
        Self::Red,
        Self::Green,
        Self::Yellow,
        Self::Pink,
        Self::Cyan,
        Self::Magenta,
        Self::Green2,
        Self::Yellow2,
    ];

    /// reMarkable 2 grayscale pen palette.
    pub const GRAYSCALE_PEN_PALETTE: &'static [Self] =
        &[Self::Black, Self::GrayOverlap, Self::Gray, Self::White];

    /// Returns the native `rmscene::PenColor` numeric identifier.
    pub const fn pen_color(self) -> rmscene::PenColor {
        rmscene::PenColor(match self {
            Self::Black => 0,
            Self::Gray => 1,
            Self::White => 2,
            Self::Yellow => 3,
            Self::Green => 4,
            Self::Pink => 5,
            Self::Blue => 6,
            Self::Red => 7,
            Self::GrayOverlap => 8,
            Self::Highlight => 9,
            Self::Green2 => 10,
            Self::Cyan => 11,
            Self::Magenta => 12,
            Self::Yellow2 => 13,
        })
    }

    /// Returns the canonical sRGB color matching `rmscene::PenColor::rgb`.
    pub fn rgba(self) -> Rgba {
        let c = self.pen_color().rgb();
        Rgba::rgb(c.r, c.g, c.b)
    }

    /// Short uppercase label suitable for calibration swatches.
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Black => "BLK",
            Self::Gray => "GRY",
            Self::White => "WHT",
            Self::Yellow => "YEL",
            Self::Green => "GRN",
            Self::Pink => "PNK",
            Self::Blue => "BLU",
            Self::Red => "RED",
            Self::GrayOverlap => "GOV",
            Self::Highlight => "HLT",
            Self::Green2 => "GN2",
            Self::Cyan => "CYN",
            Self::Magenta => "MAG",
            Self::Yellow2 => "YL2",
        }
    }
}

/// High-level ink color specification before hardware palette mapping.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum InkColor {
    /// Native named palette color.
    Named(NamedColor),
    /// Arbitrary RGBA color (tone-mapped on rM2, matched or RGBA-encoded on Paper Pro).
    Rgba(Rgba),
    /// Normalized grayscale tone in `[0.0, 1.0]` (`0.0` = black, `1.0` = white).
    Grayscale(f32),
}

impl Default for InkColor {
    fn default() -> Self {
        Self::Named(NamedColor::Black)
    }
}

impl InkColor {
    /// Converts this color to its representative sRGBA value.
    pub fn to_rgba(self) -> Rgba {
        match self {
            Self::Named(named) => named.rgba(),
            Self::Rgba(rgba) => rgba,
            Self::Grayscale(l) => {
                let v = (l.clamp(0.0, 1.0) * 255.0).round() as u8;
                Rgba::rgb(v, v, v)
            }
        }
    }
}

/// Result of resolving an [`InkColor`] for a specific tablet profile and brush tool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedColor {
    /// Native `rmscene::PenColor` field written to [`rmscene::Line::color`].
    pub pen_color: rmscene::PenColor,
    /// Optional extension bytes written to [`rmscene::LineItem::extra_value_data`].
    pub extra_value_data: Vec<u8>,
}

/// Encodes an RGBA color into Paper Pro `[0x84, 0x01, B, G, R, A]` extension bytes.
pub const fn encode_rgba_extension(rgba: Rgba) -> [u8; 6] {
    rgba.to_bgra_extension()
}

/// Decodes Paper Pro `[0x84, 0x01, B, G, R, A]` extension bytes if present.
pub fn decode_rgba_extension(data: &[u8]) -> Option<Rgba> {
    Rgba::from_bgra_extension(data)
}

/// Hardware-aware palette resolver for `Remarkable2`, `PaperPro`, and `PaperProMove`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevicePalette;

impl DevicePalette {
    /// Default alpha byte for translucent Paper Pro shader washes when an opaque color is given.
    pub const DEFAULT_SHADER_ALPHA: u8 = 72;
    /// Default alpha byte for translucent Paper Pro highlighters when an opaque color is given.
    pub const DEFAULT_HIGHLIGHTER_ALPHA: u8 = 115;

    /// Resolves an [`InkColor`] to native v6 `.rm` color fields for the target profile and tool.
    ///
    /// - `Eraser` always resolves to white without RGBA extensions.
    /// - `Remarkable2` maps every color to grayscale native palette entries with empty
    ///   `extra_value_data`.
    /// - `PaperPro` and `PaperProMove` map `InkColor::Named` and `InkColor::Grayscale` on opaque
    ///   pens to native `PenColor` entries with empty `extra_value_data`, encode arbitrary
    ///   `InkColor::Rgba` on opaque pens via `PenColor::Highlight` plus `[0x84, 0x01, B, G, R, A]`
    ///   (supported natively across all Paper Pro brushes), and encode `Highlighter` / `Shader`
    ///   strokes using `PenColor::Highlight` plus translucent BGRA extension bytes.
    pub fn resolve_color(profile: CanvasProfile, tool: BrushTool, color: InkColor) -> EncodedColor {
        if tool.is_eraser() {
            return EncodedColor {
                pen_color: NamedColor::White.pen_color(),
                extra_value_data: Vec::new(),
            };
        }

        if !profile.supports_color() {
            return Self::resolve_grayscale(tool, color);
        }

        if tool.is_translucent() {
            let mut rgba = color.to_rgba();
            if rgba.a == 255 {
                rgba.a = match tool {
                    BrushTool::Shader => Self::DEFAULT_SHADER_ALPHA,
                    _ => Self::DEFAULT_HIGHLIGHTER_ALPHA,
                };
            }
            // Paper Pro alpha 0 or 255 falls back to default opacity in rmscene; keep explicit
            // translucent values in 1..=254 when the caller did not ask for 0.
            let encoded_alpha = if rgba.a == 0 { 1 } else { rgba.a };
            let ext = rgba.with_alpha(encoded_alpha).to_bgra_extension().to_vec();
            return EncodedColor {
                pen_color: NamedColor::Highlight.pen_color(),
                extra_value_data: ext,
            };
        }

        match color {
            InkColor::Named(named) => EncodedColor {
                pen_color: named.pen_color(),
                extra_value_data: Vec::new(),
            },
            InkColor::Grayscale(l) => EncodedColor {
                pen_color: Self::grayscale_pen_color(l),
                extra_value_data: Vec::new(),
            },
            InkColor::Rgba(rgba) => {
                // Empirical Paper Pro hardware behavior: all opaque brushes honor
                // `[0x84, 0x01, B, G, R, A]` when `line.color == PenColor::Highlight` (9)
                // and composite with opaque SourceOver. Keep alpha in `1..=254` so `rmscene`
                // preserves the exact byte rather than substituting a fallback opacity.
                let encoded_alpha = rgba.a.clamp(1, 254);
                let ext = rgba.with_alpha(encoded_alpha).to_bgra_extension().to_vec();
                EncodedColor {
                    pen_color: NamedColor::Highlight.pen_color(),
                    extra_value_data: ext,
                }
            }
        }
    }

    /// Returns the canonical pen swatches for a hardware profile.
    pub const fn pen_swatches(profile: CanvasProfile) -> &'static [NamedColor] {
        if profile.supports_color() {
            NamedColor::COLOR_PEN_PALETTE
        } else {
            NamedColor::GRAYSCALE_PEN_PALETTE
        }
    }

    /// Returns curated multi-pass shader/highlighter RGBA swatches for a hardware profile.
    pub fn shader_swatches(profile: CanvasProfile) -> Vec<(&'static str, InkColor)> {
        if profile.supports_color() {
            vec![
                ("CYN", InkColor::Rgba(Rgba::new(56, 178, 224, 78))),
                ("MAG", InkColor::Rgba(Rgba::new(224, 78, 178, 78))),
                ("YEL", InkColor::Rgba(Rgba::new(248, 214, 48, 86))),
                ("AMB", InkColor::Rgba(Rgba::new(236, 134, 44, 80))),
                ("TEL", InkColor::Rgba(Rgba::new(42, 168, 146, 80))),
                ("VLT", InkColor::Rgba(Rgba::new(124, 92, 214, 78))),
            ]
        } else {
            vec![
                ("DRK", InkColor::Grayscale(0.25)),
                ("MID", InkColor::Grayscale(0.55)),
                ("LGT", InkColor::Grayscale(0.75)),
            ]
        }
    }

    fn resolve_grayscale(tool: BrushTool, color: InkColor) -> EncodedColor {
        if let InkColor::Named(
            named @ (NamedColor::Black
            | NamedColor::Gray
            | NamedColor::White
            | NamedColor::GrayOverlap),
        ) = color
        {
            let pen_color = if tool.is_translucent() && named == NamedColor::Black {
                NamedColor::GrayOverlap.pen_color()
            } else {
                named.pen_color()
            };
            return EncodedColor {
                pen_color,
                extra_value_data: Vec::new(),
            };
        }

        let luminance = match color {
            InkColor::Grayscale(l) => l.clamp(0.0, 1.0),
            other => other.to_rgba().luminance(),
        };

        let pen_color = if tool.is_translucent() {
            if luminance < 0.45 {
                NamedColor::GrayOverlap.pen_color()
            } else if luminance < 0.88 {
                NamedColor::Gray.pen_color()
            } else {
                NamedColor::White.pen_color()
            }
        } else {
            Self::grayscale_pen_color(luminance)
        };

        EncodedColor {
            pen_color,
            extra_value_data: Vec::new(),
        }
    }

    fn grayscale_pen_color(luminance: f32) -> rmscene::PenColor {
        let l = luminance.clamp(0.0, 1.0);
        if l < 0.28 {
            NamedColor::Black.pen_color()
        } else if l < 0.52 {
            NamedColor::GrayOverlap.pen_color()
        } else if l < 0.84 {
            NamedColor::Gray.pen_color()
        } else {
            NamedColor::White.pen_color()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgba_extension_roundtrips_with_rmscene() {
        let color = Rgba::new(0x11, 0x22, 0x33, 128);
        let bytes = encode_rgba_extension(color);
        assert_eq!(bytes, [0x84, 0x01, 0x33, 0x22, 0x11, 128]);
        assert_eq!(decode_rgba_extension(&bytes), Some(color));
        assert_eq!(decode_rgba_extension(&[0x84, 0x01, 0x33]), None);

        let extracted =
            rmscene::extract_highlighter_color(&bytes, rmscene::DEFAULT_HIGHLIGHTER_COLOR);
        assert_eq!(extracted.r, 0x11);
        assert_eq!(extracted.g, 0x22);
        assert_eq!(extracted.b, 0x33);
        assert!((extracted.alpha - 128.0 / 255.0).abs() < 1e-6);
    }

    #[test]
    fn remarkable2_maps_colors_to_grayscale_without_rgba_extension() {
        let red = DevicePalette::resolve_color(
            CanvasProfile::Remarkable2,
            BrushTool::Fineliner,
            InkColor::Named(NamedColor::Red),
        );
        assert!(red.extra_value_data.is_empty());
        assert_eq!(red.pen_color, NamedColor::GrayOverlap.pen_color());

        let black = DevicePalette::resolve_color(
            CanvasProfile::Remarkable2,
            BrushTool::Fineliner,
            InkColor::Grayscale(0.05),
        );
        assert_eq!(black.pen_color, NamedColor::Black.pen_color());

        let white = DevicePalette::resolve_color(
            CanvasProfile::Remarkable2,
            BrushTool::Fineliner,
            InkColor::Grayscale(0.95),
        );
        assert_eq!(white.pen_color, NamedColor::White.pen_color());

        let shader = DevicePalette::resolve_color(
            CanvasProfile::Remarkable2,
            BrushTool::Shader,
            InkColor::Rgba(Rgba::new(40, 120, 200, 80)),
        );
        assert!(shader.extra_value_data.is_empty());
        assert_eq!(shader.pen_color, NamedColor::GrayOverlap.pen_color());
    }

    #[test]
    fn paper_pro_and_move_encode_color_pens_and_shader_rgba() {
        for profile in [CanvasProfile::PaperPro, CanvasProfile::PaperProMove] {
            let named_blue = DevicePalette::resolve_color(
                profile,
                BrushTool::Fineliner,
                InkColor::Named(NamedColor::Blue),
            );
            assert_eq!(named_blue.pen_color, NamedColor::Blue.pen_color());
            assert!(named_blue.extra_value_data.is_empty());

            let custom_amber = DevicePalette::resolve_color(
                profile,
                BrushTool::Paintbrush,
                InkColor::Rgba(Rgba::rgb(238, 168, 78)),
            );
            assert_eq!(custom_amber.pen_color, NamedColor::Highlight.pen_color());
            assert_eq!(
                custom_amber.extra_value_data,
                vec![0x84, 0x01, 78, 168, 238, 254]
            );

            let shader = DevicePalette::resolve_color(
                profile,
                BrushTool::Shader,
                InkColor::Rgba(Rgba::new(200, 80, 150, 90)),
            );
            assert_eq!(shader.pen_color, NamedColor::Highlight.pen_color());
            assert_eq!(shader.extra_value_data, vec![0x84, 0x01, 150, 80, 200, 90]);

            let named_hl = DevicePalette::resolve_color(
                profile,
                BrushTool::Highlighter,
                InkColor::Named(NamedColor::Yellow),
            );
            assert_eq!(named_hl.pen_color, NamedColor::Highlight.pen_color());
            let decoded = decode_rgba_extension(&named_hl.extra_value_data).unwrap();
            assert_eq!(decoded.a, DevicePalette::DEFAULT_HIGHLIGHTER_ALPHA);

            let eraser = DevicePalette::resolve_color(
                profile,
                BrushTool::Eraser,
                InkColor::Named(NamedColor::Red),
            );
            assert_eq!(eraser.pen_color, NamedColor::White.pen_color());
            assert!(eraser.extra_value_data.is_empty());
        }
    }
}
