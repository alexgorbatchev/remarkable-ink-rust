//! Direct valid v6 `.rm` scene construction and binary emission via [`rmscene`].

use crate::brush::SynthesizedStroke;
use crate::{Error, Result};
use rmscene::{
    Author, Block, BlockData, BlockInfo, CrdtId, Group, GroupItem, Item, LineItem, LwwValue,
    MigrationInfo, PageInfo, Scene, SceneInfo, SceneTree,
};

/// Canonical root group identifier in reMarkable v6 `.rm` scenes.
pub const ROOT_GROUP_ID: CrdtId = CrdtId { part1: 0, part2: 1 };

/// CRDT sequence start/end sentinel identifier.
pub const END_MARKER: CrdtId = CrdtId { part1: 0, part2: 0 };

/// Default deterministic 16-byte author UUID emitted for synthesized scenes.
pub const DEFAULT_AUTHOR_UUID: [u8; 16] = [
    0x72, 0x6d, 0x69, 0x6e, 0x6b, 0x2d, 0x41, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
];

/// A named layer holding ordered synthesized strokes.
#[derive(Clone, Debug, PartialEq)]
pub struct InkLayer {
    pub name: String,
    pub visible: bool,
    pub strokes: Vec<SynthesizedStroke>,
}

impl InkLayer {
    /// Creates a new visible layer with the given name.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            visible: true,
            strokes: Vec::new(),
        }
    }

    /// Sets initial layer visibility.
    pub fn visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    /// Appends a single synthesized stroke to this layer.
    pub fn push_stroke(&mut self, stroke: SynthesizedStroke) {
        self.strokes.push(stroke);
    }

    /// Appends multiple synthesized strokes to this layer.
    pub fn extend_strokes(&mut self, strokes: impl IntoIterator<Item = SynthesizedStroke>) {
        self.strokes.extend(strokes);
    }

    /// Returns total point count across all strokes in this layer.
    pub fn point_count(&self) -> usize {
        self.strokes.iter().map(|s| s.line.points.len()).sum()
    }
}

/// Deterministic builder that compiles named [`InkLayer`] collections into a valid v6 [`Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct SceneBuilder {
    pub author_uuid: [u8; 16],
    pub layers: Vec<InkLayer>,
    pub background_visible: bool,
    pub root_document_visible: bool,
}

impl Default for SceneBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneBuilder {
    /// Creates an empty scene builder using [`DEFAULT_AUTHOR_UUID`].
    pub fn new() -> Self {
        Self {
            author_uuid: DEFAULT_AUTHOR_UUID,
            layers: Vec::new(),
            background_visible: true,
            root_document_visible: true,
        }
    }

    /// Sets a custom 16-byte author UUID.
    pub fn with_author_uuid(mut self, author_uuid: [u8; 16]) -> Self {
        self.author_uuid = author_uuid;
        self
    }

    /// Appends a named layer and returns its index.
    pub fn add_layer(&mut self, layer: InkLayer) -> usize {
        let index = self.layers.len();
        self.layers.push(layer);
        index
    }

    /// Returns a mutable reference to an existing layer by index.
    pub fn layer_mut(&mut self, index: usize) -> Option<&mut InkLayer> {
        self.layers.get_mut(index)
    }

    /// Returns total stroke count across all layers.
    pub fn stroke_count(&self) -> usize {
        self.layers.iter().map(|l| l.strokes.len()).sum()
    }

    /// Returns total point count across all layers.
    pub fn point_count(&self) -> usize {
        self.layers.iter().map(InkLayer::point_count).sum()
    }

    /// Compiles the layers and strokes into a valid v6 [`rmscene::Scene`].
    pub fn build_scene(&self) -> Result<Scene> {
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            for (stroke_idx, stroke) in layer.strokes.iter().enumerate() {
                if stroke.line.points.is_empty() {
                    return Err(Error::InvalidParameter(format!(
                        "layer {layer_idx} stroke {stroke_idx} has no points"
                    )));
                }
                if stroke
                    .line
                    .points
                    .iter()
                    .any(|p| !p.x.is_finite() || !p.y.is_finite())
                {
                    return Err(Error::InvalidParameter(format!(
                        "layer {layer_idx} stroke {stroke_idx} contains non-finite coordinates"
                    )));
                }
            }
        }

        let mut ids = IdAllocator::new(1);
        let mut blocks = Vec::new();

        // 1. Authors block.
        blocks.push(versioned_block(
            1,
            1,
            BlockData::Authors(vec![Author {
                id: 1,
                uuid: self.author_uuid.to_vec(),
                extra_data: Vec::new(),
            }]),
        ));

        // 2. Migration info block.
        blocks.push(versioned_block(
            1,
            1,
            BlockData::Migration(MigrationInfo {
                migration_id: ids.next(),
                is_device: true,
                unknown: None,
            }),
        ));

        // 3. Page info block.
        blocks.push(versioned_block(
            0,
            1,
            BlockData::Page(PageInfo {
                loads_count: 1,
                merges_count: 0,
                text_chars_count: 0,
                text_lines_count: 0,
                type_folio_use_count: Some(0),
            }),
        ));

        // Allocate deterministic node IDs for every layer.
        let layer_node_ids: Vec<CrdtId> = (0..self.layers.len()).map(|_| ids.next()).collect();

        // 4. SceneTree blocks linking each layer under the root group.
        for &node_id in &layer_node_ids {
            blocks.push(versioned_block(
                1,
                1,
                BlockData::Tree(SceneTree {
                    tree_id: node_id,
                    node_id: END_MARKER,
                    is_update: true,
                    parent_id: ROOT_GROUP_ID,
                    parent_extra_data: Vec::new(),
                }),
            ));
        }

        // 5. Root group TreeNode block.
        blocks.push(versioned_block(
            1,
            1,
            BlockData::Node(Box::new(Group {
                node_id: ROOT_GROUP_ID,
                label: lww_string(END_MARKER, String::new()),
                visible: lww_bool(END_MARKER, true),
                anchor_id: None,
                anchor_type: None,
                anchor_threshold: None,
                anchor_origin_x: None,
            })),
        ));

        // 6. CRDT-linked GroupItem entries under the root group for layer ordering.
        let mut prev_group_item = END_MARKER;
        for &layer_node_id in &layer_node_ids {
            let item_id = ids.next();
            blocks.push(versioned_block(
                1,
                1,
                BlockData::Group(GroupItem {
                    parent_id: ROOT_GROUP_ID,
                    item: Item {
                        item_id,
                        left_id: prev_group_item,
                        right_id: END_MARKER,
                        deleted_length: 0,
                        value: Some(layer_node_id),
                    },
                    extra_value_data: Vec::new(),
                }),
            ));
            prev_group_item = item_id;
        }

        // 7. Layer TreeNode blocks and their CRDT-linked v2 LineItem strokes.
        for (layer, &layer_node_id) in self.layers.iter().zip(&layer_node_ids) {
            let label_ts = ids.next();
            let visible_ts = ids.next();
            blocks.push(versioned_block(
                1,
                1,
                BlockData::Node(Box::new(Group {
                    node_id: layer_node_id,
                    label: lww_string(label_ts, layer.name.clone()),
                    visible: lww_bool(visible_ts, layer.visible),
                    anchor_id: None,
                    anchor_type: None,
                    anchor_threshold: None,
                    anchor_origin_x: None,
                })),
            ));

            let mut prev_line_item = END_MARKER;
            for stroke in &layer.strokes {
                let item_id = ids.next();
                let line_ts = ids.next();
                let mut line = stroke.line.clone();
                line.timestamp = line_ts;

                blocks.push(versioned_block(
                    2,
                    2,
                    BlockData::Line(LineItem {
                        parent_id: layer_node_id,
                        item: Item {
                            item_id,
                            left_id: prev_line_item,
                            right_id: END_MARKER,
                            deleted_length: 0,
                            value: Some(line),
                        },
                        extra_value_data: stroke.extra_value_data.clone(),
                    }),
                ));
                prev_line_item = item_id;
            }
        }

        // 8. SceneInfo block recording active layer and background flags.
        let current_layer_id = layer_node_ids.first().copied().unwrap_or(ROOT_GROUP_ID);
        blocks.push(versioned_block(
            1,
            1,
            BlockData::SceneInfo(SceneInfo {
                current_layer: lww_id(ids.next(), current_layer_id),
                background_visible: lww_bool(ids.next(), self.background_visible),
                root_document_visible: lww_bool(ids.next(), self.root_document_visible),
            }),
        ));

        Ok(Scene { blocks })
    }

    /// Compiles and encodes this scene into v6 `.rm` binary bytes.
    pub fn to_rm_bytes(&self) -> Result<Vec<u8>> {
        let scene = self.build_scene()?;
        Ok(scene.to_bytes()?)
    }
}

struct IdAllocator {
    author: u8,
    counter: u64,
}

impl IdAllocator {
    const fn new(author: u8) -> Self {
        Self { author, counter: 0 }
    }

    fn next(&mut self) -> CrdtId {
        self.counter += 1;
        CrdtId {
            part1: self.author,
            part2: self.counter,
        }
    }
}

fn versioned_block(min_version: u8, current_version: u8, data: BlockData) -> Block {
    Block {
        info: BlockInfo {
            offset: 0,
            size: 0,
            unknown: 0,
            min_version,
            current_version,
        },
        data,
        extra_data: Vec::new(),
    }
}

fn lww_string(timestamp: CrdtId, value: String) -> LwwValue<String> {
    let is_ascii = value.is_ascii();
    LwwValue {
        timestamp,
        value,
        extra_data: Vec::new(),
        value_extra_data: Vec::new(),
        value_is_ascii: is_ascii,
    }
}

fn lww_bool(timestamp: CrdtId, value: bool) -> LwwValue<bool> {
    LwwValue {
        timestamp,
        value,
        extra_data: Vec::new(),
        value_extra_data: Vec::new(),
        value_is_ascii: true,
    }
}

fn lww_id(timestamp: CrdtId, value: CrdtId) -> LwwValue<CrdtId> {
    LwwValue {
        timestamp,
        value,
        extra_data: Vec::new(),
        value_extra_data: Vec::new(),
        value_is_ascii: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CanvasProfile;
    use crate::brush::{BrushConfig, BrushTool};
    use crate::geometry::Vec2;
    use crate::palette::{InkColor, Rgba};

    #[test]
    fn emitted_scene_has_valid_v6_blocks_crdt_links_and_roundtrips() {
        let mut builder = SceneBuilder::new().with_author_uuid([0xAA; 16]);

        let mut wash_layer = InkLayer::new("Color Wash");
        let wash = BrushConfig::preset(BrushTool::Shader)
            .color(InkColor::Rgba(Rgba::new(40, 180, 220, 88)))
            .synthesize_polyline(
                CanvasProfile::PaperPro,
                &[Vec2::new(-100.0, 100.0), Vec2::new(100.0, 100.0)],
                0,
            )
            .unwrap();
        wash_layer.push_stroke(wash);

        let mut ink_layer = InkLayer::new("Linework").visible(true);
        let stroke_a = BrushConfig::preset(BrushTool::Fineliner)
            .synthesize_polyline(
                CanvasProfile::PaperPro,
                &[Vec2::new(-80.0, 140.0), Vec2::new(80.0, 140.0)],
                1,
            )
            .unwrap();
        let stroke_b = BrushConfig::preset(BrushTool::Calligraphy)
            .synthesize_polyline(
                CanvasProfile::PaperPro,
                &[Vec2::new(-80.0, 180.0), Vec2::new(80.0, 180.0)],
                2,
            )
            .unwrap();
        ink_layer.extend_strokes([stroke_a, stroke_b]);

        let l0 = builder.add_layer(wash_layer);
        let _l1 = builder.add_layer(ink_layer);
        assert_eq!(l0, 0);
        assert!(builder.layer_mut(0).is_some());
        assert_eq!(builder.stroke_count(), 3);
        assert!(builder.point_count() > 20);

        let bytes = builder.to_rm_bytes().unwrap();
        let parsed = rmscene::parse(&bytes).unwrap();
        assert_eq!(parsed.to_bytes().unwrap(), bytes);

        assert!(matches!(parsed.blocks[0].data, BlockData::Authors(_)));
        assert!(matches!(parsed.blocks[1].data, BlockData::Migration(_)));
        assert!(matches!(parsed.blocks[2].data, BlockData::Page(_)));
        assert!(matches!(
            parsed.blocks.last().unwrap().data,
            BlockData::SceneInfo(_)
        ));

        let group_items: Vec<&GroupItem> = parsed
            .blocks
            .iter()
            .filter_map(|b| match &b.data {
                BlockData::Group(g) => Some(g),
                _ => None,
            })
            .collect();
        assert_eq!(group_items.len(), 2);
        assert_eq!(group_items[0].parent_id, ROOT_GROUP_ID);
        assert_eq!(group_items[0].item.left_id, END_MARKER);
        assert_eq!(group_items[1].item.left_id, group_items[0].item.item_id);

        let line_items: Vec<&LineItem> = parsed.line_items().collect();
        assert_eq!(line_items.len(), 3);
        // Layer 1 has 1 stroke; layer 2 has 2 CRDT-linked strokes.
        assert_eq!(line_items[0].item.left_id, END_MARKER);
        assert_eq!(line_items[1].item.left_id, END_MARKER);
        assert_eq!(line_items[2].item.left_id, line_items[1].item.item_id);
        assert_eq!(line_items[1].parent_id, line_items[2].parent_id);
        assert_ne!(line_items[0].parent_id, line_items[1].parent_id);

        let svg = rmscene::render_rm_to_svg(&bytes, &rmscene::SvgOptions::default()).unwrap();
        assert!(svg.contains("<polyline"));
        assert!(svg.contains("rgb(40,180,220)"));
    }

    #[test]
    fn empty_scene_and_invalid_strokes_behave_cleanly() {
        let empty = SceneBuilder::default();
        let bytes = empty.to_rm_bytes().unwrap();
        let parsed = rmscene::parse(&bytes).unwrap();
        assert!(parsed.line_items().next().is_none());

        let mut bad_empty = SceneBuilder::new();
        let mut layer = InkLayer::new("Bad");
        layer.push_stroke(SynthesizedStroke {
            line: rmscene::Line::default(),
            extra_value_data: Vec::new(),
        });
        bad_empty.add_layer(layer);
        assert!(bad_empty.build_scene().is_err());

        let mut bad_nan = SceneBuilder::new();
        let mut layer2 = InkLayer::new("NaN");
        layer2.push_stroke(SynthesizedStroke {
            line: rmscene::Line {
                points: vec![rmscene::Point {
                    x: f32::NAN,
                    y: 0.0,
                    ..rmscene::Point::default()
                }],
                ..rmscene::Line::default()
            },
            extra_value_data: Vec::new(),
        });
        bad_nan.add_layer(layer2);
        assert!(bad_nan.build_scene().is_err());
    }
}
