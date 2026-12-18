//! Per-layer `.rm` extraction, CRDT-preserving layer patching, and multi-layer scene merging.

use crate::brush::SynthesizedStroke;
use crate::emitter::{DEFAULT_AUTHOR_UUID, END_MARKER, InkLayer, ROOT_GROUP_ID, SceneBuilder};
use crate::{Error, Result};
use rmscene::{
    Author, Block, BlockData, BlockInfo, CrdtId, Group, GroupItem, Item, LineItem, LwwValue, Scene,
    SceneTree,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Policy for handling layers with matching names when merging multiple `.rm` scenes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MergeStrategy {
    /// Always append incoming layers in order, even when names collide.
    #[default]
    Append,
    /// Replace any existing layer with the same name; append layers with new names.
    ReplaceMatching,
    /// Append incoming strokes onto existing layers with the same name; append new names.
    MergeMatching,
}

/// Extracts ordered [`InkLayer`]s from a parsed v6 [`rmscene::Scene`].
pub fn extract_layers(scene: &Scene) -> Result<Vec<InkLayer>> {
    let mut nodes: HashMap<CrdtId, &Group> = HashMap::new();
    let mut root_group_items: Vec<&GroupItem> = Vec::new();
    let mut lines_by_parent: HashMap<CrdtId, Vec<&LineItem>> = HashMap::new();

    for block in &scene.blocks {
        match &block.data {
            BlockData::Node(group) => {
                nodes.insert(group.node_id, group.as_ref());
            }
            BlockData::Group(group_item) if group_item.parent_id == ROOT_GROUP_ID => {
                root_group_items.push(group_item);
            }
            BlockData::Line(line_item) => {
                lines_by_parent
                    .entry(line_item.parent_id)
                    .or_default()
                    .push(line_item);
            }
            _ => {}
        }
    }

    let ordered_groups = order_crdt_items(&root_group_items, |g| (g.item.item_id, g.item.left_id));
    let mut layers = Vec::new();

    for group_item in ordered_groups {
        if group_item.item.deleted_length > 0 {
            continue;
        }
        let Some(node_id) = group_item.item.value else {
            continue;
        };
        let (name, visible) = match nodes.get(&node_id) {
            Some(group) => (group.label.value.clone(), group.visible.value),
            None => (String::new(), true),
        };
        let mut strokes = Vec::new();
        if let Some(raw_lines) = lines_by_parent.get(&node_id) {
            let ordered_lines = order_crdt_items(raw_lines, |l| (l.item.item_id, l.item.left_id));
            for line_item in ordered_lines {
                if line_item.item.deleted_length > 0 {
                    continue;
                }
                if let Some(line) = &line_item.item.value {
                    strokes.push(SynthesizedStroke {
                        line: line.clone(),
                        extra_value_data: line_item.extra_value_data.clone(),
                    });
                }
            }
        }
        layers.push(InkLayer {
            name,
            visible,
            strokes,
        });
    }

    Ok(layers)
}

/// Parses raw v6 `.rm` bytes and extracts ordered [`InkLayer`]s.
pub fn extract_layers_from_rm(rm_bytes: &[u8]) -> Result<Vec<InkLayer>> {
    if rm_bytes.is_empty() {
        return Ok(Vec::new());
    }
    let scene = rmscene::parse(rm_bytes)?;
    extract_layers(&scene)
}

/// Replaces a named layer inside `scene` while preserving all sibling layers, metadata,
/// and unknown blocks verbatim. If no active layer with `layer.name` exists, appends it as a new layer.
pub fn patch_scene_layer(scene: &Scene, layer: InkLayer) -> Result<Scene> {
    validate_layer_strokes(&layer)?;

    if scene.blocks.is_empty() {
        let mut builder = SceneBuilder::new();
        builder.add_layer(layer);
        return builder.build_scene();
    }

    let mut patched = scene.clone();
    let mut ids = PatchIdAllocator::from_scene(&mut patched)?;

    if let Some(target_node_id) = find_active_layer_node_id(&patched, &layer.name) {
        replace_layer_in_place(&mut patched, target_node_id, &layer, &mut ids);
    } else {
        append_layer_in_place(&mut patched, &layer, &mut ids);
    }

    Ok(patched)
}

/// Parses `rm_bytes`, patches or appends `layer` by name while preserving sibling layers,
/// and re-encodes valid v6 `.rm` bytes.
pub fn patch_rm_layer(rm_bytes: &[u8], layer: InkLayer) -> Result<Vec<u8>> {
    let scene = if rm_bytes.is_empty() {
        Scene::default()
    } else {
        rmscene::parse(rm_bytes)?
    };
    let patched = patch_scene_layer(&scene, layer)?;
    Ok(patched.to_bytes()?)
}

/// Merges multiple parsed v6 [`rmscene::Scene`]s by appending layers in order (`MergeStrategy::Append`).
pub fn merge_scenes(scenes: &[Scene]) -> Result<Scene> {
    merge_scenes_with_strategy(scenes, MergeStrategy::Append)
}

/// Merges multiple parsed v6 [`rmscene::Scene`]s using the requested [`MergeStrategy`].
pub fn merge_scenes_with_strategy(scenes: &[Scene], strategy: MergeStrategy) -> Result<Scene> {
    let mut iter = scenes.iter().filter(|s| !s.blocks.is_empty());
    let Some(first) = iter.next() else {
        return SceneBuilder::new().build_scene();
    };

    let mut merged = first.clone();
    let mut ids = PatchIdAllocator::from_scene(&mut merged)?;

    for incoming_scene in iter {
        let incoming_layers = extract_layers(incoming_scene)?;
        for layer in incoming_layers {
            validate_layer_strokes(&layer)?;
            match strategy {
                MergeStrategy::Append => {
                    append_layer_in_place(&mut merged, &layer, &mut ids);
                }
                MergeStrategy::ReplaceMatching => {
                    if let Some(target_node_id) = find_active_layer_node_id(&merged, &layer.name) {
                        replace_layer_in_place(&mut merged, target_node_id, &layer, &mut ids);
                    } else {
                        append_layer_in_place(&mut merged, &layer, &mut ids);
                    }
                }
                MergeStrategy::MergeMatching => {
                    if let Some(target_node_id) = find_active_layer_node_id(&merged, &layer.name) {
                        append_strokes_to_layer_in_place(
                            &mut merged,
                            target_node_id,
                            &layer.strokes,
                            &mut ids,
                        );
                    } else {
                        append_layer_in_place(&mut merged, &layer, &mut ids);
                    }
                }
            }
        }
    }

    Ok(merged)
}

/// Merges multiple raw v6 `.rm` byte buffers by appending layers in order (`MergeStrategy::Append`).
pub fn merge_rm_bytes(scenes: &[&[u8]]) -> Result<Vec<u8>> {
    merge_rm_bytes_with_strategy(scenes, MergeStrategy::Append)
}

/// Merges multiple raw v6 `.rm` byte buffers using the requested [`MergeStrategy`].
pub fn merge_rm_bytes_with_strategy(scenes: &[&[u8]], strategy: MergeStrategy) -> Result<Vec<u8>> {
    let mut parsed = Vec::with_capacity(scenes.len());
    for &bytes in scenes {
        if bytes.is_empty() {
            parsed.push(Scene::default());
        } else {
            parsed.push(rmscene::parse(bytes)?);
        }
    }
    let merged = merge_scenes_with_strategy(&parsed, strategy)?;
    Ok(merged.to_bytes()?)
}

fn validate_layer_strokes(layer: &InkLayer) -> Result<()> {
    for (idx, stroke) in layer.strokes.iter().enumerate() {
        if stroke.line.points.is_empty() {
            return Err(Error::InvalidParameter(format!(
                "layer '{}' stroke {idx} has no points",
                layer.name
            )));
        }
        if stroke
            .line
            .points
            .iter()
            .any(|p| !p.x.is_finite() || !p.y.is_finite())
        {
            return Err(Error::InvalidParameter(format!(
                "layer '{}' stroke {idx} contains non-finite coordinates",
                layer.name
            )));
        }
    }
    Ok(())
}

/// Orders CRDT sequence items using Replicated Growable Array (RGA) depth-first traversal.
fn order_crdt_items<T: Copy>(items: &[T], ids_of: impl Fn(T) -> (CrdtId, CrdtId)) -> Vec<T> {
    if items.len() <= 1 {
        return items.to_vec();
    }

    let mut present_ids: HashSet<CrdtId> = HashSet::with_capacity(items.len());
    let mut children: HashMap<CrdtId, Vec<(CrdtId, usize, T)>> = HashMap::new();

    for (order_idx, &item) in items.iter().enumerate() {
        let (item_id, left_id) = ids_of(item);
        present_ids.insert(item_id);
        children
            .entry(left_id)
            .or_default()
            .push((item_id, order_idx, item));
    }

    for list in children.values_mut() {
        // Standard RGA orders concurrent siblings by higher CrdtId first.
        list.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    }

    let mut visited: HashSet<CrdtId> = HashSet::with_capacity(items.len());
    let mut out = Vec::with_capacity(items.len());
    let mut stack: Vec<(CrdtId, T)> = Vec::new();

    if let Some(roots) = children.get(&END_MARKER) {
        for &(id, _, item) in roots.iter().rev() {
            stack.push((id, item));
        }
    }

    while let Some((id, item)) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        out.push(item);
        if let Some(kids) = children.get(&id) {
            for &(kid_id, _, kid_item) in kids.iter().rev() {
                if !visited.contains(&kid_id) {
                    stack.push((kid_id, kid_item));
                }
            }
        }
    }

    // Preserve any disconnected items deterministically in original block order.
    if out.len() < items.len() {
        for &item in items {
            let (id, _) = ids_of(item);
            if visited.insert(id) {
                out.push(item);
            }
        }
    }

    out
}

fn find_active_layer_node_id(scene: &Scene, layer_name: &str) -> Option<CrdtId> {
    let mut active_nodes: Vec<CrdtId> = Vec::new();
    let mut labels: HashMap<CrdtId, &str> = HashMap::new();

    let mut root_groups: Vec<&GroupItem> = Vec::new();
    for block in &scene.blocks {
        match &block.data {
            BlockData::Group(g) if g.parent_id == ROOT_GROUP_ID => root_groups.push(g),
            BlockData::Node(n) if n.node_id != ROOT_GROUP_ID => {
                labels.insert(n.node_id, n.label.value.as_str());
            }
            _ => {}
        }
    }

    for g in order_crdt_items(&root_groups, |g| (g.item.item_id, g.item.left_id)) {
        if g.item.deleted_length == 0
            && let Some(node_id) = g.item.value
        {
            active_nodes.push(node_id);
        }
    }

    active_nodes
        .into_iter()
        .find(|id| labels.get(id).copied() == Some(layer_name))
}

fn replace_layer_in_place(
    scene: &mut Scene,
    target_node_id: CrdtId,
    layer: &InkLayer,
    ids: &mut PatchIdAllocator,
) {
    // Strip existing strokes belonging only to target_node_id; preserve every other block verbatim.
    scene.blocks.retain(|b| {
        !matches!(
            &b.data,
            BlockData::Line(line_item) if line_item.parent_id == target_node_id
        )
    });

    // Update target layer's visibility on its Group node while preserving node_id & anchors.
    let mut node_block_idx = None;
    for (idx, block) in scene.blocks.iter_mut().enumerate() {
        if let BlockData::Node(group) = &mut block.data
            && group.node_id == target_node_id
        {
            group.visible = lww_bool(ids.next(), layer.visible);
            node_block_idx = Some(idx);
            break;
        }
    }

    let line_blocks = build_line_blocks(target_node_id, &layer.strokes, END_MARKER, ids);
    let insert_pos = node_block_idx
        .map(|i| i + 1)
        .unwrap_or_else(|| insertion_index_before_scene_info(&scene.blocks));
    scene.blocks.splice(insert_pos..insert_pos, line_blocks);
}

fn append_strokes_to_layer_in_place(
    scene: &mut Scene,
    target_node_id: CrdtId,
    strokes: &[SynthesizedStroke],
    ids: &mut PatchIdAllocator,
) {
    if strokes.is_empty() {
        return;
    }

    let mut existing_lines: Vec<&LineItem> = Vec::new();
    let mut last_line_block_idx = None;
    let mut node_block_idx = None;

    for (idx, block) in scene.blocks.iter().enumerate() {
        match &block.data {
            BlockData::Node(g) if g.node_id == target_node_id => {
                node_block_idx = Some(idx);
            }
            BlockData::Line(l) if l.parent_id == target_node_id => {
                existing_lines.push(l);
                last_line_block_idx = Some(idx);
            }
            _ => {}
        }
    }

    let ordered = order_crdt_items(&existing_lines, |l| (l.item.item_id, l.item.left_id));
    let tail_id = ordered.last().map(|l| l.item.item_id).unwrap_or(END_MARKER);

    let line_blocks = build_line_blocks(target_node_id, strokes, tail_id, ids);
    let insert_pos = last_line_block_idx
        .or(node_block_idx)
        .map(|i| i + 1)
        .unwrap_or_else(|| insertion_index_before_scene_info(&scene.blocks));
    scene.blocks.splice(insert_pos..insert_pos, line_blocks);
}

fn append_layer_in_place(scene: &mut Scene, layer: &InkLayer, ids: &mut PatchIdAllocator) {
    let has_root_node = scene
        .blocks
        .iter()
        .any(|b| matches!(&b.data, BlockData::Node(g) if g.node_id == ROOT_GROUP_ID));
    if !has_root_node {
        let pos = insertion_index_before_scene_info(&scene.blocks);
        scene.blocks.insert(
            pos,
            versioned_block(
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
            ),
        );
    }

    let root_groups: Vec<&GroupItem> = scene
        .blocks
        .iter()
        .filter_map(|b| match &b.data {
            BlockData::Group(g) if g.parent_id == ROOT_GROUP_ID => Some(g),
            _ => None,
        })
        .collect();
    let ordered_groups = order_crdt_items(&root_groups, |g| (g.item.item_id, g.item.left_id));
    let tail_group_item_id = ordered_groups
        .last()
        .map(|g| g.item.item_id)
        .unwrap_or(END_MARKER);

    let layer_node_id = ids.next();
    let group_item_id = ids.next();
    let label_ts = ids.next();
    let visible_ts = ids.next();

    let mut new_blocks = Vec::with_capacity(3 + layer.strokes.len());
    new_blocks.push(versioned_block(
        1,
        1,
        BlockData::Tree(SceneTree {
            tree_id: layer_node_id,
            node_id: END_MARKER,
            is_update: true,
            parent_id: ROOT_GROUP_ID,
            parent_extra_data: Vec::new(),
        }),
    ));
    new_blocks.push(versioned_block(
        1,
        1,
        BlockData::Group(GroupItem {
            parent_id: ROOT_GROUP_ID,
            item: Item {
                item_id: group_item_id,
                left_id: tail_group_item_id,
                right_id: END_MARKER,
                deleted_length: 0,
                value: Some(layer_node_id),
            },
            extra_value_data: Vec::new(),
        }),
    ));
    new_blocks.push(versioned_block(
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
    new_blocks.extend(build_line_blocks(
        layer_node_id,
        &layer.strokes,
        END_MARKER,
        ids,
    ));

    let insert_pos = insertion_index_before_scene_info(&scene.blocks);
    scene.blocks.splice(insert_pos..insert_pos, new_blocks);

    for block in &mut scene.blocks {
        if let BlockData::SceneInfo(info) = &mut block.data
            && info.current_layer.value == ROOT_GROUP_ID
        {
            info.current_layer = lww_id(ids.next(), layer_node_id);
        }
    }
}

fn insertion_index_before_scene_info(blocks: &[Block]) -> usize {
    blocks
        .iter()
        .rposition(|b| matches!(b.data, BlockData::SceneInfo(_)))
        .unwrap_or(blocks.len())
}

fn build_line_blocks(
    layer_node_id: CrdtId,
    strokes: &[SynthesizedStroke],
    initial_left_id: CrdtId,
    ids: &mut PatchIdAllocator,
) -> Vec<Block> {
    let mut out = Vec::with_capacity(strokes.len());
    let mut prev_line_item = initial_left_id;
    for stroke in strokes {
        let item_id = ids.next();
        let line_ts = ids.next();
        let mut line = stroke.line.clone();
        line.timestamp = line_ts;
        out.push(versioned_block(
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
    out
}

struct PatchIdAllocator {
    author: u8,
    counter: u64,
}

impl PatchIdAllocator {
    fn from_scene(scene: &mut Scene) -> Result<Self> {
        let mut max_per_author: HashMap<u8, u64> = HashMap::new();
        let mut used_authors: HashSet<u8> = HashSet::new();
        let mut existing_default_author: Option<u8> = None;
        let mut authors_block_idx: Option<usize> = None;

        let mut record_id = |id: CrdtId| {
            if id.part1 > 0 {
                let entry = max_per_author.entry(id.part1).or_insert(0);
                *entry = (*entry).max(id.part2);
            }
        };

        for (idx, block) in scene.blocks.iter().enumerate() {
            match &block.data {
                BlockData::Authors(authors) => {
                    authors_block_idx = Some(idx);
                    for a in authors {
                        if let Ok(id_u8) = u8::try_from(a.id) {
                            used_authors.insert(id_u8);
                            if a.uuid.as_slice() == DEFAULT_AUTHOR_UUID {
                                existing_default_author = Some(id_u8);
                            }
                        }
                    }
                }
                BlockData::Migration(m) => record_id(m.migration_id),
                BlockData::Tree(t) => {
                    record_id(t.tree_id);
                    record_id(t.node_id);
                    record_id(t.parent_id);
                }
                BlockData::Node(g) => {
                    record_id(g.node_id);
                    record_id(g.label.timestamp);
                    record_id(g.visible.timestamp);
                    if let Some(a) = &g.anchor_id {
                        record_id(a.timestamp);
                        record_id(a.value);
                    }
                    if let Some(a) = &g.anchor_type {
                        record_id(a.timestamp);
                    }
                    if let Some(a) = &g.anchor_threshold {
                        record_id(a.timestamp);
                    }
                    if let Some(a) = &g.anchor_origin_x {
                        record_id(a.timestamp);
                    }
                }
                BlockData::Group(g) => {
                    record_id(g.parent_id);
                    record_id(g.item.item_id);
                    record_id(g.item.left_id);
                    record_id(g.item.right_id);
                    if let Some(v) = g.item.value {
                        record_id(v);
                    }
                }
                BlockData::Line(l) => {
                    record_id(l.parent_id);
                    record_id(l.item.item_id);
                    record_id(l.item.left_id);
                    record_id(l.item.right_id);
                    if let Some(line) = &l.item.value {
                        record_id(line.timestamp);
                        if let Some(mv) = line.move_id {
                            record_id(mv);
                        }
                    }
                }
                BlockData::SceneInfo(s) => {
                    record_id(s.current_layer.timestamp);
                    record_id(s.current_layer.value);
                    record_id(s.background_visible.timestamp);
                    record_id(s.root_document_visible.timestamp);
                }
                BlockData::Page(_) | BlockData::Unknown { .. } => {}
            }
        }
        used_authors.extend(max_per_author.keys().copied());

        let author = if let Some(existing) = existing_default_author {
            existing
        } else {
            let fresh = (1u8..=u8::MAX)
                .find(|candidate| !used_authors.contains(candidate))
                .ok_or_else(|| {
                    Error::InvalidParameter("scene has exhausted all 255 CRDT author slots".into())
                })?;
            let new_author = Author {
                id: u16::from(fresh),
                uuid: DEFAULT_AUTHOR_UUID.to_vec(),
                extra_data: Vec::new(),
            };
            if let Some(idx) = authors_block_idx {
                if let BlockData::Authors(authors) = &mut scene.blocks[idx].data {
                    authors.push(new_author);
                }
            } else {
                scene.blocks.insert(
                    0,
                    versioned_block(1, 1, BlockData::Authors(vec![new_author])),
                );
            }
            fresh
        };

        let counter = max_per_author.get(&author).copied().unwrap_or(0);
        Ok(Self { author, counter })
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
    use crate::palette::{InkColor, NamedColor, Rgba};

    fn make_stroke(tool: BrushTool, color: InkColor, y: f32) -> SynthesizedStroke {
        BrushConfig::preset(tool)
            .color(color)
            .synthesize_polyline(
                CanvasProfile::PaperPro,
                &[Vec2::new(-100.0, y), Vec2::new(100.0, y)],
                0,
            )
            .unwrap()
    }

    #[test]
    fn patch_replaces_target_layer_and_preserves_sibling_blocks_verbatim() {
        let mut builder = SceneBuilder::new().with_author_uuid([0xBB; 16]);
        let mut bg = InkLayer::new("Background");
        bg.push_stroke(make_stroke(
            BrushTool::Shader,
            InkColor::Rgba(Rgba::new(40, 160, 220, 80)),
            200.0,
        ));
        let mut sketch = InkLayer::new("Sketch");
        sketch.push_stroke(make_stroke(
            BrushTool::Pencil,
            InkColor::Named(NamedColor::Black),
            300.0,
        ));
        let mut notes = InkLayer::new("Notes");
        notes.push_stroke(make_stroke(
            BrushTool::Fineliner,
            InkColor::Named(NamedColor::Blue),
            400.0,
        ));
        builder.add_layer(bg);
        builder.add_layer(sketch);
        builder.add_layer(notes);

        let orig_bytes = builder.to_rm_bytes().unwrap();
        let orig_scene = rmscene::parse(&orig_bytes).unwrap();
        let orig_bg_lines: Vec<LineItem> = orig_scene
            .line_items()
            .filter(|l| l.item.value.as_ref().unwrap().tool == BrushTool::Shader.pen_tool())
            .cloned()
            .collect();
        let orig_notes_lines: Vec<LineItem> = orig_scene
            .line_items()
            .filter(|l| l.item.value.as_ref().unwrap().tool == BrushTool::Fineliner.pen_tool())
            .cloned()
            .collect();

        // Replace Sketch with two new Calligraphy strokes and toggle visibility to false.
        let mut new_sketch = InkLayer::new("Sketch").visible(false);
        new_sketch.push_stroke(make_stroke(
            BrushTool::Calligraphy,
            InkColor::Named(NamedColor::Red),
            320.0,
        ));
        new_sketch.push_stroke(make_stroke(
            BrushTool::Calligraphy,
            InkColor::Named(NamedColor::Red),
            360.0,
        ));

        let patched_bytes = patch_rm_layer(&orig_bytes, new_sketch).unwrap();
        let parsed = rmscene::parse(&patched_bytes).unwrap();
        assert_eq!(parsed.to_bytes().unwrap(), patched_bytes);

        let layers = extract_layers(&parsed).unwrap();
        assert_eq!(layers.len(), 3);
        assert_eq!(layers[0].name, "Background");
        assert!(layers[0].visible);
        assert_eq!(layers[0].strokes.len(), 1);
        assert_eq!(layers[1].name, "Sketch");
        assert!(!layers[1].visible);
        assert_eq!(layers[1].strokes.len(), 2);
        assert_eq!(layers[2].name, "Notes");
        assert!(layers[2].visible);
        assert_eq!(layers[2].strokes.len(), 1);

        // Verify sibling layer LineItems survived with identical CRDT IDs and payloads.
        let new_bg_lines: Vec<LineItem> = parsed
            .line_items()
            .filter(|l| l.item.value.as_ref().unwrap().tool == BrushTool::Shader.pen_tool())
            .cloned()
            .collect();
        let new_notes_lines: Vec<LineItem> = parsed
            .line_items()
            .filter(|l| l.item.value.as_ref().unwrap().tool == BrushTool::Fineliner.pen_tool())
            .cloned()
            .collect();
        assert_eq!(orig_bg_lines, new_bg_lines);
        assert_eq!(orig_notes_lines, new_notes_lines);

        // Appending a brand-new layer adds a 4th layer cleanly.
        let mut overlay = InkLayer::new("Overlay");
        overlay.push_stroke(make_stroke(
            BrushTool::Marker,
            InkColor::Named(NamedColor::Green),
            500.0,
        ));
        let appended_bytes = patch_rm_layer(&patched_bytes, overlay).unwrap();
        let appended_layers = extract_layers_from_rm(&appended_bytes).unwrap();
        assert_eq!(appended_layers.len(), 4);
        assert_eq!(appended_layers[3].name, "Overlay");
        assert_eq!(appended_layers[3].strokes.len(), 1);
    }

    #[test]
    fn merge_scenes_supports_append_replace_and_merge_matching_strategies() {
        let mut b1 = SceneBuilder::new();
        let mut l1 = InkLayer::new("Base");
        l1.push_stroke(make_stroke(
            BrushTool::Fineliner,
            InkColor::Named(NamedColor::Black),
            100.0,
        ));
        b1.add_layer(l1);
        let bytes1 = b1.to_rm_bytes().unwrap();

        let mut b2 = SceneBuilder::new();
        let mut l2_same = InkLayer::new("Base");
        l2_same.push_stroke(make_stroke(
            BrushTool::Pencil,
            InkColor::Named(NamedColor::Gray),
            150.0,
        ));
        let mut l2_new = InkLayer::new("Accent");
        l2_new.push_stroke(make_stroke(
            BrushTool::Calligraphy,
            InkColor::Named(NamedColor::Red),
            250.0,
        ));
        b2.add_layer(l2_same);
        b2.add_layer(l2_new);
        let bytes2 = b2.to_rm_bytes().unwrap();

        let appended = merge_rm_bytes(&[&bytes1, &bytes2]).unwrap();
        let appended_layers = extract_layers_from_rm(&appended).unwrap();
        assert_eq!(appended_layers.len(), 3);
        assert_eq!(
            appended_layers
                .iter()
                .map(|l| l.name.as_str())
                .collect::<Vec<_>>(),
            vec!["Base", "Base", "Accent"]
        );

        let replaced =
            merge_rm_bytes_with_strategy(&[&bytes1, &bytes2], MergeStrategy::ReplaceMatching)
                .unwrap();
        let replaced_layers = extract_layers_from_rm(&replaced).unwrap();
        assert_eq!(replaced_layers.len(), 2);
        assert_eq!(replaced_layers[0].strokes.len(), 1);
        assert_eq!(
            replaced_layers[0].strokes[0].line.tool,
            BrushTool::Pencil.pen_tool()
        );

        let combined =
            merge_rm_bytes_with_strategy(&[&bytes1, &bytes2], MergeStrategy::MergeMatching)
                .unwrap();
        let combined_layers = extract_layers_from_rm(&combined).unwrap();
        assert_eq!(combined_layers.len(), 2);
        assert_eq!(combined_layers[0].name, "Base");
        assert_eq!(combined_layers[0].strokes.len(), 2);
        assert_eq!(combined_layers[1].name, "Accent");
        assert_eq!(combined_layers[1].strokes.len(), 1);

        let svg = rmscene::render_rm_to_svg(&combined, &rmscene::SvgOptions::default()).unwrap();
        assert!(svg.contains("<polyline"));
    }
}
