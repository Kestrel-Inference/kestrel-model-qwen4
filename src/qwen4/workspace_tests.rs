use super::{METADATA_ALIGN, METADATA_WORD_SIZE, MetadataLayout, pack_forward_metadata};
use crate::qwen4::model::Qwen4ForwardInput;

fn native_u32_bytes(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn native_i32_bytes(values: &[i32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn section_bytes(scratch: &[u8], offset: u64, words: usize) -> &[u8] {
    let start = usize::try_from(offset).expect("offset fits usize");
    let end = start + words * METADATA_WORD_SIZE;
    &scratch[start..end]
}

#[test]
fn metadata_layout_aligns_sections_from_capacities() {
    let layout = MetadataLayout::new(5, 2, 3).expect("layout");
    assert_eq!(layout.token_ids_offset, 0);
    assert_eq!(layout.positions_offset, METADATA_ALIGN);
    assert_eq!(layout.slot_mapping_offset, 2 * METADATA_ALIGN);
    assert_eq!(layout.seq_lens_offset, 3 * METADATA_ALIGN);
    assert_eq!(layout.query_lens_offset, 4 * METADATA_ALIGN);
    assert_eq!(layout.seq_slots_offset, 5 * METADATA_ALIGN);
    assert_eq!(layout.block_table_offset, 6 * METADATA_ALIGN);
    assert_eq!(layout.token_bytes, 5 * METADATA_WORD_SIZE as u64);
    assert_eq!(layout.seq_bytes, 2 * METADATA_WORD_SIZE as u64);
    assert_eq!(layout.block_table_bytes, 2 * 3 * METADATA_WORD_SIZE as u64);
    assert_eq!(layout.total_bytes, 7 * METADATA_ALIGN);
    for offset in [
        layout.token_ids_offset,
        layout.positions_offset,
        layout.slot_mapping_offset,
        layout.seq_lens_offset,
        layout.query_lens_offset,
        layout.seq_slots_offset,
        layout.block_table_offset,
    ] {
        assert_eq!(offset % METADATA_ALIGN, 0);
    }
}

#[test]
fn pack_forward_metadata_matches_native_word_bytes_and_reuses_scratch() {
    let layout = MetadataLayout::new(8, 3, 4).expect("layout");
    let token_ids = [1_u32, 2, 3];
    let positions = [4_u32, 5, 6];
    let slot_mapping = [-1_i32, 7, 8];
    let block_table = [0_i32, -1, 2, 3, 4, 5];
    let seq_lens = [3_u32, 3];
    let query_lens = [2_u32, 1];
    let seq_slots = [0_u32, 1];
    let input = Qwen4ForwardInput {
        token_ids: &token_ids,
        positions: &positions,
        slot_mapping: &slot_mapping,
        block_table: &block_table,
        max_blocks_per_seq: 2,
        seq_lens: &seq_lens,
        query_lens: &query_lens,
        seq_slots: &seq_slots,
    };
    let mut scratch = Vec::new();
    let used = pack_forward_metadata(&layout, &mut scratch, &input).expect("pack");
    let block_table_bytes = block_table.len() * METADATA_WORD_SIZE;
    assert_eq!(
        used,
        usize::try_from(layout.block_table_offset).expect("offset fits") + block_table_bytes
    );
    assert!(scratch.len() >= used);
    assert_eq!(
        section_bytes(&scratch, layout.token_ids_offset, token_ids.len()),
        native_u32_bytes(&token_ids)
    );
    assert_eq!(
        section_bytes(&scratch, layout.positions_offset, positions.len()),
        native_u32_bytes(&positions)
    );
    assert_eq!(
        section_bytes(&scratch, layout.slot_mapping_offset, slot_mapping.len()),
        native_i32_bytes(&slot_mapping)
    );
    assert_eq!(
        section_bytes(&scratch, layout.block_table_offset, block_table.len()),
        native_i32_bytes(&block_table)
    );
    assert_eq!(
        section_bytes(&scratch, layout.seq_lens_offset, seq_lens.len()),
        native_u32_bytes(&seq_lens)
    );
    assert_eq!(
        section_bytes(&scratch, layout.query_lens_offset, query_lens.len()),
        native_u32_bytes(&query_lens)
    );
    assert_eq!(
        section_bytes(&scratch, layout.seq_slots_offset, seq_slots.len()),
        native_u32_bytes(&seq_slots)
    );

    let capacity = scratch.capacity();
    let pointer = scratch.as_ptr();
    let smaller = Qwen4ForwardInput {
        token_ids: &token_ids[..1],
        positions: &positions[..1],
        slot_mapping: &slot_mapping[..1],
        block_table: &block_table[..1],
        max_blocks_per_seq: 1,
        seq_lens: &seq_lens[..1],
        query_lens: &query_lens[..1],
        seq_slots: &seq_slots[..1],
    };
    let smaller_used = pack_forward_metadata(&layout, &mut scratch, &smaller).expect("pack");
    assert!(smaller_used < used);
    assert_eq!(scratch.capacity(), capacity);
    assert_eq!(scratch.as_ptr(), pointer);
}

#[test]
fn pack_forward_metadata_rejects_capacity_overflow() {
    let layout = MetadataLayout::new(2, 2, 2).expect("layout");
    let tokens = [1_u32, 2, 3];
    let input = Qwen4ForwardInput {
        token_ids: &tokens,
        positions: &tokens,
        slot_mapping: &[],
        block_table: &[],
        max_blocks_per_seq: 1,
        seq_lens: &[],
        query_lens: &[],
        seq_slots: &[],
    };
    let mut scratch = Vec::new();
    assert!(pack_forward_metadata(&layout, &mut scratch, &input).is_err());
}
