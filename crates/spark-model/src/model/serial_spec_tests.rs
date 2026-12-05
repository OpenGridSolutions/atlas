// SPDX-License-Identifier: AGPL-3.0-only

//! Pairing of rows with the draft carry (`serial_spec::pair_plan`).

use super::serial_spec::pair_plan;

#[test]
fn rows_pair_with_the_carry_when_it_is_the_row_before() {
    // Decode step at 10 after row 9: one pair (row 9's streams, token 10)
    // at position 9.
    assert_eq!(pair_plan(10, 1, Some(9)), (0, 1, 9));
    // Verify rows 10..14 after row 9: four pairs from position 9.
    assert_eq!(pair_plan(10, 4, Some(9)), (0, 4, 9));
}

#[test]
fn the_first_row_is_left_out_without_its_predecessor() {
    // Prompt start: nothing before row 0.
    assert_eq!(pair_plan(0, 512, None), (1, 511, 0));
    // A gap (the carry is older): rows pair among themselves only.
    assert_eq!(pair_plan(20, 3, Some(17)), (1, 2, 20));
    // A single row without its predecessor makes no pair.
    assert_eq!(pair_plan(0, 1, None), (1, 0, 0));
}
