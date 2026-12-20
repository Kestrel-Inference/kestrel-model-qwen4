// SPDX-License-Identifier: Apache-2.0

use super::super::install::LayerResident;

#[test]
fn layer_resident_tracks_full_and_eviction() {
    let mut layer = LayerResident::new(3);
    assert_eq!(layer.count(), 0);
    assert!(!layer.is_full(3));
    for expert in 0..3 {
        layer.mark_installed(expert);
    }
    assert_eq!(layer.count(), 3);
    assert!(!layer.is_full(3), "slots must be uploaded before fast path");
    layer.mark_slots_ready();
    assert!(layer.is_full(3));
    layer.mark_installed(1);
    assert_eq!(layer.count(), 3, "reinstall is idempotent");

    layer.mark_evicted(1);
    assert_eq!(layer.count(), 2);
    assert!(!layer.is_full(3));
    layer.mark_evicted(1);
    assert_eq!(layer.count(), 2, "stale eviction is ignored");
    layer.mark_evicted(99);
    assert_eq!(layer.count(), 2);

    layer.mark_installed(1);
    assert_eq!(layer.count(), 3);
    assert!(!layer.is_full(3), "eviction invalidated cached slots");
    layer.mark_slots_ready();
    assert!(layer.is_full(3));
}
