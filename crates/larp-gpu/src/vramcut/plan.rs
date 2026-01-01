//! womm vram-cut: the decisions of
//! `crate::vramcut`, plain data only, so the tests run natively:
//! `rustc --edition 2024 --test plan.rs`.

use std::collections::BTreeMap;

/// Whether a switch's value leaves it on: unset, or anything but `0` /
/// `off` (trimmed), as `crate::perf_flags`.
pub(crate) fn switch_on(value: Option<&str>) -> bool {
    value.map(str::trim).is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

/// Empty heaps each of the streamed textures' pools keeps with the use at
/// the budget's edge (`LARP_SPARES_EDGE`): none. The ones past it still go
/// only after `crate::texheap`'s 30-s age, so a late read of a texture
/// just gone still finds its heap.
pub(crate) const SPARES_EDGE: usize = 0;

/// How many empty heaps each streamed textures' pool keeps: `room` with
/// the use at or under the target, [`SPARES_EDGE`] with the switch on and
/// the use at the budget's edge (`at_edge`), else `tight`.
pub(crate) fn spares(under_target: bool, at_edge: bool, edge_on: bool, room: usize, tight: usize) -> usize {
    if under_target {
        room
    } else if edge_on && at_edge {
        SPARES_EDGE
    } else {
        tight
    }
}

/// How long a large geometry buffer stays empty before it may go back
/// (`LARP_GEOMETRY_GIVE_BACK`): twice the texture heaps' 30 s, as the
/// buffer is four of their heaps and made zeroed.
pub(crate) const GIVE_BACK_AGE_MS: u64 = 60_000;

/// The large geometry buffers to give back now, highest slot first: those
/// empty (`empty_since`, ms) for at least `age` at `now`, only with the use
/// over the target, and never the last large buffer (the lowest one stays:
/// pieces are placed first fit, so it is the one the next piece takes).
/// `large`: every large buffer, by slot, with when it emptied (`None`: it
/// holds a piece).
pub(crate) fn give_back(large: &[(u32, Option<u64>)], now: u64, age: u64, over_target: bool) -> Vec<u32> {
    if !over_target {
        return Vec::new();
    }
    let mut slots: Vec<u32> = large
        .iter()
        .filter(|(_, since)| since.is_some_and(|t| now.saturating_sub(t) >= age))
        .map(|&(slot, _)| slot)
        .collect();
    slots.sort_unstable_by(|a, b| b.cmp(a));
    if slots.len() == large.len() {
        // All of them: the lowest stays.
        slots.pop();
    }
    slots
}

/// Whether an opt-in switch's value turns it on: set, and neither empty,
/// `0` nor `off` (trimmed).
pub(crate) fn opt_in(value: Option<&str>) -> bool {
    value.map(str::trim).is_some_and(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("off"))
}

/// womm geo-pack (`LARP_GEOMETRY_PACK`): the
/// order in which the large geometry buffers are tried for a new piece.
/// Those holding a piece come first, the fullest (fewest free units) first,
/// so the emptiest is the last to get a new piece and drains as its pieces
/// end; the empty ones come last, lowest slot first. Ties go to the lower
/// slot. `large`: every large buffer, by slot, with its free units; `all`:
/// the units of an empty one.
pub(crate) fn pack_order(large: &[(u32, u64)], all: u64) -> Vec<u32> {
    let mut order: Vec<(bool, u64, u32)> = large.iter().map(|&(slot, free)| (free >= all, free, slot)).collect();
    order.sort_unstable();
    order.into_iter().map(|(_, _, slot)| slot).collect()
}

/// womm geo-pack: the first unit of the smallest free run of a buffer
/// (`free`: first unit -> units, apart) that holds `n` units; the lowest of
/// equal runs. An exact fit ends the look.
pub(crate) fn best_run(free: &BTreeMap<u32, u32>, n: u32) -> Option<u32> {
    let mut best: Option<(u32, u32)> = None;
    for (&first, &len) in free {
        if len < n || best.is_some_and(|(_, b)| len >= b) {
            continue;
        }
        best = Some((first, len));
        if len == n {
            break;
        }
    }
    best.map(|(first, _)| first)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_are_on_unless_zero_or_off() {
        assert!(switch_on(None));
        assert!(switch_on(Some("1")));
        assert!(switch_on(Some("yes")));
        assert!(!switch_on(Some("0")));
        assert!(!switch_on(Some(" 0 ")));
        assert!(!switch_on(Some("OFF")));
    }

    #[test]
    fn spares_go_to_none_only_at_the_edge_with_the_switch() {
        assert_eq!(spares(true, false, true, 64, 2), 64);
        // Under the target the edge cannot be (the margin is ~850 MB), but
        // under the target wins anyway.
        assert_eq!(spares(true, true, true, 64, 2), 64);
        assert_eq!(spares(false, false, true, 64, 2), 2);
        assert_eq!(spares(false, true, true, 64, 2), SPARES_EDGE);
        assert_eq!(spares(false, true, false, 64, 2), 2);
    }

    #[test]
    fn nothing_goes_back_under_the_target_or_before_its_age() {
        let large = [(0, Some(0)), (1, Some(0)), (2, None)];
        assert!(give_back(&large, 1_000_000, GIVE_BACK_AGE_MS, false).is_empty());
        let young = [(0, None), (1, Some(10_000))];
        assert!(give_back(&young, 10_000 + GIVE_BACK_AGE_MS - 1, GIVE_BACK_AGE_MS, true).is_empty());
        assert_eq!(give_back(&young, 10_000 + GIVE_BACK_AGE_MS, GIVE_BACK_AGE_MS, true), vec![1]);
    }

    #[test]
    fn held_buffers_stay_and_the_highest_empty_go_first() {
        let large = [(0, None), (1, Some(0)), (3, None), (5, Some(5)), (6, Some(100_000))];
        assert_eq!(give_back(&large, 100_000, GIVE_BACK_AGE_MS, true), vec![5, 1]);
    }

    #[test]
    fn the_last_large_buffer_stays_even_when_empty() {
        assert!(give_back(&[(4, Some(0))], u64::MAX, GIVE_BACK_AGE_MS, true).is_empty());
        let all = [(0, Some(0)), (2, Some(0)), (3, Some(0))];
        assert_eq!(give_back(&all, 1 << 40, GIVE_BACK_AGE_MS, true), vec![3, 2]);
        assert!(give_back(&[], 1 << 40, GIVE_BACK_AGE_MS, true).is_empty());
    }

    #[test]
    fn opt_in_is_off_unless_set() {
        assert!(!opt_in(None));
        assert!(!opt_in(Some("")));
        assert!(!opt_in(Some(" 0")));
        assert!(!opt_in(Some("Off")));
        assert!(opt_in(Some("1")));
        assert!(opt_in(Some("on")));
    }

    #[test]
    fn pack_tries_the_fullest_first_and_the_empty_last() {
        let all = 1000;
        let large = [(0, 1000), (1, 300), (2, 900), (3, 300), (5, 1000), (6, 10)];
        assert_eq!(pack_order(&large, all), vec![6, 1, 3, 2, 0, 5]);
        assert!(pack_order(&[], all).is_empty());
    }

    #[test]
    fn best_run_takes_the_smallest_that_fits_lowest_first() {
        let free = BTreeMap::from([(0, 50), (100, 8), (200, 20), (300, 8), (400, 6)]);
        assert_eq!(best_run(&free, 7), Some(100));
        assert_eq!(best_run(&free, 8), Some(100));
        assert_eq!(best_run(&free, 9), Some(200));
        assert_eq!(best_run(&free, 21), Some(0));
        assert_eq!(best_run(&free, 51), None);
        assert_eq!(best_run(&BTreeMap::new(), 1), None);
        let exact_later = BTreeMap::from([(0, 9), (50, 6), (90, 6)]);
        assert_eq!(best_run(&exact_later, 6), Some(50));
    }
}
