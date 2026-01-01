//! womm tex (`LARP_TEX_COMPACT`): the
//! decisions of `crate::texcompact`, plain data only, so the tests run
//! natively: `rustc --edition 2024 --test plan.rs`.
//!
//! Ported from vodka 0.7.2 (`mips.rs` `sparse_heaps`, `compaction_pressure`,
//! `mips/maintenance.rs` `Refusals` and `place`, `texheap.rs`
//! `compaction_wanted`, the shim's `larp_d3d12ma_sparse` and
//! `larp_d3d12ma_sparse_page`; LarpCity PR #5691, Arkenoz #1008,
//! JamesCicada #1675, hodenbaer #1580, HailLucifer666 #1678). Vodka counts
//! frames; a look here is one pass of our thread (`crate::texcompact`
//! `INTERVAL`), so its retry windows are counted in looks.

use std::collections::HashMap;

/// What a heap holds at most to be sparse, in thousandths of its size.
pub(crate) const SPARSE_MILLI: u64 = 500;
/// [`wanted`]'s free space, in heaps.
pub(crate) const SLACK_BLOCKS: u64 = 3;
/// The most bytes and textures moved at one look.
pub(crate) const MOST_BYTES: u64 = 32 << 20;
pub(crate) const MOST_TEXTURES: usize = 48;
/// Moves refused in a look before it ends.
pub(crate) const MOST_REFUSED: u32 = 4;
/// Sparse heaps looked at in a look (a page of them).
pub(crate) const PAGE: usize = 64;
/// How far under the target the looks start (vodka #1008).
const UNDER_TARGET: u64 = 256 << 20;

/// One heap of the movable pools, as the allocator counts it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeapUse {
    /// The heap, as a number.
    pub(crate) heap: u64,
    /// The bytes of the pieces in it.
    pub(crate) used: u64,
    /// Its pool (0: textures that are no targets, 2: those on 4 KiB; 1,
    /// the targets', is never listed and never moves).
    pub(crate) pool: u8,
}

/// The use from which the looks go on: within 256 MiB of the target, or
/// past four fifths of the budget, whichever is lower (vodka's
/// `compaction_threshold_for` with no upscaler room).
pub(crate) fn threshold(budget: u64, target: u64) -> u64 {
    target.saturating_sub(UNDER_TARGET).min(budget / 10 * 8)
}

/// Whether a look goes on with the card's use `used`: `Some(over the
/// target)` past [`threshold`], else `None`. No budget, no look.
pub(crate) fn pressure(used: u64, budget: u64, target: u64) -> Option<bool> {
    (budget != 0 && used > threshold(budget, target)).then_some(used > target)
}

/// Whether the movable pools' free space is worth moving textures for:
/// `heaps` bytes of heaps, `taken` of them in pieces. Past
/// [`SLACK_BLOCKS`] heaps' worth and a quarter of the heaps; past the
/// target (`over`), the slack alone decides.
pub(crate) fn wanted(heaps: u64, taken: u64, block: u64, over: bool) -> bool {
    let free = heaps.saturating_sub(taken);
    block != 0 && free >= block.saturating_mul(SLACK_BLOCKS) && (over || free.saturating_mul(4) >= heaps)
}

/// Which page of `count` sparse heaps, `cap` a page, look `scan` takes.
/// The last page can be short; it is a page of its own so that a blocked
/// prefix cannot take every look.
pub(crate) fn page_of(scan: u64, count: usize, cap: usize) -> usize {
    if cap == 0 || count <= cap {
        return 0;
    }
    (scan % (1 + (count as u64 - 1) / cap as u64)) as usize
}

/// A look's sparse heaps.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Sparse {
    /// The page's sparse heaps, those that hold least first.
    pub(crate) ids: Vec<u64>,
    /// Each one's pool's revision, by rank in `ids`.
    pub(crate) revisions: Vec<u64>,
    pub(crate) page: usize,
    /// The free space of the fuller heaps of the pools that have both a
    /// sparse heap and such room; and those pools' heaps and pieces.
    pub(crate) free: u64,
    pub(crate) pooled: u64,
    pub(crate) taken: u64,
}

/// The sparse heaps of `heaps` (each of `block` bytes): those that hold at
/// most `most_milli` thousandths, that hold least first, in a pool where a
/// fuller heap has room; the page of them for look `scan`, `cap` a page.
/// Empty heaps (kept spares) neither give nor take: they are left out.
pub(crate) fn sparse(heaps: &[HeapUse], block: u64, revisions: [u64; 3], most_milli: u64, cap: usize, scan: u64) -> Sparse {
    #[derive(Clone, Copy, Default)]
    struct Pool {
        pooled: u64,
        taken: u64,
        elsewhere: u64,
        sparse: bool,
    }
    let movable = |p: &Pool| p.sparse && p.elsewhere != 0;
    let mut pools = [Pool::default(); 3];
    let mut found: Vec<HeapUse> = Vec::new();
    for h in heaps {
        if h.pool == 1 || h.used == 0 {
            continue;
        }
        let Some(pool) = pools.get_mut(h.pool as usize) else { continue };
        let used = h.used.min(block);
        pool.pooled += block;
        pool.taken += used;
        if used.saturating_mul(1000) <= block.saturating_mul(most_milli) {
            found.push(*h);
            pool.sparse = true;
        } else {
            pool.elsewhere += block - used;
        }
    }
    found.sort_by_key(|h| (h.used, h.heap));
    let mut out = Sparse::default();
    for p in pools.iter().filter(|p| movable(p)) {
        out.free += p.elsewhere;
        out.pooled += p.pooled;
        out.taken += p.taken;
    }
    found.retain(|h| movable(&pools[h.pool as usize]));
    out.page = page_of(scan, found.len(), cap);
    for h in found.iter().skip(out.page * cap).take(cap) {
        out.ids.push(h.heap);
        out.revisions.push(revisions.get(h.pool as usize).copied().unwrap_or(0));
    }
    out
}

/// Why a move was refused, from the shim's code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// No room in the pool's heaps.
    NoFit,
    /// Room only in a heap that holds no more than the one it leaves.
    NotFuller,
    /// The driver, or anything else: never remembered.
    Driver,
}

impl Refusal {
    pub(crate) fn from_code(code: u32) -> Refusal {
        match code {
            1 => Refusal::NoFit,
            2 => Refusal::NotFuller,
            _ => Refusal::Driver,
        }
    }

    /// Looks before the same texture is tried again with no change in its
    /// pool.
    fn retry_after(self) -> u64 {
        match self {
            Refusal::NoFit => 16,
            Refusal::NotFuller => 8,
            Refusal::Driver => 0,
        }
    }
}

/// What changes the refusals' worth: a new pressure tries everything again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Pressure {
    pub(crate) over_target: bool,
    pub(crate) at_budget: bool,
}

/// A texture that may be moved: its sparse heap's rank in [`Sparse::ids`],
/// that heap, its identity (no GPU resource) and its bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Candidate {
    pub(crate) rank: usize,
    pub(crate) heap: u64,
    pub(crate) id: usize,
    pub(crate) bytes: u64,
}

/// A try's outcome but a refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Attempt {
    /// Not tried (no longer movable, or the look's time is up for it).
    Skip,
    /// Placed: its bytes.
    Placed(u64),
    /// The look ends here.
    Stop,
}

enum Step {
    Skip,
    Stop,
    Refused,
    Placed(u64),
}

/// Refusals remembered across looks (vodka 0.7.2, #1678 and #1580): a
/// texture refused is skipped for a while without holding up the others,
/// and the next look goes on after the one where the last stopped.
#[derive(Default)]
pub(crate) struct Refusals {
    pressure: Pressure,
    /// (heap, identity) -> (its pool's revision then, the look from which it
    /// is tried again).
    seen: HashMap<(u64, usize), (u64, u64)>,
    /// By page: the texture after which the next look goes on.
    resume_after: Vec<Option<(u64, usize)>>,
}

impl Refusals {
    /// Tries `order` (candidates in rank order) at look `look`, within the
    /// look's caps ([`MOST_TEXTURES`], [`MOST_BYTES`], [`MOST_REFUSED`]):
    /// the identities placed, in order.
    pub(crate) fn place(
        &mut self,
        mut order: Vec<Candidate>,
        sparse: &Sparse,
        pressure: Pressure,
        look: u64,
        mut relocate: impl FnMut(&Candidate) -> Result<Attempt, Refusal>,
    ) -> Vec<usize> {
        if self.pressure != pressure {
            self.seen.clear();
            self.resume_after.clear();
            self.pressure = pressure;
        }
        self.seen.retain(|_, &mut (_, retry)| retry > look);
        if self.resume_after.len() <= sparse.page {
            self.resume_after.resize(sparse.page + 1, None);
        }
        let seen = &mut self.seen;
        let cursor = &mut self.resume_after[sparse.page];
        let identity = |c: &Candidate| (c.heap, c.id);
        if let Some(last) = cursor.take()
            && let Some(i) = order.iter().position(|c| identity(c) == last)
        {
            order.rotate_left(i + 1);
        }
        let mut failures = 0;
        place(order, |c| {
            let key = identity(c);
            let revision = sparse.revisions.get(c.rank).copied().unwrap_or(0);
            if seen.get(&key).is_some_and(|&(old, _)| old == revision) {
                return Step::Skip;
            }
            match relocate(c) {
                Ok(Attempt::Skip) => Step::Skip,
                Ok(Attempt::Stop) => Step::Stop,
                Ok(Attempt::Placed(bytes)) => Step::Placed(bytes),
                Err(reason) => {
                    failures += 1;
                    if failures == MOST_REFUSED {
                        *cursor = Some(key);
                    }
                    let delay = reason.retry_after();
                    if delay != 0 {
                        seen.insert(key, (revision, look.saturating_add(delay)));
                    }
                    Step::Refused
                }
            }
        })
    }
}

/// `order` tried in turn within the look's caps: the identities placed.
fn place(order: Vec<Candidate>, mut relocate: impl FnMut(&Candidate) -> Step) -> Vec<usize> {
    let mut placed = Vec::new();
    let (mut total, mut refused) = (0u64, 0u32);
    for c in order {
        if placed.len() >= MOST_TEXTURES || total >= MOST_BYTES || refused >= MOST_REFUSED {
            break;
        }
        if c.bytes > MOST_BYTES - total {
            continue;
        }
        match relocate(&c) {
            Step::Skip => {}
            Step::Stop => break,
            Step::Refused => refused += 1,
            Step::Placed(bytes) => {
                total += bytes;
                placed.push(c.id);
            }
        }
    }
    placed
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: u64 = 64 << 20;

    fn snapshot(ids: &[u64]) -> Sparse {
        Sparse { ids: ids.to_vec(), revisions: vec![1; ids.len()], ..Sparse::default() }
    }

    fn candidates(ids: &[u64]) -> Vec<Candidate> {
        ids.iter().enumerate().map(|(rank, &heap)| Candidate { rank, heap, id: heap as usize, bytes: 4096 }).collect()
    }

    #[test]
    fn looks_start_near_the_target_or_past_four_fifths() {
        let budget = 13_900u64 << 20;
        let target = budget - budget / 16;
        assert_eq!(threshold(budget, target), budget / 10 * 8);
        assert_eq!(pressure(budget / 10 * 8, budget, target), None);
        assert_eq!(pressure(budget / 10 * 8 + 1, budget, target), Some(false));
        assert_eq!(pressure(target + 1, budget, target), Some(true));
        assert_eq!(pressure(1 << 40, 0, 0), None);
        // A small card: within 256 MiB of the target.
        assert_eq!(threshold(1 << 30, 768 << 20), 512 << 20);
    }

    #[test]
    fn compaction_waits_for_stranded_space() {
        assert!(!wanted(20 * B, 20 * B, B, false));
        assert!(!wanted(20 * B, 19 * B, B, false));
        assert!(wanted(37 * B, 16 * B, B, false));
        assert!(!wanted(40 * B, 37 * B, B, false));
        assert!(wanted(40 * B, 37 * B, B, true));
        assert!(!wanted(0, 0, B, true));
        assert!(!wanted(10 * B, 0, 0, true));
    }

    #[test]
    fn sparse_heaps_need_a_fuller_heap_with_room_in_their_pool() {
        let h = |heap, used, pool| HeapUse { heap, used, pool };
        // Pool 0: two sparse heaps and a fuller one with room; pool 2: a
        // sparse heap alone; an empty spare and a target heap left out.
        let heaps = [h(1, B / 4, 0), h(2, B / 10, 0), h(3, B * 3 / 4, 0), h(4, B / 8, 2), h(5, 0, 0), h(6, B / 8, 1)];
        let s = sparse(&heaps, B, [7, 8, 9], SPARSE_MILLI, PAGE, 0);
        assert_eq!(s.ids, [2, 1]);
        assert_eq!(s.revisions, [7, 7]);
        assert_eq!(s.free, B / 4);
        assert_eq!((s.pooled, s.taken), (3 * B, B / 4 + B / 10 + B * 3 / 4));
        // No fuller heap anywhere: nothing to move.
        let s = sparse(&[h(1, B / 4, 0), h(2, B / 10, 2)], B, [0; 3], SPARSE_MILLI, PAGE, 0);
        assert!(s.ids.is_empty() && s.free == 0);
        // Half full is sparse; a full heap gives no room.
        let s = sparse(&[h(1, B / 2, 0), h(2, B, 0)], B, [0; 3], SPARSE_MILLI, PAGE, 0);
        assert!(s.ids.is_empty() && s.free == 0);
    }

    #[test]
    fn pages_rotate_and_the_short_last_page_is_its_own() {
        assert_eq!(page_of(5, 10, 64), 0);
        assert_eq!((0..4).map(|s| page_of(s, 129, 64)).collect::<Vec<_>>(), [0, 1, 2, 0]);
        assert_eq!(page_of(3, 128, 64), 1);
        assert_eq!(page_of(3, 128, 0), 0);
        let heaps: Vec<_> = (1..=130).map(|i| HeapUse { heap: i, used: i << 10, pool: 0 }).chain([HeapUse { heap: 999, used: B, pool: 0 }]).collect();
        let heaps: Vec<_> = heaps.into_iter().map(|h| if h.heap == 999 { HeapUse { used: B - (1 << 20), ..h } } else { h }).collect();
        let s = sparse(&heaps, B, [0; 3], SPARSE_MILLI, PAGE, 2);
        assert_eq!((s.page, s.ids.len()), (2, 2));
        assert_eq!(s.ids, [129, 130]);
    }

    #[test]
    fn four_stuck_heaps_do_not_hide_the_next_texture() {
        let mut history = Refusals::default();
        let s = snapshot(&[1, 2, 3, 4, 5]);
        let attempt = |c: &Candidate| match c.heap {
            5 => Ok(Attempt::Placed(4096)),
            4 => Err(Refusal::NotFuller),
            _ => Err(Refusal::NoFit),
        };
        assert!(history.place(candidates(&s.ids), &s, Pressure::default(), 1, attempt).is_empty());
        assert_eq!(history.seen.len(), MOST_REFUSED as usize);
        let placed = history.place(candidates(&s.ids), &s, Pressure::default(), 2, attempt);
        assert_eq!(placed, [5]);
    }

    #[test]
    fn pages_reach_the_only_movable_heap_after_a_blocked_prefix() {
        let ids: Vec<u64> = (1..=2 * PAGE as u64 + 1).collect();
        let mut history = Refusals::default();
        let mut moved = Vec::new();
        for scan in 0..4 {
            let page = page_of(scan, ids.len(), PAGE);
            let start = page * PAGE;
            let end = (start + PAGE).min(ids.len());
            let mut s = snapshot(&ids[start..end]);
            s.page = page;
            moved.extend(history.place(candidates(&ids[start..end]), &s, Pressure::default(), scan, |c| {
                if c.heap == *ids.last().unwrap() { Ok(Attempt::Placed(4096)) } else { Err(Refusal::Driver) }
            }));
        }
        assert_eq!(moved, [*ids.last().unwrap() as usize]);
    }

    #[test]
    fn expired_heads_cannot_starve_a_tail_longer_than_the_retry_window() {
        let mut history = Refusals::default();
        let s = snapshot(&(1..=41).collect::<Vec<_>>());
        let mut tried = Vec::new();
        for look in 0..=10 {
            history.place(candidates(&s.ids), &s, Pressure::default(), look, |c| {
                tried.push(c.heap);
                Err(Refusal::NotFuller)
            });
        }
        assert_eq!(&tried[..41], s.ids);
    }

    #[test]
    fn refusal_expiry_is_per_texture_and_driver_errors_are_never_kept() {
        let mut history = Refusals::default();
        let s = snapshot(&[1, 2, 3]);
        let mut visits = [Vec::new(), Vec::new(), Vec::new()];
        for look in 0..=16 {
            history.place(candidates(&s.ids), &s, Pressure::default(), look, |c| {
                let i = c.heap as usize - 1;
                visits[i].push(look);
                Err([Refusal::NoFit, Refusal::NotFuller, Refusal::Driver][i])
            });
        }
        assert_eq!(visits[0], [0, 16]);
        assert_eq!(visits[1], [0, 8, 16]);
        assert_eq!(visits[2].len(), 17);
    }

    #[test]
    fn pool_changes_reopen_their_refusals_and_a_new_pressure_reopens_all() {
        let mut history = Refusals::default();
        let mut s = snapshot(&[1, 2]);
        let mut probe = |s: &Sparse, pressure, look| {
            let mut tried = Vec::new();
            history.place(candidates(&s.ids), s, pressure, look, |c| {
                tried.push(c.heap);
                Err(Refusal::NoFit)
            });
            tried
        };
        let calm = Pressure::default();
        assert_eq!(probe(&s, calm, 0), [1, 2]);
        assert!(probe(&s, calm, 1).is_empty());
        for look in 2..=4 {
            s.revisions[0] += 1;
            assert_eq!(probe(&s, calm, look), [1]);
        }
        let over = Pressure { over_target: true, at_budget: false };
        assert_eq!(probe(&s, over, 5), [1, 2]);
        assert_eq!(probe(&s, Pressure { at_budget: true, ..over }, 6), [1, 2]);
    }

    #[test]
    fn the_look_keeps_to_its_caps() {
        let s = snapshot(&(1..=100).collect::<Vec<_>>());
        let mut history = Refusals::default();
        let placed = history.place(candidates(&s.ids), &s, Pressure::default(), 0, |c| Ok(Attempt::Placed(c.bytes)));
        assert_eq!(placed.len(), MOST_TEXTURES);
        // Bytes: 4 MiB each, eight fit; one larger than what is left is passed over.
        let mut big = candidates(&s.ids);
        for c in &mut big {
            c.bytes = 4 << 20;
        }
        big[3].bytes = 31 << 20;
        let placed = Refusals::default().place(big, &s, Pressure::default(), 0, |c| Ok(Attempt::Placed(c.bytes)));
        assert_eq!(placed.len(), 8);
        assert!(!placed.contains(&4));
        // A stop ends the look.
        let placed = Refusals::default().place(candidates(&s.ids), &s, Pressure::default(), 0, |c| {
            if c.heap == 3 { Ok(Attempt::Stop) } else { Ok(Attempt::Placed(c.bytes)) }
        });
        assert_eq!(placed, [1, 2]);
    }
}
