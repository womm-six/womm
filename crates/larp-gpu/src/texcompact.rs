//! womm tex (`LARP_TEX_COMPACT=1`, opt-in):
//! compaction of the streamed textures' heaps, ported from vodka 0.7.2
//! (LarpCity PR #5691, with the 0.7.2 refinements #1675, #1580, #1678).
//!
//! **Why.** A heap of the streamed textures' pools (`crate::texheap`, 64 MiB
//! each) goes back to the driver only when it is empty. After a while of
//! streaming, most heaps hold a few textures each: in long sessions
//! 1.0-1.3 GB stayed free inside these heaps while the card's use sat at
//! its budget and 0.7-2 GB of the layer's memory spilled to the PC's.
//!
//! **What.** A thread of ours (`larp-tex-compact`) looks every
//! [`INTERVAL`] while the use is near the target ([`plan::pressure`]) and
//! the free space between textures is worth it ([`plan::wanted`]): it lists
//! the heaps at most half full that have a fuller heap with room in their
//! pool ([`plan::sparse`]), drops the kept (unshown) textures there first
//! (`crate::mips` `Store`, a cache), then places a copy of each shown
//! texture there in the free space of a fuller heap of the same pool
//! (`crate::texheap::relocate`: never a new heap), and hands the moves to
//! the handles (`crate::mips::compact::publish`), which show the copy after
//! a card copy of every subresource, as a change that keeps every level.
//! At most 48 textures and 32 MiB a look, at most 4 refusals a look, a
//! refused texture skipped for a while without holding up the others
//! ([`plan::Refusals`]).
//!
//! **Off the title's paths.** The driver calls (`CreatePlacedResource`)
//! run on our thread with no lock of the layer's held, never on a submit or
//! title thread. The handles' lock is held for the walk over the handles
//! and for the publish (no driver call under it). The card copy is
//! recorded by the mip handles' send (`Host::mips_send`) with the other
//! mip ops, in queue order. Budgets: [`LOOK_BUDGET`] of driver time a
//! look, a rest after a move slower than [`SLOW_MOVE`], and no move while
//! the streamed textures' grace has less than a look's bytes of room
//! (`crate::host::streamed_grace_room`), so the old textures never push a
//! released one out of its grace early.
//!
//! **Exact.** Module comment of `crate::mips::compact`: what moves, and
//! why the picture is the same.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub(crate) mod plan;

use crate::mips::compact::{Group, single_plane_subresources};
use crate::texevents::Hosted;

/// `LARP_TEX_COMPACT=1` (opt-in; unset, empty, `0` or `off`: off).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_opt_in(
        &ON,
        "LARP_TEX_COMPACT",
        "womm tex: streamed textures moved out of heaps at most half full into fuller ones near the target, so \
         those heaps empty and go back",
    )
}

/// Between two looks.
const INTERVAL: Duration = Duration::from_millis(500);
/// Driver time a look may spend on moves; past it the look ends.
const LOOK_BUDGET: Duration = Duration::from_millis(20);
/// A move this slow (the driver pages, womm tex) ends the look, and
/// [`REST_LOOKS`] looks are skipped.
const SLOW_MOVE: Duration = Duration::from_millis(50);
const REST_LOOKS: u32 = 4;
/// Source heaps remembered until they are seen empty.
const FROM_MOST: usize = 4096;

/// The counts since the start ([`figures`]).
const MOVED: usize = 0;
const MOVED_BYTES: usize = 1;
const DROPPED: usize = 2;
const DROPPED_BYTES: usize = 3;
const REFUSED_NO_FIT: usize = 4;
const REFUSED_NOT_FULLER: usize = 5;
const REFUSED_DRIVER: usize = 6;
const STALE: usize = 7;
const EMPTIED: usize = 8;
const LOOKS: usize = 9;
const BUSY_US: usize = 10;
const MOVE_US: usize = 11;
const SLOW: usize = 12;
const GRACE_FULL: usize = 13;
const WALK_US: usize = 14;
const N: usize = 15;
static C: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

struct State {
    /// The title is being suspended ([`quiesce`]).
    paused: bool,
    /// A look is under way.
    busy: bool,
}

static STATE: Mutex<State> = Mutex::new(State { paused: false, busy: false });
static IDLE: Condvar = Condvar::new();

/// Once a submission (`crate::mips::submission`): starts the thread once,
/// with the switch on. One load of a `OnceLock` otherwise.
pub(crate) fn wake() {
    static STARTED: OnceLock<bool> = OnceLock::new();
    if !on() {
        return;
    }
    STARTED.get_or_init(|| match std::thread::Builder::new().name("larp-tex-compact".into()).spawn(run) {
        Ok(_) => true,
        Err(e) => {
            tracing::warn!("womm tex: the compaction thread could not start ({e}): no compaction");
            false
        }
    });
}

/// The title is being suspended (`crate::queue` suspend): no look starts,
/// and one under way is waited for (it stops before its next move).
pub(crate) fn quiesce() {
    if !on() {
        return;
    }
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    s.paused = true;
    while s.busy {
        s = IDLE.wait(s).unwrap_or_else(|e| e.into_inner());
    }
}

/// The title resumed.
pub(crate) fn resume() {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).paused = false;
}

fn paused() -> bool {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).paused
}

fn run() {
    crate::host::frame_thread();
    let mut history = plan::Refusals::default();
    let mut from: HashSet<u64> = HashSet::new();
    let (mut look, mut rest) = (0u64, 0u32);
    loop {
        std::thread::sleep(INTERVAL);
        {
            let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
            if s.paused {
                continue;
            }
            s.busy = true;
        }
        if rest > 0 {
            rest -= 1;
        } else {
            let began = Instant::now();
            if one_look(&mut history, &mut from, look) {
                rest = REST_LOOKS;
            }
            look += 1;
            C[BUSY_US].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        }
        STATE.lock().unwrap_or_else(|e| e.into_inner()).busy = false;
        IDLE.notify_all();
    }
}

/// One look: `true` when a move was slow (the next looks rest).
fn one_look(history: &mut plan::Refusals, from: &mut HashSet<u64>, look: u64) -> bool {
    let Some(f) = crate::cardmem::figures() else { return false };
    let Some(over) = plan::pressure(f.used, f.budget, f.target()) else { return false };
    let Some((usage, revisions)) = crate::texheap::usage() else { return false };
    // Source heaps of earlier moves now empty (or given back already).
    from.retain(|heap| {
        let empty = usage.iter().find(|h| h.heap == *heap).is_none_or(|h| h.used == 0);
        if empty {
            C[EMPTIED].fetch_add(1, Relaxed);
        }
        !empty
    });
    C[LOOKS].fetch_add(1, Relaxed);
    let block = crate::texheap::BLOCK;
    let sparse = plan::sparse(&usage, block, revisions, plan::SPARSE_MILLI, plan::PAGE, look);
    if sparse.ids.is_empty() || sparse.free == 0 || !plan::wanted(sparse.pooled, sparse.taken, block, over) {
        return false;
    }
    if crate::host::streamed_grace_room() < plan::MOST_BYTES {
        C[GRACE_FULL].fetch_add(1, Relaxed);
        return false;
    }
    let Some(host) = crate::host::host() else { return false };
    let walk = Instant::now();
    let (groups, dropped, dropped_bytes) = crate::mips::compact::candidates(&sparse.ids);
    C[WALK_US].fetch_add(walk.elapsed().as_micros() as u64, Relaxed);
    C[DROPPED].fetch_add(dropped, Relaxed);
    C[DROPPED_BYTES].fetch_add(dropped_bytes, Relaxed);
    if groups.is_empty() {
        return false;
    }
    let id = |g: &Group| Arc::as_ptr(g.hosted()) as usize;
    let index: HashMap<usize, usize> = groups.iter().enumerate().map(|(i, g)| (id(g), i)).collect();
    let order: Vec<plan::Candidate> = groups
        .iter()
        .map(|g| plan::Candidate { rank: g.rank(), heap: g.hosted().heap(), id: id(g), bytes: g.hosted().bytes().unwrap_or(0) })
        .collect();
    let pressure = plan::Pressure { over_target: over, at_budget: f.used >= f.budget };
    let mut made: HashMap<usize, (Arc<Hosted>, u32, u64)> = HashMap::new();
    let (mut spent, mut slow) = (Duration::ZERO, false);
    let placed = history.place(order, &sparse, pressure, look, |c| {
        if slow || spent >= LOOK_BUDGET || paused() {
            return Ok(plan::Attempt::Stop);
        }
        let Some(g) = index.get(&c.id).map(|&i| &groups[i]) else { return Ok(plan::Attempt::Skip) };
        let (Some(old), Some(count)) = (g.hosted().made(), single_plane_subresources(g.hosted().desc())) else {
            return Ok(plan::Attempt::Skip);
        };
        // Not beside a mip-ahead making at the edge (`LARP_MIPS_EDGE`).
        let gate = crate::mipsahead::edge_gate();
        let at = Instant::now();
        let moved = crate::texheap::relocate(host, old);
        let took = at.elapsed();
        drop(gate);
        spent += took;
        C[MOVE_US].fetch_add(took.as_micros() as u64, Relaxed);
        if took >= SLOW_MOVE {
            slow = true;
            if C[SLOW].fetch_add(1, Relaxed) == 0 {
                tracing::warn!(
                    ms = took.as_millis() as u64,
                    "womm tex: a texture's move to a fuller heap was slow (the driver pages?): the compaction rests \
                     {REST_LOOKS} looks after each such move (said once; counted)"
                );
            }
        }
        match moved {
            Ok((texture, _, [heap, _])) => {
                made.insert(c.id, (g.hosted().moved(texture), count, heap));
                Ok(plan::Attempt::Placed(c.bytes))
            }
            Err(code) => {
                let refusal = plan::Refusal::from_code(code);
                C[match refusal {
                    plan::Refusal::NoFit => REFUSED_NO_FIT,
                    plan::Refusal::NotFuller => REFUSED_NOT_FULLER,
                    plan::Refusal::Driver => REFUSED_DRIVER,
                }]
                .fetch_add(1, Relaxed);
                Err(refusal)
            }
        }
    });
    let mut groups: Vec<Option<Group>> = groups.into_iter().map(Some).collect();
    let mut moves = Vec::with_capacity(placed.len());
    for p in placed {
        let (Some((new, count, heap)), Some(&i)) = (made.remove(&p), index.get(&p)) else { continue };
        let Some(g) = groups[i].take() else { continue };
        if from.len() < FROM_MOST {
            from.insert(heap);
        }
        moves.push((g, new, count));
    }
    // (Empty: `place` lists every texture placed.)
    drop(made);
    if moves.is_empty() {
        return slow;
    }
    let (moved, bytes, stale) = crate::mips::compact::publish(moves);
    // Dropped with no lock held: their textures were never read.
    C[STALE].fetch_add(stale.len() as u64, Relaxed);
    drop(stale);
    if moved > 0 && C[MOVED].fetch_add(moved, Relaxed) == 0 {
        tracing::info!(
            moved,
            mb = bytes >> 20,
            sparse_heaps = sparse.ids.len(),
            free_mb = sparse.free >> 20,
            "womm tex: the first streamed textures moved to fuller heaps (the session watch's minute counts them)"
        );
    }
    C[MOVED_BYTES].fetch_add(bytes, Relaxed);
    slow
}

/// The session watch's minute (`crate::sessionwatch`), with the switch on:
/// the counts since the start.
pub(crate) fn figures() -> Vec<crate::sessionwatch::Figure> {
    use crate::sessionwatch::Figure;
    if !on() {
        return Vec::new();
    }
    let c: [u64; N] = std::array::from_fn(|i| C[i].load(Relaxed));
    let [released, released_bytes] = crate::texheap::released();
    vec![
        Figure::count("compaction: textures moved", c[MOVED]),
        Figure::bytes("compaction: moved", c[MOVED_BYTES]),
        Figure::count("compaction: kept textures dropped from sparse heaps", c[DROPPED]),
        Figure::bytes("compaction: kept dropped", c[DROPPED_BYTES]),
        Figure::count("compaction: sparse heaps emptied", c[EMPTIED]),
        Figure::count("the streamed textures' heaps given back", released),
        Figure::bytes("given back by them", released_bytes),
        Figure::count("compaction: refused for no room", c[REFUSED_NO_FIT]),
        Figure::count("compaction: refused for no fuller heap", c[REFUSED_NOT_FULLER]),
        Figure::count("compaction: refused by the driver", c[REFUSED_DRIVER]),
        Figure::count("compaction: moves stale at publish", c[STALE]),
        Figure::count("compaction: looks", c[LOOKS]),
        Figure::count("compaction: looks held for the grace's room", c[GRACE_FULL]),
        Figure::count("compaction: ms busy", c[BUSY_US] / 1000),
        Figure::count("compaction: ms in moves", c[MOVE_US] / 1000),
        Figure::count("compaction: ms walking the handles (their lock held)", c[WALK_US] / 1000),
        Figure::count("compaction: slow moves", c[SLOW]),
    ]
}
