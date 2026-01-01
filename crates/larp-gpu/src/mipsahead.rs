//! womm mip-nowait (`LARP_MIPS_NOWAIT`): the
//! mip handles' send never makes a host texture the queue could wait for,
//! and never takes more than what must go now depends on.
//!
//! **What it was.** With `LARP_MIPS_SLICE` (womm hitch) a send took a
//! prefix of the mip ops' queue and made its textures
//! (`Hosted::texture(Maker::Drain)`) on the submitting thread; the prefix ran
//! on to the last op that must go now (`crate::mipslice` `must_send`). At a
//! camera cut that pulled in thousands of unshown ops (a play log:
//! bursts of 1,500-9,800 ops, 70-90 % "forced"), 30-140 ms of
//! makings at ~55 us each; and with the card's memory at its budget
//! (13.6-13.77 of 13.7-13.8 GB) single makings took 0.28-0.51 s, the whole
//! 0.4-0.7 s sends and frame gaps seen in cutscenes.
//!
//! **What it does.**
//! - Ahead making (as an earlier `LARP_MIPS_AHEAD` piece, with its review
//!   fixes): when ops are queued (`crate::mips` `queue`,
//!   `exchange`, a loaded handle's ops; all under the ops' lock), the textures
//!   they name that are not made go to threads of ours (`larp-mips-ahead-N`),
//!   which make them in queue order with the send's own call, within the
//!   slice's window cap (6 ms of makings per 16.7 ms unset).
//! - The send's cut ([`plan`]) takes what must go now and what that depends
//!   on, then ops whose textures are made, up to the slice's room. An op
//!   whose texture is not made yet (or is being made by our threads) waits
//!   at the queue's front for a later send; the send does not make it.
//!
//! **Why it is exact.** The texture is the same object whoever makes it (one
//! `OnceLock` per `Hosted`). An op left behind writes a texture no list can
//! read: one a slot or object asked for, or a loaded handle's, is a
//! `must_send` op's, taken now with every op it depends on (r9-hitch's
//! premise, `crate::mipslice` module comment). Ops taken past others share
//! no texture and no handle with them ([`plan`]'s module comment), so each
//! texture and each handle sees its ops in queue order. Upload memory is
//! held by each op's buffer until its own send's submission finishes.
//! What the player sees: a texture newly streamed at a camera cut keeps
//! showing its older, lower levels until its exchange is sent, as r9's slice
//! already does for every op it carries; every op is sent within frames.
//!
//! `LARP_MIPS_NOWAIT`: unset = on with 2 threads, `=N` 1..4 threads,
//! `=0`/`off` off (the send as before this piece). Off with `LARP_MIPS_SLICE=0` too (an
//! unsliced send takes everything, as before the slices).
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

use crate::mips::Op;
use crate::texevents::{Hosted, Maker};

mod plan;
pub(crate) use plan::{Item, Key, plan};

/// Threads asked for (0: off).
pub(crate) fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let raw = std::env::var("LARP_MIPS_NOWAIT").ok();
        let n = if crate::mipslice::config().is_none() { 0 } else { parse(raw.as_deref()) };
        tracing::info!(
            threads = n,
            "perf: womm mip-nowait: mip ops' host textures made ahead on threads of ours, the send takes what must \
             go and what that depends on, and only made ops besides (LARP_MIPS_NOWAIT={}; 0 = the send as before)",
            raw.as_deref().unwrap_or("unset")
        );
        n
    })
}

/// `LARP_MIPS_NOWAIT`'s value as a thread count: unset/empty 2, `0`/`off`
/// 0, a number 1..4 (clamped), anything else 2.
fn parse(raw: Option<&str>) -> usize {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        None | Some("") => 2,
        Some("0" | "off" | "false" | "no") => 0,
        Some(v) => v.parse::<usize>().map_or(2, |n| n.clamp(1, 4)),
    }
}

pub(crate) fn on() -> bool {
    threads() > 0
}

struct Queue {
    waiting: VecDeque<Arc<Hosted>>,
    started: bool,
    /// Threads that started (0: none could: the send makes as before).
    running: usize,
    /// The title is suspended ([`quiesce`]): nothing is taken until
    /// [`resume`].
    paused: bool,
    /// Threads making a texture (or waiting for the budget with one taken).
    busy: u32,
}

static QUEUE: Mutex<Queue> =
    Mutex::new(Queue { waiting: VecDeque::new(), started: false, running: 0, paused: false, busy: 0 });
static WORK: Condvar = Condvar::new();
static IDLE: Condvar = Condvar::new();

/// The window's start and the textures' making µs in it, by our threads
/// and by the send. The threads make only while it is under the slice's cap
/// per window (`crate::mipslice::config`, 6 ms per 16.7 ms unset), so a
/// camera cut's backlog is made over frames, not at once.
static MADE: Mutex<Option<(Instant, u64)>> = Mutex::new(None);

/// Textures' making of `us` (ours or the send's) in the window.
fn charge(us: u64) {
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    match made.as_mut() {
        Some((start, used)) if now.duration_since(*start) < crate::mipslice::WINDOW => *used += us,
        _ => *made = Some((now, us)),
    }
}

/// How long to wait until the window has room (None: it has now).
fn over_budget() -> Option<std::time::Duration> {
    let (_, cap) = crate::mipslice::config()?;
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    match made.as_mut() {
        Some((start, used)) if now.duration_since(*start) < crate::mipslice::WINDOW => {
            (*used >= cap).then(|| crate::mipslice::WINDOW.saturating_sub(now.duration_since(*start)))
        }
        _ => {
            *made = Some((now, 0));
            None
        }
    }
}

/// Counters since the last burst line (`crate::mipslice`): textures made
/// ahead, their µs, the longest µs; found made when taken; made on the
/// send, their µs, the longest µs.
pub(crate) const AHEAD: usize = 0;
pub(crate) const AHEAD_US: usize = 1;
pub(crate) const AHEAD_LONGEST: usize = 2;
pub(crate) const FOUND: usize = 3;
pub(crate) const ON_SEND: usize = 4;
pub(crate) const ON_SEND_US: usize = 5;
pub(crate) const ON_SEND_LONGEST: usize = 6;
/// womm tex (`LARP_MIPS_EDGE`): shown textures taken past the front;
/// makings that went one at a time (over the target).
pub(crate) const SHOWN_FIRST: usize = 7;
pub(crate) const GATED: usize = 8;
pub(crate) const N: usize = 9;
static C: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

/// The counters since the last call, cleared.
pub(crate) fn take_counts() -> [u64; N] {
    std::array::from_fn(|i| C[i].swap(0, Relaxed))
}

/// Ops just queued (`ops`, the ops' lock held by the caller): the textures
/// they name that are not made yet go to the threads, in order.
pub(crate) fn ahead(ops: &[Op]) {
    if ops.is_empty() || !on() {
        return;
    }
    let mut picked: Vec<Arc<Hosted>> = Vec::new();
    let mut want = |h: &Arc<Hosted>| {
        if h.made().is_none() && !h.unmade() && !picked.last().is_some_and(|p| Arc::ptr_eq(p, h)) {
            picked.push(h.clone());
        }
    };
    for op in ops {
        match op {
            Op::Upload { into, .. } => want(into),
            Op::Copy { from, into, .. } => {
                want(from);
                want(into);
            }
            Op::Shows { hosted, .. } => want(hosted),
        }
    }
    if picked.is_empty() {
        return;
    }
    let n = picked.len();
    let start = {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        q.waiting.extend(picked);
        !std::mem::replace(&mut q.started, true)
    };
    if start {
        let mut running = 0;
        for i in 0..threads() {
            match std::thread::Builder::new().name(format!("larp-mips-ahead-{i}")).spawn(work) {
                Ok(_) => running += 1,
                Err(e) => tracing::warn!("womm mip-nowait: a mip-ahead thread could not start ({e})"),
            }
        }
        QUEUE.lock().unwrap_or_else(|e| e.into_inner()).running = running;
    }
    if n == 1 { WORK.notify_one() } else { WORK.notify_all() }
}

/// Whether the send may leave an op whose texture is not made for later:
/// our threads run and will reach it. Otherwise (none started, or none is
/// busy and none waits while some texture is unmade: a texture no push
/// named) the send makes as before.
pub(crate) fn will_make() -> bool {
    if !on() {
        return false;
    }
    let q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    q.running > 0 && (q.busy > 0 || !q.waiting.is_empty() || q.paused)
}

fn work() {
    crate::host::frame_thread();
    loop {
        let hosted = {
            let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if !q.paused
                    && let Some(h) = take(&mut q.waiting)
                {
                    q.busy += 1;
                    break h;
                }
                q = WORK.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        make(&hosted);
        drop(hosted);
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        q.busy -= 1;
        if q.busy == 0 {
            IDLE.notify_all();
        }
    }
}

/// The next texture to make: the front, or with `LARP_MIPS_EDGE`
/// (`crate::texedge`) the first one a list may read already (shown, or a
/// loaded handle's) within [`crate::texedge::LOOK_SHOWN`] of it. Exact: each
/// is made by the same call whoever makes it, in whatever order.
fn take(waiting: &mut VecDeque<Arc<Hosted>>) -> Option<Arc<Hosted>> {
    if crate::texedge::mips_edge()
        && let Some(i) = waiting
            .iter()
            .take(crate::texedge::LOOK_SHOWN)
            .position(|h| (h.shown() || h.loaded()) && h.made().is_none() && !h.unmade())
    {
        if i > 0 {
            C[SHOWN_FIRST].fetch_add(1, Relaxed);
        }
        return waiting.remove(i);
    }
    waiting.pop_front()
}

/// womm tex (`LARP_MIPS_EDGE`): held over a making while the card's use
/// is over the target, so our threads make one texture at a time there.
static EDGE_GATE: Mutex<()> = Mutex::new(());

/// womm tex (`LARP_TEX_COMPACT`, `crate::texcompact`): the same gate
/// for a texture moved to a fuller heap, so a move's driver calls never
/// overlap an ahead making at the edge either.
pub(crate) fn edge_gate() -> Option<std::sync::MutexGuard<'static, ()>> {
    (crate::texedge::mips_edge() && crate::cardmem::over_target())
        .then(|| EDGE_GATE.lock().unwrap_or_else(|e| e.into_inner()))
}

/// One texture taken from the queue, made once the window has room,
/// unless the send or a slot made it meanwhile.
fn make(hosted: &Hosted) {
    while hosted.made().is_none() && !hosted.unmade() {
        let Some(wait) = over_budget() else { break };
        std::thread::sleep(wait.max(std::time::Duration::from_micros(100)));
    }
    if hosted.made().is_some() || hosted.unmade() {
        C[FOUND].fetch_add(1, Relaxed);
        return;
    }
    let gate = (crate::texedge::mips_edge() && crate::cardmem::over_target()).then(|| {
        C[GATED].fetch_add(1, Relaxed);
        EDGE_GATE.lock().unwrap_or_else(|e| e.into_inner())
    });
    if hosted.made().is_some() || hosted.unmade() {
        C[FOUND].fetch_add(1, Relaxed);
        return;
    }
    let at = Instant::now();
    // womm (`LARP_AHEAD_SKIP=1`): another
    // mip-ahead thread already making this texture: go on to the next one
    // instead of blocking on its making (a driver stall there held both
    // threads). The texture is still made once, by the other thread.
    static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if crate::perf_flags::env_opt_in(&SKIP, "LARP_AHEAD_SKIP", "womm: mip-ahead threads skip a texture another one is making")
        && !hosted.claim_making()
    {
        drop(gate);
        C[FOUND].fetch_add(1, Relaxed);
        return;
    }
    hosted.set_making(true);
    let _ = hosted.texture(Maker::Drain);
    hosted.set_making(false);
    drop(gate);
    let us = at.elapsed().as_micros() as u64;
    charge(us);
    C[AHEAD].fetch_add(1, Relaxed);
    C[AHEAD_US].fetch_add(us, Relaxed);
    C[AHEAD_LONGEST].fetch_max(us, Relaxed);
}

/// The title is being suspended (`crate::queue` suspend): our threads take
/// nothing more and the one making a texture is waited for (at most one
/// budget window and one making), so none is inside the device when the
/// title goes on. The queue is kept; the send makes what must go.
pub(crate) fn quiesce() {
    if !on() {
        return;
    }
    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    q.paused = true;
    while q.busy > 0 {
        q = IDLE.wait(q).unwrap_or_else(|e| e.into_inner());
    }
}

/// The title resumed (`crate::queue` resume): our threads go on.
pub(crate) fn resume() {
    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if std::mem::replace(&mut q.paused, false) {
        drop(q);
        WORK.notify_all();
    }
}

/// The send made a texture itself (`crate::mipslice::Call::make`), in `us`
/// (with any wait for a thread of ours making it at that moment).
pub(crate) fn on_send(us: u64) {
    if on() {
        charge(us);
    }
    C[ON_SEND].fetch_add(1, Relaxed);
    C[ON_SEND_US].fetch_add(us, Relaxed);
    C[ON_SEND_LONGEST].fetch_max(us, Relaxed);
}

/// The op as [`plan`] sees it: what it touches, whether it must go now
/// (`must`), whether its textures are all made.
pub(crate) fn item(op: &Op, must: bool) -> Item {
    let key = |h: &Arc<Hosted>| Key::Texture(Arc::as_ptr(h) as usize);
    let made = |h: &Hosted| h.made().is_some() || h.unmade();
    match op {
        Op::Upload { into, .. } => Item { keys: [Some(key(into)), None], must, ready: made(into) },
        Op::Copy { from, into, .. } => {
            Item { keys: [Some(key(from)), Some(key(into))], must, ready: made(from) && made(into) }
        }
        Op::Shows { handle, hosted } => {
            Item { keys: [Some(key(hosted)), Some(Key::Handle(*handle))], must, ready: made(hosted) }
        }
    }
}

/// The start-up pieces line's part.
pub(crate) fn piece() -> String {
    let n = threads();
    if n == 0 {
        "womm mip-nowait: LARP_MIPS_NOWAIT off".to_owned()
    } else {
        format!("womm mip-nowait: LARP_MIPS_NOWAIT on ({n} threads)")
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn parse_values() {
        assert_eq!(super::parse(None), 2);
        assert_eq!(super::parse(Some(" ")), 2);
        assert_eq!(super::parse(Some("0")), 0);
        assert_eq!(super::parse(Some("OFF")), 0);
        assert_eq!(super::parse(Some("3")), 3);
        assert_eq!(super::parse(Some("9")), 4);
        assert_eq!(super::parse(Some("x")), 2);
    }
}
