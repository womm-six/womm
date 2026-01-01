//! The submit path's zones in the profiler (builds that are its client,
//! `larp_tracy::ON`; nothing otherwise): the title's queue calls and
//! present, the frame event wait, the layer's places around a submission
//! ([`enter`]), the stages of a submission one after another inside it
//! ([`submission`], [`to`]), and the waits and host calls inside those
//! ([`within`], [`host`]).
//!
//! A place entered is a zone until its guard goes; a stage is a zone from
//! its [`to`] until the next one or the end of the place it is in. A place
//! entered inside a stage is a zone inside the stage's, its own stages end
//! with it, and the stage goes on after it: zones end in the order they
//! began.
//! A reader of the trace finds the frames by "the title's present".

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use larp_tracy::Zone;

/// A place or stage that has a zone.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Place {
    // `Host::submit`, stage by stage.
    /// Waiting for the submission lock.
    Lock,
    /// `plan_card_order`.
    Plan,
    /// `late_blocked` and the settle or wait it asks for.
    Blocked,
    /// The sweep, with the settle made for it.
    Sweep,
    /// `make_waiting`, `shadow::preparing`.
    Begin,
    /// The one write-watch asking, its rechecks and the settles they ask for.
    AskOnce,
    /// `run_deferred` of each list (with its planned fills' wait).
    Steps,
    /// `prelude` of each list.
    Preludes,
    /// `Batch::flush`.
    Flush,
    /// `ask_once_end`, `take_snapshots`, the settle for card results.
    Snapshots,
    PiecesSend,
    TextureSend,
    SmallSend,
    CardBefore,
    /// The host's `ExecuteCommandLists` of the lists, its `Signal`, the
    /// card clock's signal.
    Execute,
    /// After the send: the ranges the flight declares, until the return.
    After,
    /// A submission that is waited for: from its execute to the return.
    Sync,
    // Outside `Host::submit`.
    /// The title's `ExecuteCommandLists`, outside what is below.
    Queue,
    /// `execute_late` around its submission: joining the line of flights.
    Join,
    /// `execute_late` after the join: the settle or wait it asks for
    /// (fewer than 256 lists in the air; bottom-of-pipe writes).
    Most,
    /// `land`: landed flights' lists reset and kept.
    Land,
    /// `queue::release_held`, outside the submissions it makes.
    Release,
    /// The title's present, outside the above.
    Present,
    /// The title's queue `Signal`.
    Signal,
    /// The title's queue `Wait`.
    Wait,
    /// The frame event wait (`frame::wait`, sleeping to the tick).
    FrameWait,
    /// womm: the fed heap's batched announcements written to the card
    /// buffer at a submission's start (`crate::heapfeed::flush_batches`).
    FeedFlush,
    /// womm: `object_send` (uploads into title texture objects).
    ObjectSend,
    /// womm: `mips_send` inside `texture_send`.
    MipsSend,
}

/// How many [`Place`]s there are.
const PLACES: usize = 29;

/// The places' short names for the stage line ([`line`]), in [`Place`]'s order.
const NAMES: [&str; PLACES] = [
    "lock", "plan", "blocked", "sweep", "begin", "ask", "steps", "preludes", "flush", "snapshots", "pieces_send",
    "texture_send", "small_send", "card_before", "execute", "after", "sync", "queue (title's ECL, outside)", "join",
    "most", "land", "release_held", "present", "signal", "wait", "frame_wait", "feed_flush", "object_send",
    "mips_send",
];

/// The first place outside `Host::submit` ([`Place::Queue`]); [`Place::FeedFlush`]
/// and after are inside it again.
const OUTSIDE: std::ops::Range<usize> = 17..26;

/// A wait or host call inside a place ([`within`]).
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Waiting for flights to land, or for the card.
    Landings,
    /// Waiting for the submission lock outside a submission.
    Lock,
    /// A host call of the layer's own: list resets and closes,
    /// `ExecuteCommandLists`, `UpdateTileMappings`, signals.
    Host,
}

thread_local! {
    /// The zone of the stage this thread is in.
    static STAGE: RefCell<Option<Zone>> = const { RefCell::new(None) };
}

fn of(place: Place) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match place {
        Place::Lock => at!("submit: the submission lock"),
        Place::Plan => at!("submit: plan_card_order"),
        Place::Blocked => at!("submit: late_blocked"),
        Place::Sweep => at!("submit: sweep"),
        Place::Begin => at!("submit: make_waiting"),
        Place::AskOnce => at!("submit: the write-watch asking"),
        Place::Steps => at!("submit: steps (copies, refreshes, fills)"),
        Place::Preludes => at!("submit: preludes"),
        Place::Flush => at!("submit: flushes"),
        Place::Snapshots => at!("submit: snapshots"),
        Place::PiecesSend => at!("submit: pieces_send"),
        Place::TextureSend => at!("submit: texture_send"),
        Place::SmallSend => at!("submit: small_send"),
        Place::CardBefore => at!("submit: card_before"),
        Place::Execute => at!("submit: execute and signal"),
        Place::After => at!("submit: after the send"),
        Place::Sync => at!("submit: waited-for submission"),
        Place::Queue => at!("the title's ExecuteCommandLists"),
        Place::Join => at!("execute_late: join the line"),
        Place::Most => at!("execute_late: the wait under 256 lists"),
        Place::Land => at!("land: lists reset"),
        Place::Release => at!("release_held"),
        Place::Present => at!("the title's present"),
        Place::Signal => at!("the title's queue Signal"),
        Place::Wait => at!("the title's queue Wait"),
        Place::FrameWait => at!("frame event wait"),
        Place::FeedFlush => at!("submit: fed heap's batches"),
        Place::ObjectSend => at!("submit: object_send"),
        Place::MipsSend => at!("submit: mips_send"),
    })
}

// womm (`LARP_PREP_STAGES`, on unless `=0`): the same places and stages
// timed in every build, with one clock read at each change, and summed for
// one line every 5 s ([`line`]). The time of a place entered inside a stage is
// the place's alone: the stage's clock stops while it is in it.

/// Nanoseconds spent in each place or stage, and the times it was entered,
/// since the last line.
static STAGE_NS: [AtomicU64; PLACES] = [const { AtomicU64::new(0) }; PLACES];
static STAGE_N: [AtomicU64; PLACES] = [const { AtomicU64::new(0) }; PLACES];
/// Submissions since the last line.
static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
/// The kernel's virtual-memory calls (`crate::vmcalls::timed`) since the
/// last line, by kind and whether the thread was in a submission: calls,
/// nanoseconds.
static KERNEL: [[[AtomicU64; 2]; 2]; KINDS] = [const { [const { [const { AtomicU64::new(0) }; 2] }; 2] }; KINDS];
/// `crate::vmcalls::Vm`'s kinds, in its order.
const KINDS: usize = 11;
const KIND_NAMES: [&str; KINDS] =
    ["watch", "watch failed", "protect", "query", "read", "write", "map", "unmap", "split", "split failed", "read in place"];

thread_local! {
    /// The timed place or stage this thread is in (`u8::MAX`: none) and since when.
    static AT: Cell<(u8, Option<Instant>)> = const { Cell::new((u8::MAX, None)) };
    /// How many submissions this thread is inside (`Host::submit` can nest
    /// through a settle's own sends).
    static IN_SUBMISSION: Cell<u32> = const { Cell::new(0) };
}

/// Whether the stages are timed (`LARP_PREP_STAGES`, on unless an off word).
pub(crate) fn stages_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_PREP_STAGES").is_none() || larp_core::switch::on("LARP_PREP_STAGES"))
}

/// Into `next` (`u8::MAX`: none) now: the time since the last change goes
/// to the place it was in. Returns that place.
fn switch(next: u8) -> u8 {
    let now = Instant::now();
    AT.with(|at| {
        let (was, since) = at.get();
        if let (Some(since), Some(ns)) = (since, STAGE_NS.get(was as usize)) {
            ns.fetch_add(now.saturating_duration_since(since).as_nanos() as u64, Ordering::Relaxed);
        }
        if let Some(n) = STAGE_N.get(next as usize) {
            n.fetch_add(1, Ordering::Relaxed);
        }
        at.set((next, Some(now)));
        was
    })
}

/// Back into `outer` as a place left goes: its clock starts again without
/// counting an entry.
fn resume(outer: u8) {
    let now = Instant::now();
    AT.with(|at| {
        let (was, since) = at.get();
        if let (Some(since), Some(ns)) = (since, STAGE_NS.get(was as usize)) {
            ns.fetch_add(now.saturating_duration_since(since).as_nanos() as u64, Ordering::Relaxed);
        }
        at.set((outer, Some(now)));
    });
}

/// A kernel virtual-memory call of kind `kind` (`crate::vmcalls::Vm` as a
/// number) took `ns` (counted when the stages are timed).
pub(crate) fn kernel_call(kind: usize, ns: u64) {
    let inside = usize::from(IN_SUBMISSION.with(|i| i.get()) > 0);
    if let Some(k) = KERNEL.get(kind) {
        k[inside][0].fetch_add(1, Ordering::Relaxed);
        k[inside][1].fetch_add(ns, Ordering::Relaxed);
    }
}

/// The stage line, every 5 s with the frame line, over `frames` frames:
/// milliseconds a frame per place and stage (those above 0.005 ms), and the
/// kernel's virtual-memory calls inside submissions and elsewhere.
pub(crate) fn line(frames: f64) {
    if !stages_on() || frames <= 0.0 {
        return;
    }
    let ns: [u64; PLACES] = std::array::from_fn(|i| STAGE_NS[i].swap(0, Ordering::Relaxed));
    let n: [u64; PLACES] = std::array::from_fn(|i| STAGE_N[i].swap(0, Ordering::Relaxed));
    let submissions = SUBMISSIONS.swap(0, Ordering::Relaxed) as f64 / frames;
    let ms = |i: usize| ns[i] as f64 / 1e6 / frames;
    let mut inside = Vec::new();
    let mut outside = Vec::new();
    let mut total = 0.0;
    for i in 0..PLACES {
        if ms(i) < 0.005 {
            continue;
        }
        let words = format!("{} {:.2} ({:.0})", NAMES[i], ms(i), n[i] as f64 / frames);
        if OUTSIDE.contains(&i) {
            outside.push(words);
        } else {
            total += ms(i);
            inside.push(words);
        }
    }
    let mut kernel = Vec::new();
    for (k, name) in KIND_NAMES.iter().enumerate() {
        let c: [[u64; 2]; 2] = std::array::from_fn(|w| std::array::from_fn(|j| KERNEL[k][w][j].swap(0, Ordering::Relaxed)));
        if c[0][0] + c[1][0] == 0 {
            continue;
        }
        kernel.push(format!(
            "{name} {:.1} ({:.2} ms) in submissions / {:.1} ({:.2} ms) elsewhere",
            c[1][0] as f64 / frames,
            c[1][1] as f64 / 1e6 / frames,
            c[0][0] as f64 / frames,
            c[0][1] as f64 / 1e6 / frames,
        ));
    }
    tracing::info!(
        "womm prep stages per frame (LARP_PREP_STAGES; ms (entries)): {submissions:.1} submissions, {total:.2} ms in \
         them: {}; outside them: {}; kernel memory calls per frame: {}",
        inside.join(", "),
        outside.join(", "),
        if kernel.is_empty() { "none".to_owned() } else { kernel.join(", ") },
    );
}

/// A place's zone and the stage it interrupts, until the guard goes.
#[must_use]
pub(crate) struct Opened {
    zone: Option<Zone>,
    outer: Option<Zone>,
    /// womm: the timed place this one interrupted, resumed at the drop
    /// (`None`: the stages are not timed); whether it is a submission.
    timed: Option<u8>,
    submission: bool,
}

/// In `place` until the guard goes.
pub(crate) fn enter(place: Place) -> Opened {
    let timed = stages_on().then(|| switch(place as u8));
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, timed, submission: false };
    }
    let zone = of(place);
    let outer = STAGE.with(|s| s.take());
    Opened { zone: Some(zone), outer, timed, submission: false }
}

/// `Host::submit` until the guard goes: its first stage is the lock.
pub(crate) fn submission() -> Opened {
    let timed = stages_on().then(|| {
        SUBMISSIONS.fetch_add(1, Ordering::Relaxed);
        IN_SUBMISSION.with(|i| i.set(i.get() + 1));
        switch(Place::Lock as u8)
    });
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, timed, submission: true };
    }
    let zone = larp_tracy::zone!("submission");
    let outer = STAGE.with(|s| s.replace(Some(of(Place::Lock))));
    Opened { zone: Some(zone), outer, timed, submission: true }
}

impl Drop for Opened {
    fn drop(&mut self) {
        if let Some(outer) = self.timed {
            resume(outer);
            if self.submission {
                IN_SUBMISSION.with(|i| i.set(i.get().saturating_sub(1)));
            }
        }
        if !larp_tracy::ON {
            return;
        }
        // Its last stage, then itself, then the stage it interrupted
        // goes on: zones end in the order they began.
        drop(STAGE.with(|s| s.take()));
        drop(self.zone.take());
        let outer = self.outer.take();
        STAGE.with(|s| *s.borrow_mut() = outer);
    }
}

/// The next stage of a submission (or the next part of a place).
pub(crate) fn to(place: Place) {
    if stages_on() {
        switch(place as u8);
    }
    if !larp_tracy::ON {
        return;
    }
    drop(STAGE.with(|s| s.take()));
    let next = of(place);
    STAGE.with(|s| *s.borrow_mut() = Some(next));
}

/// A wait or host call, a zone until it goes.
pub(crate) fn within(kind: Kind) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match kind {
        Kind::Landings => at!("wait: landings or the card"),
        Kind::Lock => at!("wait: the submission lock"),
        Kind::Host => at!("host call"),
    })
}

/// `f`, a host call of the layer's own ([`Kind::Host`]).
pub(crate) fn host<R>(f: impl FnOnce() -> R) -> R {
    let _host = within(Kind::Host);
    f()
}
