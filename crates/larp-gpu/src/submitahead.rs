//! womm, opt-in `LARP_SUBMIT_AHEAD`: the title's queue submissions, and
//! the queue `Signal`s, `Wait`s and PIX markers behind them, run in call
//! order on one thread of ours (`larp-submit-ahead`), so the title's
//! `ExecuteCommandLists` returns before the submission is prepared and sent.
//!
//! Ported from larpcity #5706 via vodka 0.7.2 (`crates/larp-gpu/src/submitahead.rs`,
//! GPL-3.0-or-later), adapted to this tree's queue (`Vec<Held>`, PIX ops held,
//! `LARP_SEND_AS_PREPARED`, asyncq) and extended:
//!
//! - `LARP_SUBMIT_AHEAD=1`: as vodka, preparation and the host submission move.
//!   With deferred lists (`crate::list::thin`) the title's thread still waits
//!   for its lists' translation; it then hands the recordings (`Arc`s, which
//!   keep the lists of ours) to the worker, which runs the usual
//!   `crate::queue` submission on them. Without deferred lists the title's
//!   thread detaches the host sides, as vodka does.
//! - `LARP_SUBMIT_AHEAD=2`: also the wait for translation: the title's thread
//!   only closes its lists and takes their recordings
//!   (`crate::list::thin::take_submitted`); the worker waits for them.
//!
//! Drain points ([`drain`], the title's thread waits until all queued so far
//! has run): the present, a blocking `SetEventOnCompletion` with no event, the
//! last release of a queue, a queue's suspend, a null-queue submission, and a
//! call outside the stream on a list submitted and not reset since. Fences
//! still signal only when the flights the worker sent land, so the title's
//! waits on them stay behind its submissions.
//!
//! Off when `LARP_GPU_TIMING` is set (no late flights). One line every 30 s
//! ([`frame`]), with the switch on or off: the title's time per
//! `ExecuteCommandLists`, so both can be compared.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

/// Most calls queued before the title's thread waits for room (counted).
const MOST_QUEUED: usize = 64;

/// The switch's value: 0 off, 1 preparation and submission moved, 2 the
/// translation wait moved too.
fn parse(v: &str) -> u8 {
    let v = v.trim();
    if v == "2" {
        2
    } else if v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") {
        1
    } else {
        0
    }
}

/// `LARP_SUBMIT_AHEAD` as it stands (read once).
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let asked = std::env::var("LARP_SUBMIT_AHEAD").map(|v| parse(&v)).unwrap_or(0);
        if asked == 0 {
            tracing::info!("womm: submit ahead off (LARP_SUBMIT_AHEAD unset or 0)");
            return 0;
        }
        if !crate::host::late() {
            tracing::warn!("womm: submit ahead (LARP_SUBMIT_AHEAD) needs late submission and LARP_GPU_TIMING is set: off");
            return 0;
        }
        tracing::info!(
            mode = asked,
            "womm: submit ahead on (LARP_SUBMIT_AHEAD={asked}): the title's queue calls run in order on \
             larp-submit-ahead{}",
            if asked == 2 { "; with deferred lists the wait for translation is there too" } else { "" }
        );
        asked
    })
}

/// Whether `LARP_SUBMIT_AHEAD` is on (1 or 2).
pub(crate) fn on() -> bool {
    mode() > 0
}

/// Whether the wait for the lists' translation moves to the worker too
/// (`LARP_SUBMIT_AHEAD=2`).
pub(crate) fn moves_wait() -> bool {
    mode() == 2
}

/// A call queued for `larp-submit-ahead`.
enum Work {
    /// A title submission.
    Lists(crate::queue::Ahead),
    /// A queue `Signal`, `Wait` or PIX marker.
    Call(Box<dyn FnOnce() + Send>),
}

/// Queued calls in order, and the counts pushed and run.
struct Line {
    queue: VecDeque<(Work, Instant)>,
    pushed: u64,
    done: u64,
}

static LINE: Mutex<Line> = Mutex::new(Line { queue: VecDeque::new(), pushed: 0, done: 0 });
/// Told when a call is queued.
static GIVEN: Condvar = Condvar::new();
/// Told when a call has run (drains, a full line).
static RAN: Condvar = Condvar::new();
/// [`Line::pushed`] and [`Line::done`] for [`busy`] (set under [`LINE`]).
static PUSHED: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// This thread is `larp-submit-ahead`.
    static WORKER: Cell<bool> = const { Cell::new(false) };
}

fn lock() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether queued calls have not all run yet (false when off).
pub(crate) fn busy() -> bool {
    on() && PUSHED.load(SeqCst) != DONE.load(SeqCst)
}

/// Why the title's thread drained the line ([`drain`]).
#[derive(Clone, Copy)]
pub(crate) enum Drain {
    Present = 0,
    Fence = 1,
    Release = 2,
    Suspend = 3,
    Other = 4,
}
const DRAIN_KINDS: usize = 5;

// The 30-s line's counts.
const CALLS: usize = 0;
const LISTS: usize = 1;
const OTHER: usize = 2;
/// Microseconds the title's thread spent queuing a submission (in its ECL).
const TAKE_US: usize = 3;
const RUN_US: usize = 4;
const DELAY_US: usize = 5;
const DELAY_MOST_US: usize = 6;
const QUEUED_MOST: usize = 7;
const FULL: usize = 8;
const FULL_US: usize = 9;
const RUNS: usize = 10;
/// Runs begun more than [`LATE_US`] after they were queued.
const LATE: usize = 11;
/// The title's `ExecuteCommandLists`, switch on or off: calls, microseconds, the longest.
const ECL: usize = 12;
const ECL_US: usize = 13;
const ECL_MOST_US: usize = 14;
/// `LARP_SUBMIT_AHEAD=2`: the worker's waits for translation, microseconds, the longest.
const XWAITS: usize = 15;
const XWAIT_US: usize = 16;
const XWAIT_MOST_US: usize = 17;
/// Drains that waited, and their microseconds, by [`Drain`] (2 each).
const DRAINS: usize = 18;
const N: usize = DRAINS + 2 * DRAIN_KINDS;

/// A run begun later than this after it was queued is counted late (half a 60-fps frame).
const LATE_US: u64 = 8_000;

static STATS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    STATS[i].fetch_add(n, Relaxed);
}

/// Times the title's `ExecuteCommandLists` from its making to its drop,
/// switch on or off ([`ECL`]).
pub(crate) struct EclTimer(Instant);

impl EclTimer {
    pub(crate) fn start() -> Self {
        EclTimer(Instant::now())
    }

    pub(crate) fn began(&self) -> Instant {
        self.0
    }
}

impl Drop for EclTimer {
    fn drop(&mut self) {
        let us = self.0.elapsed().as_micros() as u64;
        add(ECL, 1);
        add(ECL_US, us);
        STATS[ECL_MOST_US].fetch_max(us, Relaxed);
    }
}

/// The worker waited `us` for the translation of a submission's lists (0: none).
pub(crate) fn translation_waited(us: u64) {
    if us > 0 {
        add(XWAITS, 1);
        add(XWAIT_US, us);
        STATS[XWAIT_MOST_US].fetch_max(us, Relaxed);
    }
}

/// Starts `larp-submit-ahead` once; false if it could not be (calls run where made).
fn started() -> bool {
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(|| match std::thread::Builder::new().name("larp-submit-ahead".into()).spawn(worker) {
        Ok(_) => true,
        Err(e) => {
            tracing::warn!(error = %e, "womm: submit ahead: no worker thread; calls run where made");
            false
        }
    })
}

/// Queues `work` behind what is queued.
fn push(work: Work) {
    if !started() {
        run(work);
        return;
    }
    let mut line = lock();
    if line.queue.len() >= MOST_QUEUED {
        let began = Instant::now();
        while line.queue.len() >= MOST_QUEUED {
            line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
        }
        add(FULL, 1);
        add(FULL_US, began.elapsed().as_micros() as u64);
    }
    line.queue.push_back((work, Instant::now()));
    line.pushed += 1;
    PUSHED.store(line.pushed, SeqCst);
    STATS[QUEUED_MOST].fetch_max(line.queue.len() as u64, Relaxed);
    drop(line);
    GIVEN.notify_one();
}

/// Queues a title submission (its ECL began at `began`).
pub(crate) fn push_lists(ahead: crate::queue::Ahead, began: Instant) {
    add(CALLS, 1);
    add(LISTS, ahead.lists() as u64);
    push(Work::Lists(ahead));
    add(TAKE_US, began.elapsed().as_micros() as u64);
}

/// Queues a queue `Signal`, `Wait` or PIX marker behind what is queued ([`busy`]).
pub(crate) fn push_call(call: impl FnOnce() + Send + 'static) {
    add(OTHER, 1);
    push(Work::Call(Box::new(call)));
}

/// Waits until every call queued before now has run. Nothing on the worker
/// itself or with the switch off.
pub(crate) fn drain(why: Drain) {
    if !busy() || WORKER.get() {
        return;
    }
    wait_all(why);
}

fn wait_all(why: Drain) {
    let began = Instant::now();
    let mut line = lock();
    let target = line.pushed;
    if line.done >= target {
        return;
    }
    while line.done < target {
        line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    add(DRAINS + 2 * why as usize, 1);
    add(DRAINS + 2 * why as usize + 1, began.elapsed().as_micros() as u64);
}

fn run(work: Work) {
    match work {
        Work::Lists(ahead) => ahead.run(),
        Work::Call(call) => call(),
    }
}

/// `larp-submit-ahead`: runs the queued calls in order.
fn worker() {
    WORKER.set(true);
    crate::host::frame_thread();
    // As the title's submitting thread, so its submissions do not wait behind bulk work.
    #[cfg(windows)]
    // SAFETY: this thread's own pseudo-handle.
    unsafe {
        use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
    loop {
        let (work, at) = {
            let mut line = lock();
            loop {
                if let Some(next) = line.queue.pop_front() {
                    break next;
                }
                line = GIVEN.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let delay = at.elapsed().as_micros() as u64;
        add(RUNS, 1);
        add(DELAY_US, delay);
        STATS[DELAY_MOST_US].fetch_max(delay, Relaxed);
        if delay > LATE_US {
            add(LATE, 1);
        }
        let began = Instant::now();
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(work))).is_err() {
            // As at the title's call boundary, where unwinding is impossible.
            tracing::error!("womm: submit ahead: a queued title call panicked on larp-submit-ahead; aborting");
            std::process::abort();
        }
        add(RUN_US, began.elapsed().as_micros() as u64);
        {
            let mut line = lock();
            line.done += 1;
            DONE.store(line.done, SeqCst);
        }
        RAN.notify_all();
    }
}

/// A presented frame (`crate::host`'s meter): every 30 s, one line.
pub(crate) fn frame(now: Instant) {
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    static NEXT: Mutex<Option<Instant>> = Mutex::new(None);
    FRAMES.fetch_add(1, Relaxed);
    {
        let mut next = NEXT.lock().unwrap_or_else(|e| e.into_inner());
        match *next {
            Some(at) if now < at => return,
            None => {
                *next = Some(now + std::time::Duration::from_secs(30));
                FRAMES.store(0, Relaxed);
                for s in &STATS {
                    s.store(0, Relaxed);
                }
                return;
            }
            _ => *next = Some(now + std::time::Duration::from_secs(30)),
        }
    }
    let frames = FRAMES.swap(0, Relaxed).max(1) as f64;
    let s: [u64; N] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
    let per = |v: u64| v as f64 / frames;
    let ms = |us: u64| us as f64 / 1e3 / frames;
    let ecl_each = s[ECL_US] as f64 / 1e3 / s[ECL].max(1) as f64;
    if !on() {
        tracing::info!(
            "womm submit ahead off (LARP_SUBMIT_AHEAD), last 30 s, a frame over {frames:.0}: {:.1} title \
             submissions, {:.3} ms in them on the title's threads ({ecl_each:.3} ms each, longest {:.2} ms)",
            per(s[ECL]),
            ms(s[ECL_US]),
            s[ECL_MOST_US] as f64 / 1e3,
        );
        return;
    }
    let drain = |d: Drain| (per(s[DRAINS + 2 * d as usize]), ms(s[DRAINS + 2 * d as usize + 1]));
    let (present, fence, release, suspend, other) =
        (drain(Drain::Present), drain(Drain::Fence), drain(Drain::Release), drain(Drain::Suspend), drain(Drain::Other));
    tracing::info!(
        "womm submit ahead (LARP_SUBMIT_AHEAD={}), last 30 s, a frame over {frames:.0}: {:.1} title submissions \
         queued ({:.1} lists), {:.1} signals, waits and markers behind them; on the title's threads {:.3} ms in \
         ExecuteCommandLists ({ecl_each:.3} ms each, longest {:.2} ms; {:.3} ms of it queuing), drains: present {:.3} ms \
         ({:.1}), fence {:.3} ({:.1}), queue release {:.3} ({:.1}), suspend {:.3} ({:.1}), other {:.3} ({:.1}), full \
         line {:.3} ({:.1}); on larp-submit-ahead {:.3} ms running, of it {:.3} ms waiting for translation ({:.1} \
         waits, longest {:.2} ms), begun {:.3} ms after queuing on average and {:.2} at most, {} runs over 8 ms late; \
         at most {} calls queued",
        mode(),
        per(s[CALLS]),
        per(s[LISTS]),
        per(s[OTHER]),
        ms(s[ECL_US]),
        s[ECL_MOST_US] as f64 / 1e3,
        ms(s[TAKE_US]),
        present.1,
        present.0,
        fence.1,
        fence.0,
        release.1,
        release.0,
        suspend.1,
        suspend.0,
        other.1,
        other.0,
        ms(s[FULL_US]),
        per(s[FULL]),
        ms(s[RUN_US]),
        ms(s[XWAIT_US]),
        per(s[XWAITS]),
        s[XWAIT_MOST_US] as f64 / 1e3,
        s[DELAY_US] as f64 / 1e3 / s[RUNS].max(1) as f64,
        s[DELAY_MOST_US] as f64 / 1e3,
        s[LATE],
        s[QUEUED_MOST],
    );
}

#[cfg(test)]
mod tests {
    use super::{Drain, Work, parse, push, wait_all};
    use std::sync::{Arc, Mutex};

    #[test]
    fn switch_values() {
        assert_eq!(parse("1"), 1);
        assert_eq!(parse(" 1 "), 1);
        assert_eq!(parse("on"), 1);
        assert_eq!(parse("TRUE"), 1);
        assert_eq!(parse("2"), 2);
        assert_eq!(parse("0"), 0);
        assert_eq!(parse("off"), 0);
        assert_eq!(parse(""), 0);
        assert_eq!(parse("3"), 0);
    }

    /// Calls run in order, past a full line too, and a drain waits for them.
    #[test]
    fn calls_run_in_order_and_a_drain_waits_for_them() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        for i in 0..200u32 {
            let seen = Arc::clone(&seen);
            push(Work::Call(Box::new(move || {
                if i % 50 == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                seen.lock().unwrap().push(i);
            })));
        }
        wait_all(Drain::Other);
        assert_eq!(*seen.lock().unwrap(), (0..200).collect::<Vec<_>>());
    }
}
