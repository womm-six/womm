//! womm vram: where title buffers' host copies
//! live, and what the title's occlusion queries cost at a host list's close.
//!
//! **The count** (always on, atomics only): an info line every 30 s,
//! `womm card memory, last 30 s:`, says how many copies were made in the
//! PC's memory and why (under 1 MiB, refused by the budget rule, over the
//! card copies' cap), the copies asked per frame from the PC's memory and
//! from the card's, the budget and its use, what the rule below did, and
//! the occlusion queries' share of host lists.
//!
//! **The rule** (`LARP_VRAM_PLACE`, on unless `=0`): `crate::cardmem`
//! `may_place` said no once the use passed four fifths of the budget, so
//! after the world loaded (the use at 11.4-13.4 GB of 13.7-14.1) every new
//! copy stayed in the PC's memory for its whole life. With the switch on, a
//! copy may also go to the card once the world is loaded (the use has been
//! over four fifths for [`SETTLE_LOOKS`] looks) while the use, with what was
//! placed since the frame's look and the copy, stays under the layer's own
//! target less [`SAFETY`], plus half of the kept streamed textures (a cache
//! `crate::mips` drops first when the use nears the target, through its own
//! safe path: dropping kept textures is never done here). At most
//! [`FRAME_MOST`] bytes a frame go by this rule. Fallback: when a look sees
//! the use within [`NEAR`] of the budget, the rule is off for [`BACK_OFF`]
//! and only the four-fifths rule decides.
//!
//! **Promotion** (`LARP_VRAM_PROMOTE`, on unless `=0`, with the rule on): a
//! copy in the PC's memory that is long-lived and hot (asked in at least
//! three of four frames over [`HOT_FRAMES`] frames), that shaders have never
//! been declared to write, with nothing in flight, is made again as a copy
//! in the card's memory if the rule allows it. The old copy is replaced in
//! the table as an uploaded copy that left its class is (`crate::shadow`
//! `lookup`): views are told, and it is retired (`crate::host::retire`), so
//! lists that hold it keep it. `LARP_VRAM_SMALL=0` keeps copies under 1 MiB
//! out of promotion (they are its main target: they never got a card side).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::cardmem::Figures;

fn env_on(name: &str) -> bool {
    !matches!(
        std::env::var(name).ok().as_deref().map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// `LARP_VRAM_PLACE`: the budget rule (module comment). On unless `=0`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("LARP_VRAM_PLACE"))
}

/// `LARP_VRAM_PROMOTE`: hot copies made in the PC's memory move to the card. Needs [`on`].
pub(crate) fn promote_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && env_on("LARP_VRAM_PROMOTE"))
}

/// `LARP_VRAM_SMALL`: copies under 1 MiB may be promoted. Needs [`promote_on`].
pub(crate) fn small_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| promote_on() && env_on("LARP_VRAM_SMALL"))
}

/// The pieces line's part (`crate::r5stat` `pieces`).
pub(crate) fn pieces() -> String {
    let b = |on: bool| if on { "on" } else { "off" };
    format!(
        "womm vram: LARP_VRAM_PLACE {}, LARP_VRAM_PROMOTE {}, LARP_VRAM_SMALL {}, 30-s card memory line always",
        b(on()),
        b(promote_on()),
        b(small_on())
    )
}

/// Room left under the target for what the system and the title add between looks.
const SAFETY: u64 = 512 << 20;
/// A look with the use this close to the budget turns the rule off for [`BACK_OFF`].
const NEAR: u64 = 256 << 20;
const BACK_OFF: Duration = Duration::from_secs(120);
/// Looks with the use over four fifths of the budget before the world counts as loaded.
const SETTLE_LOOKS: u64 = 600;
/// The most bytes the rule allows past four fifths between two looks.
const FRAME_MOST: u64 = 64 << 20;
/// Frames a copy must have lived, and been asked in, to be promoted.
pub(crate) const HOT_FRAMES: u64 = 600;
/// Frames between two promotion tries of one copy.
pub(crate) const RETRY_FRAMES: u64 = 1800;
/// The most copies promoted in a run (each adds work at every submission).
const PROMOTED_MOST: u64 = 2048;

fn start() -> Instant {
    static AT: OnceLock<Instant> = OnceLock::new();
    *AT.get_or_init(Instant::now)
}

fn now_ms() -> u64 {
    start().elapsed().as_millis() as u64
}

/// Looks over four fifths of the budget (saturates at [`SETTLE_LOOKS`]).
static SETTLED: AtomicU64 = AtomicU64::new(0);
/// The rule is off until this time (ms from [`start`]).
static BACKED_OFF_UNTIL: AtomicU64 = AtomicU64::new(0);
/// Bytes the rule allowed since the last look.
static RULE_SINCE: AtomicU64 = AtomicU64::new(0);
/// The kept streamed textures' bytes, as `crate::mips` last said.
static KEPT: AtomicU64 = AtomicU64::new(0);
/// The last frame a copy was promoted in.
static PROMOTED_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

// Counters since the last line.
/// Copies made in the PC's memory under 1 MiB, and their bytes.
pub(crate) const MADE_SMALL: usize = 0;
pub(crate) const MADE_SMALL_BYTES: usize = 1;
/// Copies of 1 MiB or more refused the card by the budget rule, and bytes.
pub(crate) const REFUSED: usize = 2;
pub(crate) const REFUSED_BYTES: usize = 3;
/// Refused by the card copies' cap (`CARD_MOST`).
pub(crate) const CAPPED: usize = 4;
pub(crate) const CAPPED_BYTES: usize = 5;
/// Windows refused a mapped card buffer by the budget rule.
pub(crate) const WINDOW_REFUSED: usize = 6;
/// Distinct copies asked per frame: in the PC's memory under 1 MiB, 1 MiB or more (and bytes), in the card's.
pub(crate) const ASKED_PC_SMALL: usize = 7;
pub(crate) const ASKED_PC_BIG: usize = 8;
pub(crate) const ASKED_PC_BIG_BYTES: usize = 9;
pub(crate) const ASKED_CARD: usize = 10;
/// Placements allowed only by the new rule, and bytes.
const RULE_PLACED: usize = 11;
const RULE_PLACED_BYTES: usize = 12;
/// Promotions: made (small, big, bytes), refused for room or lost to another thread.
pub(crate) const PROMOTED_SMALL: usize = 13;
pub(crate) const PROMOTED_BIG: usize = 14;
pub(crate) const PROMOTED_BYTES: usize = 15;
pub(crate) const PROMOTE_NO_ROOM: usize = 16;
/// Back-offs (the use came near the budget).
const BACKOFFS: usize = 17;
/// Host list closes; of them with occlusion queries; host query slots resolved; resolve calls.
const Q_CLOSES: usize = 18;
const Q_CLOSES_WITH: usize = 19;
const Q_SLOTS: usize = 20;
const Q_RESOLVES: usize = 21;
/// Title occlusion queries begun.
const Q_BEGINS: usize = 22;
/// Looks over the target.
const LOOKS: usize = 23;
const LOOKS_OVER_TARGET: usize = 24;
const N: usize = 25;

static C: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
/// Promoted copies alive is not tracked; promoted in the run.
static PROMOTED_RUN: AtomicU64 = AtomicU64::new(0);

pub(crate) fn add(what: usize, n: u64) {
    C[what].fetch_add(n, Relaxed);
}

/// `crate::mips` says the kept textures' bytes (once a submission).
pub(crate) fn note_kept(bytes: u64) {
    if KEPT.load(Relaxed) != bytes {
        KEPT.store(bytes, Relaxed);
    }
}

/// At each look at the system (`crate::cardmem`): the world's settling, the back-off, the
/// per-look allowance, and the 30-s line.
pub(crate) fn looked(f: Option<Figures>) {
    RULE_SINCE.store(0, Relaxed);
    add(LOOKS, 1);
    if let Some(f) = f {
        if f.used > f.target() {
            add(LOOKS_OVER_TARGET, 1);
        }
        if f.used > f.budget / 10 * 8 && SETTLED.load(Relaxed) < SETTLE_LOOKS {
            SETTLED.fetch_add(1, Relaxed);
        }
        if on() && f.used.saturating_add(NEAR) > f.budget {
            let until = now_ms() + BACK_OFF.as_millis() as u64;
            if BACKED_OFF_UNTIL.swap(until, Relaxed) <= now_ms() {
                add(BACKOFFS, 1);
                tracing::info!(
                    "womm vram: the card's use {} MB is within {} MB of the budget {} MB: copies go by four fifths of \
                     the budget for {} s (LARP_VRAM_PLACE fallback)",
                    f.used >> 20,
                    NEAR >> 20,
                    f.budget >> 20,
                    BACK_OFF.as_secs()
                );
            }
        }
    }
    line(f);
}

/// What the rule lets the use reach, now: `None` while it is off, the world not loaded, or
/// backed off.
fn limit(f: &Figures) -> Option<u64> {
    if !on() || SETTLED.load(Relaxed) < SETTLE_LOOKS || BACKED_OFF_UNTIL.load(Relaxed) > now_ms() {
        return None;
    }
    let room = f.target().saturating_sub(SAFETY) + KEPT.load(Relaxed) / 2;
    // Never past the target less the near-budget margin, whatever is kept.
    Some(room.min(f.budget.saturating_sub(NEAR + SAFETY)))
}

/// Whether `bytes` more may go to the card by the rule, with `placed` placed since the look
/// (the four-fifths rule said no). Counted when it says yes.
pub(crate) fn may_place(f: &Figures, placed: u64, bytes: u64) -> bool {
    let Some(limit) = limit(f) else { return false };
    if f.used + placed + bytes > limit {
        return false;
    }
    if RULE_SINCE.fetch_add(bytes, Relaxed) + bytes > FRAME_MOST {
        RULE_SINCE.fetch_sub(bytes, Relaxed);
        return false;
    }
    add(RULE_PLACED, 1);
    add(RULE_PLACED_BYTES, bytes);
    true
}

/// Whether a promotion may be tried now: one a frame, [`PROMOTED_MOST`] a run, the rule
/// active.
pub(crate) fn may_try_promotion(frame: u64) -> bool {
    if PROMOTED_RUN.load(Relaxed) >= PROMOTED_MOST {
        return false;
    }
    let Some(f) = crate::cardmem::figures() else {
        return false;
    };
    if limit(&f).is_none_or(|l| f.used >= l) {
        return false;
    }
    let last = PROMOTED_FRAME.load(Relaxed);
    last != frame && PROMOTED_FRAME.compare_exchange(last, frame, Relaxed, Relaxed).is_ok()
}

/// A promotion was stored.
pub(crate) fn promoted(bytes: u64, small: bool) {
    PROMOTED_RUN.fetch_add(1, Relaxed);
    add(if small { PROMOTED_SMALL } else { PROMOTED_BIG }, 1);
    add(PROMOTED_BYTES, bytes);
}

/// `crate::query` `close`: a host list closes, with `slots` host occlusion slots used and
/// `resolves` ResolveQueryData calls.
pub(crate) fn query_close(slots: u64, resolves: u64) {
    add(Q_CLOSES, 1);
    if slots > 0 {
        add(Q_CLOSES_WITH, 1);
        add(Q_SLOTS, slots);
        add(Q_RESOLVES, resolves);
    }
}

/// A title occlusion query begun.
pub(crate) fn query_begun() {
    add(Q_BEGINS, 1);
}

/// The 30-s line, when it is due.
fn line(f: Option<Figures>) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    static FRAME: AtomicU64 = AtomicU64::new(0);
    let now = now_ms();
    let next = NEXT.load(Relaxed);
    if next == 0 {
        let _ = NEXT.compare_exchange(0, now + 30_000, Relaxed, Relaxed);
        FRAME.store(crate::frame::current(), Relaxed);
        return;
    }
    if now < next || NEXT.compare_exchange(next, now + 30_000, Relaxed, Relaxed).is_err() {
        return;
    }
    let frame = crate::frame::current();
    let frames = frame.saturating_sub(FRAME.swap(frame, Relaxed)).max(1) as f64;
    let c: [u64; N] = std::array::from_fn(|i| C[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let per = |i: usize| c[i] as f64 / frames;
    let budget = match f {
        Some(f) => format!(
            "use {} MB of a budget of {} MB (target {}, rule limit {}), kept textures {} MB, {} of {} looks over the target",
            mb(f.used),
            mb(f.budget),
            mb(f.target()),
            limit(&f).map_or_else(
                || {
                    if !on() {
                        "off".to_owned()
                    } else if SETTLED.load(Relaxed) < SETTLE_LOOKS {
                        "world not loaded yet".to_owned()
                    } else {
                        "backed off".to_owned()
                    }
                },
                |l| format!("{} MB", mb(l))
            ),
            mb(KEPT.load(Relaxed)),
            c[LOOKS_OVER_TARGET],
            c[LOOKS],
        ),
        None => "no budget reported".to_owned(),
    };
    tracing::info!(
        "womm card memory, last 30 s ({frames:.0} frames): copies made in the PC's memory: {} under 1 MiB ({} MB), {} of \
         1 MiB or more refused by the budget rule ({} MB), {} over the card copies' cap ({} MB), {} windows refused; \
         copies asked per frame: from the PC's memory {:.1} under 1 MiB, {:.1} of 1 MiB or more ({:.1} MB), from the card's \
         {:.1}; {budget}; LARP_VRAM_PLACE allowed {} ({} MB), promoted {} small and {} big ({} MB; {} in the run), {} \
         refused for room, {} back-offs; occlusion queries: {:.1} title begins a frame, {:.1} of {:.1} host lists a frame \
         closed with queries ({:.1} slots, {:.1} resolves a frame: each such close is a vkd3d gather, a query copy that \
         waits for the list's work, two barriers and a dispatch)",
        c[MADE_SMALL],
        mb(c[MADE_SMALL_BYTES]),
        c[REFUSED],
        mb(c[REFUSED_BYTES]),
        c[CAPPED],
        mb(c[CAPPED_BYTES]),
        c[WINDOW_REFUSED],
        per(ASKED_PC_SMALL),
        per(ASKED_PC_BIG),
        per(ASKED_PC_BIG_BYTES) / f64::from(1 << 20),
        per(ASKED_CARD),
        c[RULE_PLACED],
        mb(c[RULE_PLACED_BYTES]),
        c[PROMOTED_SMALL],
        c[PROMOTED_BIG],
        mb(c[PROMOTED_BYTES]),
        PROMOTED_RUN.load(Relaxed),
        c[PROMOTE_NO_ROOM],
        c[BACKOFFS],
        per(Q_BEGINS),
        per(Q_CLOSES_WITH),
        per(Q_CLOSES),
        per(Q_SLOTS),
        per(Q_RESOLVES),
    );
}
