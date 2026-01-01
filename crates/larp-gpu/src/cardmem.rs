//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), which the
//!   title then streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a sixteenth of
    /// it, at least [`MARGIN_LEAST`].
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 16).max(MARGIN_LEAST))
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 256 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps then.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
}

static LOOK: Mutex<Look> = Mutex::new(Look { frame: 0, at: None, figures: None, heaps: 0 });

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them; the system is asked at the first call of a frame
/// (and after [`HELD`] where none begins). `None`: the system reports none,
/// or no host is made yet (the frame line's telemetry asks too, and must
/// not make one).
fn look() -> (Option<Figures>, u64) {
    // Before the look is kept: a later caller with a host gets its own.
    let Some(host) = crate::host::host_if_initialized() else {
        return (None, 0);
    };
    let frame = crate::frame::current();
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return (l.figures, l.heaps);
    }
    crate::texedge::ballast(host);
    crate::texedge::start_sampler();
    let asked = match (ASKED.load(Relaxed), crate::texedge::budget_cap()) {
        (0, cap) | (cap, 0) => cap,
        (a, cap) => a.min(cap),
    };
    l.figures = host.video_memory().map(|[system, used, ..]| Figures {
        budget: if asked == 0 { system } else { system.min(asked) },
        system,
        used,
    });
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    PLACED_SINCE.store(0, Relaxed);
    (l.frame, l.at) = (frame, Some(Instant::now()));
    add(LOOKS, 1);
    let over = l.figures.is_some_and(|f| f.used > f.target());
    if over {
        add(LOOKS_OVER, 1);
    }
    OVER_TARGET.store(over, Relaxed);
    let (figures, heaps) = (l.figures, l.heaps);
    drop(l);
    if let Some(f) = figures {
        edge_watch(&f);
    }
    // womm vram: the rule's state and its 30-s line, with no lock held.
    crate::vramfix::looked(figures);
    crate::texheap::keep_spares(spare_blocks(figures));
    crate::texheap::release_aged_spares();
    (figures, heaps)
}

/// Whether the last look found the use over the target; read with no lock
/// (womm vram-cut: `crate::pieces` gives empty large buffers back only
/// then).
static OVER_TARGET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn over_target() -> bool {
    OVER_TARGET.load(Relaxed)
}

/// vram-creep: how near the budget the use may come before a look counts
/// as at its edge. There the system's driver starts placing new memory
/// in the PC's (a 2-h session: the PC's shared with the card rose by up to
/// 590 MB within 100 MB of the budget, the card's busy share fell to
/// 72-90 % in heavy windows and one texture took 297 ms to make).
pub(crate) const EDGE: u64 = 128 << 20;
/// A rise of the use between two looks this large is said, once a
/// [`RISE_SAID_EVERY`]: three long sessions each had one step of about
/// 1 GiB in no pool of the layer's, 40 to 55 minutes in, with no commit
/// change and no line of the layer's at the moment.
pub(crate) const RISE_SAID: u64 = 384 << 20;
const RISE_SAID_EVERY: Duration = Duration::from_secs(10);

/// One look's part in the edge's counts: whether the use is within
/// [`EDGE`] of the budget (or past it), and how far it rose from `before`
/// (the last look's use; 0 with none).
pub(crate) fn edge_of(before: Option<u64>, f: &Figures) -> (bool, u64) {
    (f.used.saturating_add(EDGE) >= f.budget, before.map_or(0, |b| f.used.saturating_sub(b)))
}

/// The last look's use, looks at the budget's edge, and the largest rise
/// between two looks, since the session watch's last minute.
static EDGE_BEFORE: AtomicU64 = AtomicU64::new(u64::MAX);
static EDGE_LOOKS: AtomicU64 = AtomicU64::new(0);
static EDGE_RISE: AtomicU64 = AtomicU64::new(0);

fn edge_watch(f: &Figures) {
    let before = EDGE_BEFORE.swap(f.used, Relaxed);
    let (edge, rise) = edge_of((before != u64::MAX).then_some(before), f);
    if edge {
        EDGE_LOOKS.fetch_add(1, Relaxed);
    }
    EDGE_RISE.fetch_max(rise, Relaxed);
    if rise >= RISE_SAID {
        static SAID: Mutex<Option<Instant>> = Mutex::new(None);
        let mut said = SAID.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if said.is_none_or(|at| at.elapsed() >= RISE_SAID_EVERY) {
            *said = Some(Instant::now());
            drop(said);
            let mb = |b: u64| b >> 20;
            let heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
            tracing::warn!(
                "card memory: the use rose by {} MB between two looks (frame {}), to {} MB of a budget of {} MB; the \
                 streamed textures' heaps {} MB (vram-creep: the session watch's next minute says which pool, or none \
                 of the layer's: then the driver's or vkd3d-proton's)",
                mb(rise),
                crate::frame::current(),
                mb(f.used),
                mb(f.budget),
                mb(heaps)
            );
        }
    }
}

/// The session watch's minute (`crate::sessionwatch`): looks at the
/// budget's edge and the largest rise of the use between two looks since
/// the last call, in bytes.
pub(crate) fn edge_counts() -> [u64; 2] {
    [EDGE_LOOKS.swap(0, Relaxed), EDGE_RISE.swap(0, Relaxed)]
}

/// Empty heaps each of the streamed textures' pools keeps while the use is
/// at or under the target: 64 of them, 4 GiB of a pool.
pub(crate) const SPARES_ROOM: usize = 64;
/// The same while the use is over the target, or the system reports no
/// figures.
pub(crate) const SPARES_TIGHT: usize = 2;

/// How many empty heaps each of the streamed textures' pools keeps, by the
/// card's memory: [`SPARES_ROOM`] with the use at or under the target (the
/// kept heaps are in the use, so they go as soon as it passes), else
/// [`SPARES_TIGHT`]. Said to the allocator at each look (`crate::texheap`
/// `keep_spares`), the one place the layer reads the use against the
/// target once a frame.
///
/// womm vram-cut (`LARP_SPARES_EDGE`, on unless `=0`): with the use at
/// the budget's edge ([`EDGE`]) none is kept
/// (`crate::vramcut::plan::spares`); the empty heaps still go only after
/// their age.
pub(crate) fn spare_blocks(figures: Option<Figures>) -> usize {
    match figures {
        Some(f) => crate::vramcut::plan::spares(
            f.used <= f.target(),
            edge_of(None, &f).0,
            crate::vramcut::spares_edge(),
            SPARES_ROOM,
            SPARES_TIGHT,
        ),
        None => SPARES_TIGHT,
    }
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        larp_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by since the frame's look, stays at or under the
/// target. With no figures, they may.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let (Some(f), at_look) = look() else { return true };
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(at_look));
    f.used + grown + bytes <= f.target()
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under four fifths of the budget. Copies are made as the world loads,
/// before its textures and targets are on the card: the fifth is theirs.
/// With no figures, it may. What was allowed since the frame's look is
/// counted with the use: a load makes many copies between two looks.
///
/// womm vram (`LARP_VRAM_PLACE`, on unless `=0`): once the world is
/// loaded, a copy the four fifths refuse may still go to the card under the
/// target less a safety margin, with half the kept textures counted as room
/// (`crate::vramfix` `may_place`).
pub(crate) fn may_place(bytes: u64) -> bool {
    let Some(f) = figures() else { return true };
    let placed = PLACED_SINCE.load(Relaxed);
    let may = f.used + placed + bytes <= f.budget / 10 * 8 || crate::vramfix::may_place(&f, placed, bytes);
    if may {
        PLACED_SINCE.fetch_add(bytes, Relaxed);
    }
    may
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`), as far as is known
/// now: on a UMA host (its card memory is the system's), on a card whose
/// budget is under [`share_under`], and from the first placement of the pool
/// whose members need it ([`share_pool_of`]). Sharing saves memory and
/// nothing else, so a card with room keeps a host copy of its own for each
/// resource.
///
/// `LARP_ALIAS_SHARE` (womm; upstream bd6d34c2 #6148 + 59e52248 #6272):
/// `1`/`true`/`on`/`yes` or `0`/`false`/`off`/`no` says it for the run,
/// whatever the card; `auto` takes upstream's rule (a budget under 16 GiB
/// under Wine, so a 16 GB card shares; by need on a discrete NVIDIA card on
/// native Windows); **unset keeps the 10 GiB rule** (a budget under 10 GiB, so a
/// 16 GB card does not share). The pooled textures the title discards for
/// its shaders are given zeros (`crate::barriers`, upstream 3f516a15 #6271).
pub(crate) fn share_pool() -> bool {
    share_pool_why().is_some()
}

/// As [`share_pool`], with the reason.
pub(crate) fn share_pool_why() -> Option<&'static str> {
    by_card().or_else(|| BY_NEED.get().copied())
}

/// Why the pool shares by the card alone ([`share_decision`]), if it does.
fn by_card() -> Option<&'static str> {
    // By the first figures there are, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static DECIDED: std::sync::OnceLock<Option<&str>> = std::sync::OnceLock::new();
    if let Some(&why) = DECIDED.get() {
        return why;
    }
    let asked = share_asked();
    // The look at the system is taken only when nothing above it decides.
    let uma = asked.is_none() && crate::host::is_uma_if_ready();
    let budget = if asked.is_none() && !uma { figures().map(|f| f.budget) } else { None };
    let wine = crate::host::on_wine();
    let decision = share_decision(asked, uma, budget, wine, share_auto())?;
    *DECIDED.get_or_init(|| {
        match decision.source {
            ShareSource::Override => tracing::info!(
                "alias pool: host memory sharing {} (LARP_ALIAS_SHARE set)",
                if decision.share { "on" } else { "off" }
            ),
            ShareSource::Uma => {
                tracing::info!("alias pool: host memory sharing on (UMA host); LARP_ALIAS_SHARE=0 turns it off");
            }
            ShareSource::Budget { budget, threshold } => tracing::info!(
                "alias pool: host memory sharing {} (card budget {} MB, threshold {} MB, wine {wine}, rule {}){}; \
                 LARP_ALIAS_SHARE=1, 0 or auto sets it",
                if decision.share { "on" } else { "off" },
                budget >> 20,
                threshold >> 20,
                if share_auto() { "auto (upstream)" } else { "10 GiB" },
                // Whether a pool of any size would share here by its need:
                // the line of its layout then says the opposite of "off".
                if !decision.share && shares_by_need(may_share_by_need(), budget, u64::MAX).is_some() {
                    format!("; a pool whose members would take over {SHARE_OVER}% of that budget still shares")
                } else {
                    String::new()
                }
            ),
        }
        decision.share.then(|| decision.source.why())
    })
}

/// What `LARP_ALIAS_SHARE` says, if anything: `None` when unset, `auto` or
/// unrecognised.
fn share_asked() -> Option<bool> {
    *ALIAS_SHARE_WORD
}

/// `LARP_ALIAS_SHARE=auto`: upstream's rule ([`share_under`] 16 GiB under
/// Wine, [`may_share_by_need`]) instead of the 10 GiB one.
pub(crate) fn share_auto() -> bool {
    static AUTO: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var_os("LARP_ALIAS_SHARE").is_some_and(|v| v.to_string_lossy().trim().eq_ignore_ascii_case("auto"))
    });
    *AUTO
}

static ALIAS_SHARE_WORD: std::sync::LazyLock<Option<bool>> =
    std::sync::LazyLock::new(|| parse_alias_share_override(std::env::var_os("LARP_ALIAS_SHARE").as_deref()));

/// Parses `LARP_ALIAS_SHARE` using the shared switch words (case-insensitive,
/// surrounding whitespace ignored). Blank, `auto` or unrecognised values
/// return `None` so the automatic budget rule applies ([`share_under`]).
fn parse_alias_share_override(value: Option<&std::ffi::OsStr>) -> Option<bool> {
    match larp_core::switch::word_in(
        "LARP_ALIAS_SHARE",
        value,
        &["1", "true", "on", "yes", "0", "false", "off", "no", "auto"],
    ) {
        Some("1" | "true" | "on" | "yes") => Some(true),
        Some("0" | "false" | "off" | "no") => Some(false),
        _ => None,
    }
}

/// Whether [`share_pool`] may still become true by what a placement of the
/// pool needs ([`share_pool_of`]): only there is a placement's need worked
/// out before its members get memory of their own. A discrete NVIDIA card's
/// on Windows' own driver: no other was measured sharing above
/// [`share_under`]. Not before there are figures to go by. (womm: only
/// with `LARP_ALIAS_SHARE=auto`; never under Wine.)
pub(crate) fn may_share_by_need() -> bool {
    // Asked for every member placed while the pool does not share; the
    // card is the same one for the run.
    static NVIDIA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    share_auto()
        && share_asked().is_none()
        && figures().is_some()
        && !crate::host::on_wine()
        && crate::host::host().is_some_and(|h| *NVIDIA.get_or_init(|| h.is_discrete_nvidia()))
}

/// Whether the members of a placement of the pool share memory, whose host
/// copies come to `own` bytes with memory of their own each: the reason, if
/// they do. Asked once for a placement, before any host copy of it is made.
/// Once one shares, every later one does. `budget`: the card's
/// ([`figures`]), as the caller read it for the line it logs, so the line
/// and the decision go by one figure.
pub(crate) fn share_pool_of(own: u64, budget: Option<u64>) -> Option<&'static str> {
    share_pool_why().or_else(|| {
        let why = shares_by_need(may_share_by_need(), budget?, own)?;
        Some(*BY_NEED.get_or_init(|| why))
    })
}

/// Set by the first placement of the pool that shares by its need
/// ([`share_pool_of`]).
static BY_NEED: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

/// [`share_pool_of`]'s rule past the card's own ([`share_decision`]): why a
/// pool shares whose members come to `own` bytes with memory of their own
/// each, on a card with `budget`. `by_need`: the card is one whose pool
/// shares by what it needs ([`may_share_by_need`]). Only under
/// [`SHARE_BY_NEED_UNDER`]: a card above it has room for the pool.
fn shares_by_need(by_need: bool, budget: u64, own: u64) -> Option<&'static str> {
    (by_need && budget < SHARE_BY_NEED_UNDER && own > budget / 100 * SHARE_OVER)
        .then_some("memory of their own each would take too much of the card's budget")
}

/// What decided [`share_pool`], for the log line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShareSource {
    /// `LARP_ALIAS_SHARE`.
    Override,
    /// The host is UMA.
    Uma,
    /// The card's budget against the threshold, both in bytes.
    Budget { budget: u64, threshold: u64 },
}

impl ShareSource {
    /// The reason in words, for the line of the pool's layout
    /// (`crate::poolheap`).
    fn why(self) -> &'static str {
        match self {
            ShareSource::Override => "LARP_ALIAS_SHARE",
            ShareSource::Uma => "the card's memory is the system's",
            ShareSource::Budget { threshold: SHARE_UNDER_WINE, .. } => "the card's budget is under 16 GB",
            ShareSource::Budget { .. } => "the card's budget is under 10 GB",
        }
    }
}

/// [`share_pool`]'s answer and what decided it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShareDecision {
    share: bool,
    source: ShareSource,
}

/// [`share_pool`]'s rule, in the order it applies: the override, then a UMA
/// host, then the card's `budget` against [`share_under`] (`auto`:
/// upstream's thresholds). `None` when only the budget could decide and
/// there are no figures yet.
fn share_decision(asked: Option<bool>, uma: bool, budget: Option<u64>, wine: bool, auto: bool) -> Option<ShareDecision> {
    if let Some(share) = asked {
        return Some(ShareDecision { share, source: ShareSource::Override });
    }
    if uma {
        return Some(ShareDecision { share: true, source: ShareSource::Uma });
    }
    let budget = budget?;
    let threshold = share_under(wine, auto);
    Some(ShareDecision { share: budget < threshold, source: ShareSource::Budget { budget, threshold } })
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;

/// The budget under which the alias pool's host copies share memory under
/// Wine with `LARP_ALIAS_SHARE=auto` ([`share_pool`]). A budget is under its
/// card's size, so a card of 16 GB is under this line and shares.
const SHARE_UNDER_WINE: u64 = 16 << 30;

/// The budget under which the alias pool's host copies share memory.
fn share_under(wine: bool, auto: bool) -> u64 {
    if wine && auto { SHARE_UNDER_WINE } else { SHARE_UNDER }
}

/// The percentage of the budget past which the members of the alias pool
/// share memory on a larger card ([`shares_by_need`]). What they come to
/// follows the sizes the title renders at: as a Series X about half of a
/// 12 GB card's budget at native 4K and three tenths of it at 1440p, where a
/// session without sharing went over the budget; an estimated 1.8 GB as a
/// Series S at 1080p. The line of the pool's layout (`crate::poolheap`)
/// says the figure for a run.
const SHARE_OVER: u64 = 25;

/// The budget from which the alias pool no longer shares by what it needs
/// ([`shares_by_need`]). A budget is under its card's size, so a card of
/// 16 GB is under this line and one of 20 GB or more is not.
const SHARE_BY_NEED_UNDER: u64 = 16 << 30;

/// The bytes [`may_place`] allowed since the last look at the system.
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
const COUNTS: usize = 9;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all, spare]| {
        format!(
            "; the streamed textures' heaps: {blocks} of {} MB, {spare} of them empty and kept, {} MB in heaps of one texture",
            mb(crate::texheap::BLOCK),
            mb(all.saturating_sub(pooled))
        )
    });
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
    )
}

#[cfg(test)]
mod tests {
    use super::{Figures, SPARES_ROOM, SPARES_TIGHT, spare_blocks};

    const GB: u64 = 1 << 30;

    fn figures(budget: u64, used: u64) -> Option<Figures> {
        Some(Figures { budget, system: budget, used })
    }

    #[test]
    fn heaps_are_kept_while_the_use_is_under_the_target() {
        let f = figures(16 * GB, 8 * GB);
        assert!(8 * GB < f.unwrap().target());
        assert_eq!(spare_blocks(f), SPARES_ROOM);
    }

    #[test]
    fn heaps_are_kept_with_the_use_at_the_target() {
        let target = figures(16 * GB, 0).unwrap().target();
        assert_eq!(spare_blocks(figures(16 * GB, target)), SPARES_ROOM);
    }

    #[test]
    fn few_heaps_are_kept_once_the_use_passes_the_target() {
        let target = figures(16 * GB, 0).unwrap().target();
        assert_eq!(spare_blocks(figures(16 * GB, target + 1)), SPARES_TIGHT);
        assert_eq!(spare_blocks(figures(16 * GB, 16 * GB - super::EDGE - 1)), SPARES_TIGHT);
    }

    #[test]
    fn no_heap_is_kept_at_the_budgets_edge() {
        // womm vram-cut, `LARP_SPARES_EDGE` unset: on.
        use crate::vramcut::plan::SPARES_EDGE;
        assert_eq!(spare_blocks(figures(16 * GB, 16 * GB)), SPARES_EDGE);
        assert_eq!(spare_blocks(figures(16 * GB, 16 * GB - super::EDGE)), SPARES_EDGE);
    }

    #[test]
    fn the_count_drops_when_the_use_rises_and_returns_when_it_falls() {
        let counts = [8 * GB, 15 * GB + GB / 2, 9 * GB].map(|used| spare_blocks(figures(16 * GB, used)));
        assert_eq!(counts, [SPARES_ROOM, SPARES_TIGHT, SPARES_ROOM]);
    }

    #[test]
    fn the_edge_is_the_last_eighth_of_a_gb_under_the_budget_and_past_it() {
        use super::{EDGE, edge_of};
        let budget = 13_596 << 20;
        // The 2-h session's last minutes: 13,545 of 13,596 MB is at the edge.
        assert!(edge_of(None, &figures(budget, 13_545 << 20).unwrap()).0);
        assert!(edge_of(None, &figures(budget, budget - EDGE).unwrap()).0);
        assert!(edge_of(None, &figures(budget, budget + GB).unwrap()).0);
        // Its middle hour: 13,400 of 13,980 MB is over the target, not at the edge.
        assert!(!edge_of(None, &figures(13_980 << 20, 13_400 << 20).unwrap()).0);
        assert!(!edge_of(None, &figures(budget, budget - EDGE - 1).unwrap()).0);
    }

    #[test]
    fn a_rise_is_from_the_last_look_and_a_fall_is_none() {
        use super::edge_of;
        let f = figures(16 * GB, 13_455 << 20).unwrap();
        assert_eq!(edge_of(Some(12_381 << 20), &f).1, 1_074 << 20);
        assert_eq!(edge_of(Some(14 * GB), &f).1, 0);
        assert_eq!(edge_of(None, &f).1, 0);
    }

    /// What [`super::share_decision`] answers for a card's budget, with upstream's rule (`auto`) or the 10 GiB one.
    fn shares(asked: Option<bool>, uma: bool, budget: Option<u64>, wine: bool, auto: bool) -> Option<bool> {
        super::share_decision(asked, uma, budget, wine, auto).map(|d| d.share)
    }

    #[test]
    fn alias_pool_shares_below_16_gib_under_wine_with_auto_and_below_10_gib_otherwise() {
        let gib = |n: u64| n << 30;
        // auto, Wine: a 12 GiB card shares; a 16 GB card's budget (about 15 GiB) shares.
        assert_eq!(shares(None, false, Some(gib(10) + (300 << 20)), true, true), Some(true));
        assert_eq!(shares(None, false, Some(gib(12)), true, true), Some(true));
        assert_eq!(shares(None, false, Some(gib(16) - 1), true, true), Some(true));
        assert_eq!(shares(None, false, Some(gib(15) + (512 << 20)), true, true), Some(true));
        // This PC's budgets (13.6-14.5 GB) share with auto.
        assert_eq!(shares(None, false, Some(13_594 << 20), true, true), Some(true));
        assert_eq!(shares(None, false, Some(gib(16)), true, true), Some(false));
        assert_eq!(shares(None, false, Some(gib(24)), true, true), Some(false));
        // Unset (the 10 GiB rule), Wine: 10 GiB as before, so this PC does not share.
        assert_eq!(shares(None, false, Some(13_594 << 20), true, false), Some(false));
        assert_eq!(shares(None, false, Some(gib(12)), true, false), Some(false));
        assert_eq!(shares(None, false, Some(gib(10) - 1), true, false), Some(true));
        // Native: 10 GiB either way.
        for auto in [false, true] {
            assert_eq!(shares(None, false, Some(gib(12)), false, auto), Some(false));
            assert_eq!(shares(None, false, Some(gib(10)), false, auto), Some(false));
            assert_eq!(shares(None, false, Some(gib(10) - 1), false, auto), Some(true));
            assert_eq!(shares(None, false, None, true, auto), None);
            assert_eq!(shares(None, false, None, false, auto), None);
        }
    }

    #[test]
    fn alias_pool_override_wins_both_ways_and_uma_always_shares() {
        let gib = |n: u64| n << 30;
        for wine in [false, true] {
            for auto in [false, true] {
                for budget in [None, Some(gib(8)), Some(gib(12)), Some(gib(24))] {
                    assert_eq!(shares(Some(true), false, budget, wine, auto), Some(true));
                    assert_eq!(shares(Some(false), false, budget, wine, auto), Some(false));
                    assert_eq!(shares(Some(false), true, budget, wine, auto), Some(false));
                    assert_eq!(shares(None, true, budget, wine, auto), Some(true));
                }
            }
        }
    }

    #[test]
    fn alias_share_words_parse() {
        use super::parse_alias_share_override as p;
        let os = |s: &str| std::ffi::OsString::from(s);
        assert_eq!(p(Some(&os("1"))), Some(true));
        assert_eq!(p(Some(&os(" On "))), Some(true));
        assert_eq!(p(Some(&os("0"))), Some(false));
        assert_eq!(p(Some(&os("off"))), Some(false));
        assert_eq!(p(Some(&os("auto"))), None);
        assert_eq!(p(Some(&os(""))), None);
        assert_eq!(p(None), None);
    }

    #[test]
    fn a_larger_card_shares_its_pool_only_where_the_pool_takes_much_of_it() {
        use super::shares_by_need;
        let mb = |n: u64| n << 20;
        assert!(shares_by_need(true, mb(11323), mb(5500)).is_some());
        assert!(shares_by_need(true, mb(11323), mb(3400)).is_some());
        assert!(shares_by_need(true, mb(11323), mb(1800)).is_none());
        assert!(shares_by_need(true, mb(23400), mb(5855)).is_none());
        assert!(shares_by_need(true, mb(16383), mb(5855)).is_some());
        assert!(shares_by_need(true, mb(16384), mb(5855)).is_none());
        assert!(shares_by_need(false, mb(11323), mb(5500)).is_none());
    }

    #[test]
    fn a_sharing_decision_gives_its_reason_in_words() {
        let gib = |n: u64| n << 30;
        let why = |asked, uma, budget, wine, auto| {
            super::share_decision(asked, uma, budget, wine, auto).filter(|d| d.share).map(|d| d.source.why())
        };
        assert_eq!(why(Some(true), false, None, false, false), Some("LARP_ALIAS_SHARE"));
        assert_eq!(why(None, true, None, false, false), Some("the card's memory is the system's"));
        assert_eq!(why(None, false, Some(gib(8)), false, false), Some("the card's budget is under 10 GB"));
        assert_eq!(why(None, false, Some(gib(12)), true, true), Some("the card's budget is under 16 GB"));
        assert_eq!(why(None, false, Some(gib(12)), true, false), None);
        assert_eq!(why(Some(false), true, Some(gib(8)), true, true), None);
    }

    #[test]
    fn few_heaps_are_kept_with_no_figures() {
        assert_eq!(spare_blocks(None), SPARES_TIGHT);
    }

    #[test]
    fn a_small_card_follows_its_own_target() {
        let f = figures(4 * GB, 3 * GB);
        assert!(3 * GB < f.unwrap().target());
        assert_eq!(spare_blocks(f), SPARES_ROOM);
        assert_eq!(spare_blocks(figures(4 * GB, 4 * GB - (200 << 20))), SPARES_TIGHT);
    }
}
