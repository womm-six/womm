//! womm: release-build counters behind `LARP_R5_STATS=1`, a line every
//! 5 s next to perf-barriers' (`crate::barriers::pstat`): how often a draw
//! or dispatch changes the list's root signature, pipeline and heaps, and
//! the flags the title builds its ray-tracing structures with. Off (the
//! default) costs one load of a flag per call site.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// A graphics / compute root signature set on a list (it differed from the list's).
pub(crate) const ROOT_G: usize = 0;
pub(crate) const ROOT_C: usize = 1;
/// A pipeline state set on a list.
pub(crate) const PIPELINE: usize = 2;
/// Descriptor heaps set on a list.
pub(crate) const HEAPS: usize = 3;
/// Draws' / dispatches' binds.
pub(crate) const BIND_G: usize = 4;
pub(crate) const BIND_C: usize = 5;
/// A bind of the other kind than the list's last (draw after dispatch or dispatch after draw).
pub(crate) const SWITCH: usize = 6;
/// Indirect executions by kind: draws (indexed or not), mesh draws, dispatches.
pub(crate) const EI_DRAW: usize = 7;
pub(crate) const EI_MESH: usize = 8;
pub(crate) const EI_DISPATCH: usize = 9;
/// Lists that got a first bind (lists with work), and of them those that had a switch.
pub(crate) const LISTS: usize = 10;
pub(crate) const LISTS_MIXED: usize = 11;
/// Title submissions' `ExecuteCommandLists` calls and the lists in them (`Host::execute_chunked`).
pub(crate) const SUBMITS: usize = 12;
pub(crate) const SUBMIT_LISTS: usize = 13;
const N: usize = 14;

static C: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static ON: OnceLock<bool> = OnceLock::new();
static ROOTS: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
type Builds = HashMap<(bool, u32, bool), (u64, u64)>;
static RT: Mutex<Option<Builds>> = Mutex::new(None);
static LINES: AtomicU64 = AtomicU64::new(0);

/// Whether table lists are followed by null-slot words (`crate::draw`'s
/// `put`, uaf9): off unless `LARP_LIST_PAD=1`.
pub(crate) fn list_pad() -> bool {
    static PAD: OnceLock<bool> = OnceLock::new();
    *PAD.get_or_init(|| {
        matches!(
            std::env::var("LARP_LIST_PAD").ok().as_deref().map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("1" | "on" | "true")
        )
    })
}

/// How every womm piece stands in this process: the translation's
/// (`larp_shader::emit::pieces`) and the layer's own. Said once at the start
/// ([`say_pieces`]) and again where the title stops making frames or the device is removed,
/// so that a log cut anywhere still says what ran. Each name is the environment variable
/// that turns its piece off (`=0`); the guards are turned on with `=1`.
pub(crate) fn pieces() -> String {
    let b = |on: bool| if on { "on" } else { "off" };
    let env = |name: &str| std::env::var(name).unwrap_or_else(|_| "unset".to_owned());
    format!(
        "womm pieces: {}; layer: LARP_NOCOPY {}, LARP_RT_FAST_TRACE {}, LARP_LIST_PAD {}, \
         LARP_SUBMIT_CHUNK {}, LARP_PRELOAD_LAZY {}, LARP_BARRIER_NARROW {}, counters {}/{}, LARP_EI_STATS {}; {}; {}; {}; {}; {}; {}; {}; {}; {}; {}; {}; {}; {}; {}; {}; {}; {}",
        larp_shader::emit::pieces(),
        crate::heapfeed::nocopy_level(),
        b(crate::rt::fast_trace()),
        b(list_pad()),
        env("LARP_SUBMIT_CHUNK"),
        env("LARP_PRELOAD_LAZY"),
        env("LARP_BARRIER_NARROW"),
        b(on()),
        b(crate::barriers::pstat::on()),
        b(ei::on()),
        fg_pieces(),
        async_pieces(),
        r7_pieces(),
        r8_pieces(),
        r9_idle_pieces(),
        r9_hitch_pieces(),
        crate::vramfix::pieces(),
        fog_pieces(),
        crate::uploadwait::pieces(),
        crate::mipsahead::piece(),
        crate::rt::range_guard_piece(),
        crate::poolheap::alias_piece(),
        crate::vramcut::piece(),
        crate::host::sendprep::piece(),
        crate::rt::index_reuse_piece(),
        helper_pieces(),
        cpu_pieces(),
    )
}

/// womm: CPU-side ports from other forks (all runtime-only, exact).
fn cpu_pieces() -> String {
    format!(
        "womm cpu: LARP_USES_CACHE {}, LARP_SLOT_RETURN_SPLIT {}, LARP_JOIN_WAKE {}",
        b(crate::host::uses_cache()),
        b(crate::descriptor::host::slot_return_split()),
        std::env::var("LARP_JOIN_WAKE").unwrap_or_else(|_| "unset".to_owned()),
    )
}

/// womm helper: pixel waterfall heap handles indexed by a helper lane's own value marked
/// non-uniform (translation).
fn helper_pieces() -> String {
    format!(
        "helper: LARP_HELPER_NONUNIFORM {} (translation)",
        b(larp_shader::emit::helper_nonuniform()),
    )
}

/// Upstream fog fixes: #5522 (typed buffer view slack) is ported behind its switch; #2998 (a
/// per-shader rule for the same classifier) is not, as it changes the translation.
fn fog_pieces() -> String {
    format!(
        "fog: LARP_FOG_FIX_5522 {} (upstream #5522), #2998 not ported",
        b(crate::perf_flags::fog_fix_5522()),
    )
}

/// womm hitch: the mip handles' send in slices, and the lines that say
/// what a slow send, frame generation's stretches without pictures and
/// in-play pipeline waits spent their time on.
fn r9_hitch_pieces() -> String {
    format!(
        "womm hitch: {}, slow mip send line over 30 ms, FG no-picture stretch line, pipeline wait split; {}",
        crate::mipslice::pieces(),
        crate::texedge::pieces(),
    )
}

/// womm idle: the deferral that follows the Reflex sleep, and texture
/// sends on the copy queue.
fn r9_idle_pieces() -> String {
    format!(
        "womm idle: LARP_DEFER_REFLEX {}, LARP_TEXSEND_COPY {}{}, joins line every 30 s",
        b(crate::perf_flags::defer_reflex()),
        b(crate::perf_flags::texsend_copy()),
        if crate::host::on_wine() { "" } else { " (Wine only: off here)" },
    )
}

/// womm: the title's fence wait (upstream #4477 + #5602), the build's LTO (set by
/// the build script in `LARP_BUILD_LTO`) and deferred list translation (#3863).
fn r8_pieces() -> String {
    format!(
        "womm: LARP_OPT_FENCE_WAIT {}, build lto {}, {}; womm dag: {}",
        b(crate::opt_fence_wait()),
        option_env!("LARP_BUILD_LTO").unwrap_or("thin (Cargo.toml)"),
        crate::list::thin::pieces(),
        crate::dagstat::piece(),
    )
}

/// womm: the prep stages' line and the fed heap's batched announcements.
fn r7_pieces() -> String {
    format!(
        "womm: LARP_PREP_STAGES {}, LARP_FEED_BATCH {} (with LARP_NOCOPY >= 1 only)",
        b(crate::submitzones::stages_on()),
        b(crate::heapfeed::batch_on()),
    )
}

/// asyncq: the title's async compute on a COMPUTE host queue, and the RT orderings it needs.
fn async_pieces() -> String {
    let env = |name: &str| std::env::var(name).unwrap_or_else(|_| "unset".to_owned());
    format!(
        "async compute: LARP_COMPUTE_QUEUE {} (asked {}; unset = on), LARP_SUBRENDER_WORKERS {}, LARP_ASYNC_STATS {}, \
         RT cross-queue order (#5507) always, LARP_RT_COPY_BARRIER {} (#6204, NVIDIA under Wine)",
        b(crate::queues::compute_lists()),
        b(crate::queues::compute_queue_asked()),
        env("LARP_SUBRENDER_WORKERS"),
        b(crate::queues::async_stats()),
        env("LARP_RT_COPY_BARRIER"),
    )
}

fn b(on: bool) -> &'static str {
    if on { "on" } else { "off" }
}

/// Frame generation's queue switches as the environment has them (the frame generation queue piece says
/// its own state in its own lines where it is in the build).
fn fg_pieces() -> String {
    let env = |name: &str| std::env::var(name).unwrap_or_else(|_| "unset".to_owned());
    format!(
        "frame generation: LARP_FG_EVAL_QUEUE {}, LARP_FG_SHOW_QUEUE {}, LARP_FG_EVAL_SPLIT {}, LARP_FG_QUEUE_OOB {}",
        env("LARP_FG_EVAL_QUEUE"),
        env("LARP_FG_SHOW_QUEUE"),
        env("LARP_FG_EVAL_SPLIT"),
        env("LARP_FG_QUEUE_OOB"),
    )
}

/// [`pieces`], once, at the start (when the host device is made and says what it can do).
pub(crate) fn say_pieces() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        tracing::info!("{}", pieces());
    }
}

#[inline]
pub(crate) fn on() -> bool {
    *ON.get_or_init(|| std::env::var("LARP_R5_STATS").is_ok_and(|v| v.trim() == "1"))
}

#[inline]
pub(crate) fn add(i: usize, n: u64) {
    if on() {
        C[i].fetch_add(n, Ordering::Relaxed);
    }
}

thread_local! {
    /// This thread's last bind: the list, whether it was a dispatch's, whether the list had a
    /// switch already.
    static LAST: std::cell::Cell<(usize, bool, bool)> = const { std::cell::Cell::new((0, false, false)) };
}

/// Per pipeline (by its address, which lives as long as the title's pipeline): its name, its
/// binds, those right behind a bind of the same pipeline in the same list, and of those the
/// ones with a barrier call recorded in between.
type Programs = HashMap<usize, (String, bool, u64, u64, u64)>;
static PROGRAMS: Mutex<Option<Programs>> = Mutex::new(None);
static PROGRAM_FRAMES: Mutex<f64> = Mutex::new(0.0);

thread_local! {
    /// This thread's last bind: the list, the pipeline, and whether a barrier call followed it.
    static LAST_PIPELINE: std::cell::Cell<(usize, usize, bool)> = const { std::cell::Cell::new((0, 0, false)) };
}

/// A barrier call (the title's or the layer's) was recorded on this thread.
pub(crate) fn barrier() {
    if on() {
        let (list, pipeline, _) = LAST_PIPELINE.get();
        LAST_PIPELINE.set((list, pipeline, true));
    }
}

/// A draw's or dispatch's bind of `pipeline` (its address; `name` names it) on `list`.
pub(crate) fn program(list: usize, pipeline: usize, compute: bool, name: &str) {
    if !on() {
        return;
    }
    let (last_list, last_pipeline, barrier) = LAST_PIPELINE.get();
    let again = last_list == list && last_pipeline == pipeline;
    LAST_PIPELINE.set((list, pipeline, false));
    let mut m = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner());
    let e = m
        .get_or_insert_with(Default::default)
        .entry(pipeline)
        .or_insert_with(|| (name.to_owned(), compute, 0, 0, 0));
    e.2 += 1;
    if again {
        e.3 += 1;
        if barrier {
            e.4 += 1;
        }
    }
}

/// A draw's or dispatch's bind on `list` (its address): counted, with the switches between
/// the two kinds within a list as the title recorded it.
pub(crate) fn bind(list: usize, compute: bool) {
    if !on() {
        return;
    }
    C[if compute { BIND_C } else { BIND_G }].fetch_add(1, Ordering::Relaxed);
    let (last, was, mixed) = LAST.get();
    if last != list {
        C[LISTS].fetch_add(1, Ordering::Relaxed);
        LAST.set((list, compute, false));
    } else if was != compute {
        C[SWITCH].fetch_add(1, Ordering::Relaxed);
        if !mixed {
            C[LISTS_MIXED].fetch_add(1, Ordering::Relaxed);
        }
        LAST.set((list, compute, true));
    }
}

/// Root signature `root` was set on a list for draws (`compute` false) or dispatches.
pub(crate) fn root(compute: bool, root: usize) {
    if !on() {
        return;
    }
    C[if compute { ROOT_C } else { ROOT_G }].fetch_add(1, Ordering::Relaxed);
    ROOTS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(root);
}

/// A structure build recorded: its level, the title's flags, whether it is a rehydrate's,
/// and its geometry count.
pub(crate) fn rt_build(top: bool, flags: u32, rehydrate: bool, count: u32) {
    if !on() {
        return;
    }
    let mut m = RT.lock().unwrap_or_else(|e| e.into_inner());
    let e = m.get_or_insert_with(Default::default).entry((top, flags, rehydrate)).or_insert((0, 0));
    e.0 += 1;
    e.1 += u64::from(count);
}

pub(crate) fn line(frames: f64) {
    ei::line(frames);
    if !on() || frames <= 0.0 {
        return;
    }
    let c: [f64; N] = std::array::from_fn(|i| C[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let distinct = ROOTS.lock().unwrap_or_else(|e| e.into_inner()).take().map_or(0, |s| s.len());
    tracing::info!(
        "womm per frame: binds {:.0} draws + {:.0} dispatches in {:.1} lists ({:.1} with both kinds), {:.1} switches \
         between draws and dispatches within a list; indirect executions {:.1} draws + {:.1} mesh + {:.1} dispatches; \
         root signatures set {:.1} graphics + {:.1} compute ({distinct} distinct in the 5 s); pipelines set {:.1}; \
         heaps set {:.1}; title lists {:.1} in {:.1} ExecuteCommandLists",
        c[BIND_G],
        c[BIND_C],
        c[LISTS],
        c[LISTS_MIXED],
        c[SWITCH],
        c[EI_DRAW],
        c[EI_MESH],
        c[EI_DISPATCH],
        c[ROOT_G],
        c[ROOT_C],
        c[PIPELINE],
        c[HEAPS],
        c[SUBMIT_LISTS],
        c[SUBMITS],
    );
    let mut pf = PROGRAM_FRAMES.lock().unwrap_or_else(|e| e.into_inner());
    *pf += frames;
    if LINES.fetch_add(1, Ordering::Relaxed) % 6 != 5 {
        return;
    }
    let frames = std::mem::replace(&mut *pf, 0.0);
    drop(pf);
    if let Some(map) = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner()).take() {
        for compute in [true, false] {
            let mut v: Vec<_> = map.values().filter(|e| e.1 == compute).collect();
            v.sort_by(|a, b| b.2.cmp(&a.2));
            let all: u64 = v.iter().map(|e| e.2).sum();
            let again: u64 = v.iter().map(|e| e.3).sum();
            let barred: u64 = v.iter().map(|e| e.4).sum();
            let mut text = format!(
                "womm {} by pipeline over {frames:.0} frames: {} pipelines, {:.0} binds/frame, {:.0} right behind one \
                 of the same pipeline ({:.0} with a barrier call between); the most bound: ",
                if compute { "dispatches" } else { "draws" },
                v.len(),
                all as f64 / frames,
                again as f64 / frames,
                barred as f64 / frames,
            );
            for e in v.iter().take(if compute { 40 } else { 12 }) {
                text.push_str(&format!(
                    "[{} {:.1}/f, {:.1} behind itself, {:.1} barred] ",
                    e.0,
                    e.2 as f64 / frames,
                    e.3 as f64 / frames,
                    e.4 as f64 / frames
                ));
            }
            tracing::info!("{text}");
        }
    }
    let m = RT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = m.as_ref() else { return };
    let mut v: Vec<_> = m.iter().collect();
    v.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    let mut text = String::from("womm ray-tracing builds since the start, by (level, title's flags, rehydrated): ");
    for &(&(top, flags, rehydrate), &(n, geometries)) in v.iter().take(24) {
        text.push_str(&format!(
            "[{} flags {flags:#x}{}: {n} builds, {geometries} geometries/instances] ",
            if top { "top" } else { "bottom" },
            if rehydrate { " rehydrated" } else { "" },
        ));
    }
    tracing::info!("{text}");
}

/// womm: indirect executions with a count buffer, or of more than one record,
/// and the most records each may run (`max`), by kind, in one line every 5 s
/// (`LARP_EI_STATS`, runtime only, on unless `0`). vkd3d-proton runs an indirect dispatch
/// with a count buffer as `max` indirect dispatches behind a patch pass (each beyond the
/// count of no groups), so the sum of `max` against the dispatches the title meant says
/// whether that expansion costs the card anything. Draws and mesh draws with a count
/// are host count draws (`vkCmdDraw*IndirectCount`), counted for comparison. One relaxed
/// add a counted execution (count and sum of `max` in one word) and a load (a rare
/// `fetch_max`) for the largest; nothing else, and no line per frame.
pub(crate) mod ei {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Kinds: dispatches with a count buffer, dispatches of `max > 1` without one, mesh draws
    /// with a count buffer, draws with a count buffer.
    pub(crate) const DISPATCH_COUNT: usize = 0;
    pub(crate) const DISPATCH_MANY: usize = 1;
    pub(crate) const MESH_COUNT: usize = 2;
    pub(crate) const DRAW_COUNT: usize = 3;
    const KINDS: usize = 4;
    const NAMES: [&str; KINDS] = [
        "dispatches with a count",
        "dispatches of several records, no count",
        "mesh draws with a count",
        "draws with a count",
    ];

    /// One cache line per kind: the executions (low 24 bits) and the sum of their `max` (the
    /// rest), and the largest `max` seen in the 5 s.
    #[repr(align(64))]
    struct Kind {
        sum: AtomicU64,
        most: AtomicU64,
    }
    static K: [Kind; KINDS] = [const { Kind { sum: AtomicU64::new(0), most: AtomicU64::new(0) } }; KINDS];
    /// Since the start: [executions, sum of max] of dispatches with a count.
    static TOTAL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    #[inline]
    pub(crate) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            !matches!(
                std::env::var("LARP_EI_STATS").ok().as_deref().map(|v| v.trim().to_ascii_lowercase()).as_deref(),
                Some("0" | "off" | "false")
            )
        })
    }

    /// An indirect execution of `kind` (one of the consts above) that may run `max` records.
    #[inline]
    pub(crate) fn add(kind: usize, max: u32) {
        if !on() {
            return;
        }
        let k = &K[kind];
        k.sum.fetch_add(1 | (u64::from(max) << 24), Ordering::Relaxed);
        if u64::from(max) > k.most.load(Ordering::Relaxed) {
            k.most.fetch_max(u64::from(max), Ordering::Relaxed);
        }
    }

    pub(crate) fn line(frames: f64) {
        if !on() || frames <= 0.0 {
            return;
        }
        let mut text = String::new();
        for (i, k) in K.iter().enumerate() {
            let word = k.sum.swap(0, Ordering::Relaxed);
            let most = k.most.swap(0, Ordering::Relaxed);
            let (n, sum) = (word & 0xff_ffff, word >> 24);
            if i == DISPATCH_COUNT {
                TOTAL[0].fetch_add(n, Ordering::Relaxed);
                TOTAL[1].fetch_add(sum, Ordering::Relaxed);
            }
            if !text.is_empty() {
                text.push_str("; ");
            }
            text.push_str(&format!(
                "{} {:.1}/frame, max summed {:.1}/frame, largest max {most}",
                NAMES[i],
                n as f64 / frames,
                sum as f64 / frames,
            ));
        }
        tracing::info!(
            "indirect executions (LARP_EI_STATS): {text}; dispatches with a count since the start {} (max summed {})",
            TOTAL[0].load(Ordering::Relaxed),
            TOTAL[1].load(Ordering::Relaxed),
        );
    }
}
