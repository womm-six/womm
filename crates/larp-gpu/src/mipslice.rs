//! womm hitch:
//! the mip handles' send (`crate::host` `Host::mips_send`) in slices, and
//! what a slow one spent its time on.
//!
//! **The slice (`LARP_MIPS_SLICE`).** A camera cut queues hundreds to
//! thousands of mip ops (`crate::mips::Op`) at once, and one send that took
//! them all held the title's submit thread for 0.2-1 s. With the switch on, a
//! send takes a *prefix* of the queue: it makes the prefix's textures first
//! (the costly part, [`Call::make`]) until the submission's slice is spent,
//! and leaves the rest at the queue's front for the next submission
//! (`crate::mips::put_back`). A rolling window of [`WINDOW`] has a cap too,
//! so the slices of the 30-50 submissions of a frame do not add up to the
//! freeze again.
//!
//! Why a prefix is safe: the ops keep their order, so a texture's uploads
//! and the card copies into it still go before its change's `Shows`, and a
//! card copy after its source's uploads. A handle's slots show the older
//! texture until the drain that sends the new one's `Shows`
//! (`crate::texevents::handle_shows` / `handle_sent`), so an op left behind
//! writes only a texture no list reads, **except** one a slot's view or a
//! resource object already asked for (`crate::texevents::Hosted::shown`: a
//! handle's first texture is its entry at once) or a loaded handle's (the
//! title gets it as an object). So the cut always goes past the last such op
//! in the queue ([`must_send`]); those are counted as forced. A slot's making
//! for a list happens before that list's submission (title threads, or the
//! deferred translation that `queue::execute` waits for), so it is seen by
//! the send ahead of the list. The same prefix is what womm idle's
//! `Host::texsend_path` decides the queue for.
//!
//! **The slow-send line.** Whenever one send took over [`SLOW`], one info
//! line (at most every 2 s, the others counted) says what it did: ops by
//! kind, sent and carried, textures made (count, ms, longest), the host
//! textures' heaps grown, slots made again, list record + submit, the trim.
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::mips::Op;
use crate::texevents::Hosted;

/// A send that took longer is said ([`Call::end`]).
const SLOW: Duration = Duration::from_millis(30);
/// The rolling window whose cap the slices share.
pub(crate) const WINDOW: Duration = Duration::from_micros(16_667);

/// `LARP_MIPS_SLICE`: (µs a submission's send may take, µs per [`WINDOW`]),
/// `None` off. Unset: 1.5 ms and four times that. `=<ms>`: that and four
/// times it; `=<ms>,<ms>`: both; `=0` / `off`: one send takes everything
/// (womm idle's).
pub(crate) fn config() -> Option<(u64, u64)> {
    static CONFIG: OnceLock<Option<(u64, u64)>> = OnceLock::new();
    *CONFIG.get_or_init(|| {
        let raw = std::env::var("LARP_MIPS_SLICE").ok();
        let parsed = parse(raw.as_deref());
        match parsed {
            Some((slice, window)) => tracing::info!(
                slice_ms = slice as f64 / 1e3,
                window_ms = window as f64 / 1e3,
                "perf: womm hitch: the mip handles' send in slices (LARP_MIPS_SLICE={}): at most the slice a \
                 submission and the window's cap per 16.7 ms, ops nothing shows yet carried to the next submission",
                raw.as_deref().unwrap_or("unset")
            ),
            None => tracing::info!("perf: womm hitch: the mip handles' send in slices off (LARP_MIPS_SLICE=0)"),
        }
        parsed
    })
}

/// [`config`]'s reading of the variable's value.
fn parse(value: Option<&str>) -> Option<(u64, u64)> {
    const DEFAULT: (u64, u64) = (1_500, 6_000);
    let Some(v) = value.map(str::trim) else {
        return Some(DEFAULT);
    };
    if v.is_empty() {
        return Some(DEFAULT);
    }
    if v == "0" || v.eq_ignore_ascii_case("off") {
        return None;
    }
    let ms = |s: &str| {
        s.trim()
            .parse::<f64>()
            .ok()
            .filter(|m| m.is_finite() && *m > 0.0)
            .map(|m| (m * 1e3) as u64)
    };
    match v.split_once(',') {
        None => ms(v).map(|s| (s.max(1), (s * 4).max(1))).or(Some(DEFAULT)),
        Some((a, b)) => match (ms(a), ms(b)) {
            (Some(s), Some(w)) => Some((s.max(1), w.max(s).max(1))),
            _ => Some(DEFAULT),
        },
    }
}

/// What the start-up pieces line says of it.
pub(crate) fn pieces() -> String {
    match config() {
        Some((s, w)) => format!(
            "LARP_MIPS_SLICE on ({:.1} ms a submission, {:.1} ms per 16.7 ms)",
            s as f64 / 1e3,
            w as f64 / 1e3
        ),
        None => "LARP_MIPS_SLICE off".to_owned(),
    }
}

/// Whether an op must go with this submission's send: it writes a texture a
/// list may read already, or a loaded handle's (module docs).
fn must_send(op: &Op) -> bool {
    let at_risk = |h: &Hosted| h.shown() || h.loaded();
    match op {
        Op::Upload { into, .. } => at_risk(into),
        Op::Copy { from, into, .. } => at_risk(into) || from.loaded(),
        Op::Shows { hosted, .. } => at_risk(hosted),
    }
}

/// How far into the queue [`Call::split`] looks for made ops.
const LOOK: usize = 2_048;

/// The time an op takes past its textures' making (recording, submitting,
/// slots made again), learnt from the sends: ns, a moving average.
static PER_OP_NS: AtomicU64 = AtomicU64::new(5_000);

/// The window's start and what the sends took of it (µs).
static SPENT: Mutex<Option<(Instant, u64)>> = Mutex::new(None);

/// What is left of the window now (µs).
fn window_left(cap: u64) -> u64 {
    let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    match spent.as_mut() {
        Some((start, used)) if now.duration_since(*start) < WINDOW => cap.saturating_sub(*used),
        _ => {
            *spent = Some((now, 0));
            cap
        }
    }
}

fn window_spend(us: u64) {
    if let Some((_, used)) = SPENT.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        *used += us;
    }
}

/// One send's account.
pub(crate) struct Call {
    began: Instant,
    heaps_at: Option<u64>,
    taken: usize,
    sent: usize,
    forced: usize,
    textures: u32,
    texture_us: u64,
    texture_longest_us: u64,
    cut_us: u64,
    trim_us: u64,
    record_us: u64,
    /// womm tex: [`Call::record_us`]'s parts.
    split: crate::texedge::Split,
    remake_us: u64,
    slots: u64,
    kinds: [u32; 3],
    on_copy: Option<bool>,
    /// womm mip-nowait ([`Call::split`]): ops that must go, taken with
    /// them, of those not made, made ops taken, of them past a waiting op.
    nowait: Option<[usize; 5]>,
}

impl Call {
    /// A send starts (before the kept textures' trim).
    pub(crate) fn begin() -> Call {
        Call {
            began: Instant::now(),
            heaps_at: None,
            taken: 0,
            sent: 0,
            forced: 0,
            textures: 0,
            texture_us: 0,
            texture_longest_us: 0,
            cut_us: 0,
            trim_us: 0,
            record_us: 0,
            split: crate::texedge::Split::default(),
            remake_us: 0,
            slots: 0,
            kinds: [0; 3],
            on_copy: None,
            nowait: None,
        }
    }

    /// The trim is done and the send took `taken` ops.
    pub(crate) fn took(&mut self, taken: usize) {
        self.trim_us = self.began.elapsed().as_micros() as u64;
        self.taken = taken;
        self.heaps_at = crate::texheap::bytes().map(|[heaps, _]| heaps);
    }

    /// `hosted`'s texture, made now if no one made it yet, the making timed.
    pub(crate) fn make<'h>(
        &mut self,
        hosted: &'h Hosted,
    ) -> Option<&'h windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
        if hosted.made().is_some() || hosted.unmade() {
            return hosted.made();
        }
        let at = Instant::now();
        let made = hosted.texture(crate::texevents::Maker::Drain);
        let us = at.elapsed().as_micros() as u64;
        self.textures += 1;
        self.texture_us += us;
        self.texture_longest_us = self.texture_longest_us.max(us);
        crate::mipsahead::on_send(us);
        made
    }

    /// womm mip-nowait (`LARP_MIPS_NOWAIT`, `crate::mipsahead`): the ops
    /// this submission sends and those left for later, each in queue order.
    /// With the switch on (and our threads at work): what must go now and
    /// what that depends on, then made ops within the slice's room
    /// (`crate::mipsahead::plan`); nothing is made here. Else [`Call::cut`]'s
    /// prefix.
    pub(crate) fn split(&mut self, mut ops: Vec<Op>) -> (Vec<Op>, Vec<Op>) {
        let Some((slice, cap)) = config().filter(|_| crate::mipsahead::will_make()) else {
            let n = self.cut(&ops);
            let rest = ops.split_off(n);
            return (ops, rest);
        };
        let at = Instant::now();
        let budget_ns = slice.min(window_left(cap)) * 1_000;
        let per_op = PER_OP_NS.load(Relaxed).max(1);
        let room = if budget_ns == 0 { 0 } else { (budget_ns / per_op).max(1) as usize };
        let items: Vec<crate::mipsahead::Item> =
            ops.iter().map(|op| crate::mipsahead::item(op, must_send(op))).collect();
        let plan = crate::mipsahead::plan(&items, room, LOOK);
        let mut sent = Vec::with_capacity(plan.must + plan.deps + plan.ready);
        let mut rest = Vec::with_capacity(ops.len().saturating_sub(sent.capacity()));
        for (op, take) in ops.into_iter().zip(&plan.take) {
            if *take {
                self.kinds[match op {
                    Op::Upload { .. } => 0,
                    Op::Copy { .. } => 1,
                    Op::Shows { .. } => 2,
                }] += 1;
                sent.push(op);
            } else {
                rest.push(op);
            }
        }
        self.forced = plan.must + plan.deps;
        self.nowait = Some([plan.must, plan.deps, plan.unready, plan.ready, plan.past]);
        self.sent = sent.len();
        self.cut_us = at.elapsed().as_micros() as u64;
        (sent, rest)
    }

    /// How many of `ops` (from their front) this submission sends: all with
    /// the switch off; else those whose textures could be made within the
    /// slice (at least one while the window has room), and on to the last op
    /// that must go now ([`must_send`]).
    pub(crate) fn cut(&mut self, ops: &[Op]) -> usize {
        let at = Instant::now();
        let n = match config() {
            None => ops.len(),
            Some((slice, cap)) => {
                let budget_ns = slice.min(window_left(cap)) * 1_000;
                let per_op = PER_OP_NS.load(Relaxed);
                let mut n = 0;
                if budget_ns > 0 {
                    for op in ops {
                        match op {
                            Op::Upload { into, .. } => {
                                self.make(into);
                            }
                            Op::Copy { from, into, .. } => {
                                self.make(from);
                                self.make(into);
                            }
                            Op::Shows { hosted, .. } => {
                                self.make(hosted);
                            }
                        }
                        n += 1;
                        if at.elapsed().as_nanos() as u64 + n as u64 * per_op >= budget_ns {
                            break;
                        }
                    }
                }
                if let Some(last) = ops[n..].iter().rposition(must_send) {
                    self.forced = last + 1;
                    n += last + 1;
                }
                n
            }
        };
        for op in &ops[..n] {
            self.kinds[match op {
                Op::Upload { .. } => 0,
                Op::Copy { .. } => 1,
                Op::Shows { .. } => 2,
            }] += 1;
        }
        self.sent = n;
        self.cut_us = at.elapsed().as_micros() as u64;
        n
    }

    /// Which queue the sent prefix went to (`Host::texsend_path`).
    pub(crate) fn path(&mut self, on_copy: bool) {
        self.on_copy = Some(on_copy);
    }

    /// The list was recorded and submitted.
    pub(crate) fn recorded(&mut self, us: u64, split: crate::texedge::Split) {
        self.record_us = us;
        self.split = split;
    }

    /// µs spent making textures so far ([`Call::make`]).
    pub(crate) fn texture_us(&self) -> u64 {
        self.texture_us
    }

    /// `slots` slots were made again in `us`.
    pub(crate) fn remade(&mut self, slots: u64, us: u64) {
        self.slots = slots;
        self.remake_us = us;
    }

    /// The send is done: counted, learnt from, and said if slow.
    pub(crate) fn end(self) {
        let took = self.began.elapsed();
        let us = took.as_micros() as u64;
        let carried = self.taken - self.sent;
        if config().is_some() {
            window_spend(us);
            // What the ops cost past their textures' making.
            if self.sent >= 4 {
                let rest_ns =
                    us.saturating_sub(self.texture_us + self.trim_us) * 1_000 / self.sent as u64;
                let old = PER_OP_NS.load(Relaxed);
                PER_OP_NS.store((old * 7 + rest_ns.clamp(200, 200_000)) / 8, Relaxed);
            }
        }
        burst(&self, carried, took);
        if took < SLOW {
            return;
        }
        static LAST: Mutex<Option<Instant>> = Mutex::new(None);
        static QUIET: AtomicU64 = AtomicU64::new(0);
        static QUIET_LONGEST_US: AtomicU64 = AtomicU64::new(0);
        {
            let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
            if last.is_some_and(|l| l.elapsed() < Duration::from_secs(2)) {
                QUIET.fetch_add(1, Relaxed);
                QUIET_LONGEST_US.fetch_max(us, Relaxed);
                return;
            }
            *last = Some(Instant::now());
        }
        let heaps_mb = match (self.heaps_at, crate::texheap::bytes()) {
            (Some(a), Some([b, _])) => format!("{:+}", (b as i64 - a as i64) >> 20),
            _ => "?".to_owned(),
        };
        let ms = |us: u64| us as f64 / 1e3;
        tracing::info!(
            "womm hitch: a mip handles' send took {:.1} ms on the submit thread: ops {} taken, {} sent \
             (uploads {}, card copies {}, exchanges {}; forced past the slice {}), {} carried to the next \
             submission; textures made {} in {:.1} ms (longest {:.1} ms); the host textures' heaps {} MB meanwhile \
             (64-MB heaps made, any thread); slots made again {} in {:.1} ms; list record + submit {:.1} ms ({}; {}); \
             cut {:.1} ms, kept textures' trim {:.1} ms; {}; {}; since the last line {} more over {} ms (longest {:.1} ms)",
            ms(us),
            self.taken,
            self.sent,
            self.kinds[0],
            self.kinds[1],
            self.kinds[2],
            self.forced,
            carried,
            self.textures,
            ms(self.texture_us),
            ms(self.texture_longest_us),
            heaps_mb,
            self.slots,
            ms(self.remake_us),
            ms(self.record_us),
            match self.on_copy {
                Some(true) => "copy queue",
                Some(false) => "graphics queue",
                None => "nothing sent",
            },
            self.split.said(),
            ms(self.cut_us),
            ms(self.trim_us),
            pieces(),
            nowait_said(self.nowait),
            QUIET.swap(0, Relaxed),
            SLOW.as_millis(),
            ms(QUIET_LONGEST_US.swap(0, Relaxed)),
        );
    }
}

/// A stretch of sends that carried ops: when it began, sends, ops sent,
/// forced, the longest send, and when it was last said still going.
struct Burst {
    began: Instant,
    sends: u64,
    sent: u64,
    forced: u64,
    longest: Duration,
    most_waiting: usize,
    said: Option<Instant>,
    /// womm mip-nowait: [`Call::nowait`] summed, and textures made on the
    /// send (count, µs).
    nowait: [u64; 5],
    made: [u64; 2],
}

static BURST: Mutex<Option<Burst>> = Mutex::new(None);

/// Follows the stretches in which ops were carried from one submission to
/// the next: said when one that lasted 0.5 s or more ends (at most every 5 s,
/// the others counted), and every 10 s while one goes on.
fn burst(call: &Call, carried: usize, took: Duration) {
    if config().is_none() {
        return;
    }
    let mut b = BURST.lock().unwrap_or_else(|e| e.into_inner());
    if b.is_none() && carried == 0 {
        return;
    }
    let s = b.get_or_insert_with(|| Burst {
        began: Instant::now(),
        sends: 0,
        sent: 0,
        forced: 0,
        longest: Duration::ZERO,
        most_waiting: 0,
        said: None,
        nowait: [0; 5],
        made: [0; 2],
    });
    s.sends += 1;
    s.sent += call.sent as u64;
    s.forced += call.forced as u64;
    s.longest = s.longest.max(took);
    s.most_waiting = s.most_waiting.max(carried);
    if let Some(n) = call.nowait {
        for (sum, v) in s.nowait.iter_mut().zip(n) {
            *sum += v as u64;
        }
    }
    s.made[0] += u64::from(call.textures);
    s.made[1] += call.texture_us;
    let lasted = s.began.elapsed();
    if carried > 0 {
        if lasted >= Duration::from_secs(10)
            && s.said
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(10))
        {
            s.said = Some(Instant::now());
            tracing::info!(
                "womm hitch: mip ops have been carried from submission to submission for {:.1} s: {carried} \
                 waiting now (most {}), {} sent in {} sends, {} of them forced (shown or loaded), longest send {:.1} ms",
                lasted.as_secs_f64(),
                s.most_waiting,
                s.sent,
                s.sends,
                s.forced,
                s.longest.as_secs_f64() * 1e3,
            );
        }
        return;
    }
    let Some(s) = b.take() else { return };
    drop(b);
    if lasted < Duration::from_millis(500) {
        return;
    }
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    static QUIET: AtomicU64 = AtomicU64::new(0);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|l| l.elapsed() < Duration::from_secs(5)) {
        QUIET.fetch_add(1, Relaxed);
        return;
    }
    *last = Some(Instant::now());
    tracing::info!(
        "womm hitch: a burst of mip ops was spread over {:.2} s: {} ops in {} sends (most waiting {}), {} forced \
         (shown or loaded), longest send {:.1} ms; {} shorter-said bursts since the last line; {}",
        lasted.as_secs_f64(),
        s.sent,
        s.sends,
        s.most_waiting,
        s.forced,
        s.longest.as_secs_f64() * 1e3,
        QUIET.swap(0, Relaxed),
        burst_nowait_said(&s),
    );
}

/// The slow-send line's womm mip-nowait part.
fn nowait_said(n: Option<[usize; 5]>) -> String {
    match n {
        None => "womm mip-nowait: prefix cut (LARP_MIPS_NOWAIT off or our threads idle)".to_owned(),
        Some([must, deps, unready, ready, past]) => format!(
            "womm mip-nowait: {must} ops that must go and {deps} they depend on ({unready} of them with a texture \
             not made yet), {ready} made ops besides ({past} past a waiting op)"
        ),
    }
}

/// The burst line's womm mip-nowait part: the split of its sends'
/// ops, the textures made on the sends, and those our threads made since
/// the last such line (`crate::mipsahead`).
fn burst_nowait_said(s: &Burst) -> String {
    use crate::mipsahead as a;
    let c = a::take_counts();
    let [must, deps, unready, ready, past] = s.nowait;
    format!(
        "womm mip-nowait ({}): ops that must go {must}, they depend on {deps} (with a texture not made {unready}), \
         made ops besides {ready} (past a waiting op {past}); textures made on the sends {} ({:.1} ms); since the last \
         such line made ahead {} ({:.1} ms, longest {:.1} ms), found made {}, made on a send {} ({:.1} ms, longest {:.1} \
         ms); womm tex: shown taken first {}, one at a time over the target {}",
        if a::on() { "LARP_MIPS_NOWAIT on" } else { "LARP_MIPS_NOWAIT off" },
        s.made[0],
        s.made[1] as f64 / 1e3,
        c[a::AHEAD],
        c[a::AHEAD_US] as f64 / 1e3,
        c[a::AHEAD_LONGEST] as f64 / 1e3,
        c[a::FOUND],
        c[a::ON_SEND],
        c[a::ON_SEND_US] as f64 / 1e3,
        c[a::ON_SEND_LONGEST] as f64 / 1e3,
        c[a::SHOWN_FIRST],
        c[a::GATED],
    )
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn the_switch_reads_one_or_two_budgets() {
        assert_eq!(parse(None), Some((1_500, 6_000)));
        assert_eq!(parse(Some("")), Some((1_500, 6_000)));
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some(" off ")), None);
        assert_eq!(parse(Some("2")), Some((2_000, 8_000)));
        assert_eq!(parse(Some("1.5,3")), Some((1_500, 3_000)));
        assert_eq!(parse(Some("2,1")), Some((2_000, 2_000)));
        assert_eq!(parse(Some("x")), Some((1_500, 6_000)));
    }
}
