//! womm dag: a counter that changes nothing, `LARP_DAG_STATS`
//! (runtime only; on unless `0`). It asks how much a dependency graph of the title's commands
//! would buy before anyone builds one: per title command a read set and a write set, as
//! ranges of title memory, and per title barrier call the ranges it names.
//!
//! - Draws and dispatches: at `draw::State::bind`, the program's used resources resolved
//!   through the root tables and root views (plus targets, depth, vertex and index buffers,
//!   an indirect execution's records). A command is **open** when its program picks views
//!   from the heap by a computed index, reads title memory by address, traces structures, or
//!   an entry it names does not resolve to a view.
//! - Copies and resolves: their two sides; clears: their texture, written.
//! - Barrier calls: the title's entries (`barriers::title_groups`, legacy UAV/aliasing
//!   entries); a buffer entry is the buffer's bytes, a texture entry the texture's first
//!   byte (a placed view of it names the same byte). An entry with no resource names all.
//! - Full stops: the title's pipeline wait, the layer's own waits, value writes, query ends,
//!   ray-tracing builds, the list's end.
//!
//! Per sampled host list it follows the stream:
//! - a barrier call **slides** past each following command none of whose sets meets what the
//!   call names (and that is not open), until one does, a full stop or the list's end;
//! - a dispatch is **independent** when no draw (or copy) between the barrier calls that
//!   name what it touches on either side conflicts with it (write against read or write).
//!
//! Cost: only one host list in `interval` is followed (the interval adapts so that the
//! followed lists cost under ~0.1 ms of CPU a frame; `LARP_DAG_STATS=<n>`, n >= 2, fixes it);
//! every other list costs a thread-local look and a count per call. Per-frame numbers are
//! the sampled shares times exact counts of all lists.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Command kinds.
pub(crate) const DRAW: usize = 0;
pub(crate) const DISPATCH: usize = 1;
pub(crate) const COPY: usize = 2;
pub(crate) const OTHER: usize = 3;
const KINDS: usize = 4;

/// Why a command is open (bits).
pub(crate) const OPEN_PICK: u8 = 1;
pub(crate) const OPEN_MEMORY: u8 = 2;
pub(crate) const OPEN_RT: u8 = 4;
pub(crate) const OPEN_UNRESOLVED: u8 = 8;
const REASONS: [&str; 4] = ["heap pick", "memory by address", "ray tracing", "entry not resolved"];

/// Why a full stop.
pub(crate) const STOP_TITLE_WAIT: usize = 0;
pub(crate) const STOP_LAYER_WAIT: usize = 1;
pub(crate) const STOP_VALUE_WRITE: usize = 2;
pub(crate) const STOP_QUERY: usize = 3;
pub(crate) const STOP_RT_BUILD: usize = 4;
const STOPS: usize = 5;

type R = (u64, u64);
const ALL: R = (0, u64::MAX);
/// A placed buffer view's bytes when its size is not read: 64 KiB from its address.
const SPAN: u64 = 64 << 10;
/// The most commands a barrier call is followed past.
const MOST_SLIDE: u32 = 64;
/// The most barrier calls followed at once, and ranges remembered per window.
const MOST_PENDING: usize = 32;
const MOST_WINDOW: usize = 1024;

/// `LARP_DAG_STATS`: unset = on with an adapting interval; `0`/off = off; a number >= 2 fixes
/// the interval.
fn config() -> (bool, u32) {
    static C: OnceLock<(bool, u32)> = OnceLock::new();
    *C.get_or_init(|| {
        let v = std::env::var("LARP_DAG_STATS").ok().map(|v| v.trim().to_ascii_lowercase());
        match v.as_deref() {
            Some("0" | "off" | "false") => (false, 0),
            Some(n) => match n.parse::<u32>() {
                Ok(n) if n >= 2 => (true, n),
                _ => (true, 0),
            },
            None => (true, 0),
        }
    })
}

#[inline]
pub(crate) fn on() -> bool {
    config().0
}

/// One host list in this many is followed.
static INTERVAL: AtomicU32 = AtomicU32::new(32);
static NEXT: AtomicU64 = AtomicU64::new(0);

/// Exact counts over all lists (flushed from the threads at each list switch).
static T_CMDS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static T_BARRIERS: AtomicU64 = AtomicU64::new(0);
static T_LISTS: AtomicU64 = AtomicU64::new(0);

/// Followed lists' counts.
#[derive(Default, Clone, Copy)]
struct Sample {
    lists: u64,
    cmds: [u64; KINDS],
    open: [u64; KINDS],
    reasons: [u64; 4],
    barriers: u64,
    slid: u64,
    slid_sum: u64,
    /// Where a barrier call stopped: a command it meets, an open command, a full stop, the
    /// list's end, the follow limits.
    stop_meet: u64,
    stop_open: u64,
    stop_full: u64,
    stop_end: u64,
    stop_limit: u64,
    stops: [u64; STOPS],
    /// Dispatches in lists with draws: all, open, independent; in lists without: all, independent.
    disp_mixed: u64,
    disp_mixed_open: u64,
    disp_mixed_free: u64,
    disp_pure: u64,
    disp_pure_free: u64,
    window_full: u64,
    ns: u64,
}

impl Sample {
    fn add(&mut self, o: &Sample) {
        self.lists += o.lists;
        for i in 0..KINDS {
            self.cmds[i] += o.cmds[i];
            self.open[i] += o.open[i];
        }
        for i in 0..4 {
            self.reasons[i] += o.reasons[i];
        }
        for i in 0..STOPS {
            self.stops[i] += o.stops[i];
        }
        self.barriers += o.barriers;
        self.slid += o.slid;
        self.slid_sum += o.slid_sum;
        self.stop_meet += o.stop_meet;
        self.stop_open += o.stop_open;
        self.stop_full += o.stop_full;
        self.stop_end += o.stop_end;
        self.stop_limit += o.stop_limit;
        self.disp_mixed += o.disp_mixed;
        self.disp_mixed_open += o.disp_mixed_open;
        self.disp_mixed_free += o.disp_mixed_free;
        self.disp_pure += o.disp_pure;
        self.disp_pure_free += o.disp_pure_free;
        self.window_full += o.window_full;
        self.ns += o.ns;
    }
}

static SAMPLE: std::sync::Mutex<Sample> = std::sync::Mutex::new(Sample {
    lists: 0,
    cmds: [0; KINDS],
    open: [0; KINDS],
    reasons: [0; 4],
    barriers: 0,
    slid: 0,
    slid_sum: 0,
    stop_meet: 0,
    stop_open: 0,
    stop_full: 0,
    stop_end: 0,
    stop_limit: 0,
    stops: [0; STOPS],
    disp_mixed: 0,
    disp_mixed_open: 0,
    disp_mixed_free: 0,
    disp_pure: 0,
    disp_pure_free: 0,
    window_full: 0,
    ns: 0,
});

/// One command's sets, filled by its caller.
#[derive(Default)]
pub(crate) struct Sets {
    reads: Vec<R>,
    writes: Vec<R>,
    open: u8,
}

impl Sets {
    #[inline]
    pub(crate) fn read(&mut self, at: u64, len: u64) {
        if at != 0 {
            self.reads.push((at, at.saturating_add(len.max(1))));
        }
    }
    #[inline]
    pub(crate) fn write(&mut self, at: u64, len: u64) {
        if at != 0 {
            self.writes.push((at, at.saturating_add(len.max(1))));
        }
    }
    /// A title resource (texture or buffer), whole.
    pub(crate) fn resource(&mut self, this: usize, write: bool) {
        if let Some((at, len)) = memory(this) {
            if write { self.write(at, len) } else { self.read(at, len) }
        }
    }
    /// `len` bytes from `offset` of title buffer `this`.
    pub(crate) fn part(&mut self, this: usize, offset: u64, len: u64, write: bool) {
        if let Some((at, size)) = memory(this) {
            let from = offset.min(size);
            let len = len.min(size - from);
            if write { self.write(at + from, len) } else { self.read(at + from, len) }
        }
    }
    pub(crate) fn open(&mut self, why: u8) {
        self.open |= why;
    }
    /// The view at descriptor `handle` (a table entry): its resource or bytes, read or (an
    /// unordered view) written; open if no view is there.
    pub(crate) fn view(&mut self, handle: u64) {
        use crate::descriptor::View;
        match crate::descriptor::view(handle) {
            Some(View::Constant(at, size)) => self.read(at, u64::from(size)),
            Some(View::Shader(r, _)) => self.resource(r, false),
            Some(View::Unordered(r, _, _)) => self.resource(r, true),
            Some(View::Placed(unordered, resource, desc)) => {
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = if resource[0] == 1 { SPAN } else { 1 };
                if unordered { self.write(at, len) } else { self.read(at, len) }
            }
            Some(View::Sampler(_) | View::ConsoleSampler(_)) => {}
            None => self.open(OPEN_UNRESOLVED),
        }
    }
    fn clear(&mut self) {
        self.reads.clear();
        self.writes.clear();
        self.open = 0;
    }
}

/// The title memory a live title resource lies in: a buffer's bytes, a texture's first byte.
fn memory(this: usize) -> Option<(u64, u64)> {
    crate::resource::memory_of(this as crate::object::This)
}

fn meets(a: R, b: R) -> bool {
    a.0 < b.1 && b.0 < a.1
}

fn any_meets(a: &[R], b: &[R]) -> bool {
    a.iter().any(|&x| b.iter().any(|&y| meets(x, y)))
}

/// A barrier call being followed: its ranges in `ranges[from..to]`, the commands passed.
struct Pend {
    from: u32,
    to: u32,
    slid: u32,
}

#[derive(Default)]
struct Follow {
    sample: Sample,
    pending: Vec<Pend>,
    ranges: Vec<R>,
    /// Ranges draws and copies touched since the barrier calls that named them (write flag).
    drawn: Vec<(R, bool)>,
    /// Ranges dispatches touched since the barrier calls that named them (write flag, the
    /// dispatch's place in `dispatches`).
    dispatched: Vec<(R, bool, u32)>,
    /// Per dispatch: open, conflicting with graphics work.
    dispatches: Vec<(bool, bool)>,
    had_draw: bool,
}

impl Follow {
    fn reset(&mut self) {
        self.sample = Sample::default();
        self.pending.clear();
        self.ranges.clear();
        self.drawn.clear();
        self.dispatched.clear();
        self.dispatches.clear();
        self.had_draw = false;
    }

    fn stop_all(&mut self, why: usize) {
        for p in self.pending.drain(..) {
            if p.slid > 0 {
                self.sample.slid += 1;
                self.sample.slid_sum += u64::from(p.slid);
            }
            self.sample.stop_full += 1;
            self.sample.stops[why] += 1;
        }
        self.ranges.clear();
        self.drawn.clear();
        self.dispatched.clear();
    }

    fn end(&mut self) {
        for p in self.pending.drain(..) {
            if p.slid > 0 {
                self.sample.slid += 1;
                self.sample.slid_sum += u64::from(p.slid);
            }
            self.sample.stop_end += 1;
        }
        for &(open, dependent) in &self.dispatches {
            if self.had_draw {
                self.sample.disp_mixed += 1;
                self.sample.disp_mixed_open += u64::from(open);
                self.sample.disp_mixed_free += u64::from(!open && !dependent);
            } else {
                self.sample.disp_pure += 1;
                self.sample.disp_pure_free += u64::from(!open && !dependent);
            }
        }
        self.sample.lists += 1;
        SAMPLE.lock().unwrap_or_else(|e| e.into_inner()).add(&self.sample);
        self.reset();
    }

    fn barrier(&mut self, named: &[R]) {
        self.sample.barriers += 1;
        if self.pending.len() >= MOST_PENDING {
            let p = self.pending.remove(0);
            if p.slid > 0 {
                self.sample.slid += 1;
                self.sample.slid_sum += u64::from(p.slid);
            }
            self.sample.stop_limit += 1;
        }
        if self.pending.is_empty() {
            self.ranges.clear();
        } else if self.ranges.len() > 4 * MOST_WINDOW {
            // Kept only for the calls still followed.
            let old = std::mem::take(&mut self.ranges);
            for p in &mut self.pending {
                let from = self.ranges.len() as u32;
                self.ranges.extend_from_slice(&old[p.from as usize..p.to as usize]);
                (p.from, p.to) = (from, self.ranges.len() as u32);
            }
        }
        let from = self.ranges.len() as u32;
        self.ranges.extend_from_slice(named);
        self.pending.push(Pend { from, to: self.ranges.len() as u32, slid: 0 });
        // What the call names is ordered from here: out of both windows.
        if named.contains(&ALL) {
            self.drawn.clear();
            self.dispatched.clear();
        } else {
            self.drawn.retain(|&(r, _)| r == ALL || !named.iter().any(|&n| meets(n, r)));
            self.dispatched.retain(|&(r, _, _)| !named.iter().any(|&n| meets(n, r)));
        }
    }

    fn command(&mut self, kind: usize, s: &Sets) {
        self.sample.cmds[kind] += 1;
        let open = s.open != 0;
        if open {
            self.sample.open[kind] += 1;
            for (i, n) in self.sample.reasons.iter_mut().enumerate() {
                *n += u64::from(s.open >> i & 1);
            }
        }
        let touches = !s.reads.is_empty() || !s.writes.is_empty();
        // Barrier calls being followed.
        let ranges = &self.ranges;
        let sample = &mut self.sample;
        self.pending.retain_mut(|p| {
            let named = &ranges[p.from as usize..p.to as usize];
            let stop = if open {
                sample.stop_open += 1;
                true
            } else if touches && (named.contains(&ALL) || any_meets(named, &s.reads) || any_meets(named, &s.writes)) {
                sample.stop_meet += 1;
                true
            } else {
                p.slid += 1;
                if p.slid >= MOST_SLIDE {
                    sample.stop_limit += 1;
                    true
                } else {
                    false
                }
            };
            if stop && p.slid > 0 {
                sample.slid += 1;
                sample.slid_sum += u64::from(p.slid);
            }
            !stop
        });
        if kind == DISPATCH {
            let at = self.dispatches.len() as u32;
            let mut dependent = false;
            if !open {
                dependent = self.drawn.iter().any(|&(r, w)| {
                    s.writes.iter().any(|&x| meets(x, r)) || (w && s.reads.iter().any(|&x| meets(x, r)))
                });
                if self.dispatched.len() + s.reads.len() + s.writes.len() > MOST_WINDOW {
                    self.sample.window_full += 1;
                    for d in &self.dispatched {
                        self.dispatches[d.2 as usize].1 = true;
                    }
                    self.dispatched.clear();
                }
                self.dispatched.extend(s.reads.iter().map(|&r| (r, false, at)));
                self.dispatched.extend(s.writes.iter().map(|&r| (r, true, at)));
            }
            self.dispatches.push((open, dependent));
        } else {
            self.had_draw |= kind == DRAW;
            if open {
                for d in &self.dispatched {
                    self.dispatches[d.2 as usize].1 = true;
                }
                self.dispatched.clear();
                // Until a call that names all: every later dispatch meets it.
                self.drawn.push((ALL, true));
            } else {
                for &(r, w, at) in &self.dispatched {
                    if s.writes.iter().any(|&x| meets(x, r)) || (w && s.reads.iter().any(|&x| meets(x, r))) {
                        self.dispatches[at as usize].1 = true;
                    }
                }
                if self.drawn.len() + s.reads.len() + s.writes.len() > MOST_WINDOW {
                    // Too many to keep: what follows is taken as meeting it.
                    self.sample.window_full += 1;
                    self.drawn.clear();
                    self.drawn.push((ALL, true));
                } else {
                    self.drawn.extend(s.reads.iter().map(|&r| (r, false)));
                    self.drawn.extend(s.writes.iter().map(|&r| (r, true)));
                }
            }
        }
    }
}

#[derive(Default)]
struct Thread {
    /// The host list this thread records into (its address), whether it is followed.
    list: usize,
    followed: bool,
    cmds: [u32; KINDS],
    barriers: u32,
    /// Reads noted ahead of the next command (an indirect execution's records).
    ahead: Vec<R>,
    sets: Sets,
    named: Vec<R>,
    follow: Follow,
}

impl Thread {
    fn flush(&mut self) {
        for (i, n) in self.cmds.iter_mut().enumerate() {
            if *n != 0 {
                T_CMDS[i].fetch_add(u64::from(std::mem::take(n)), Ordering::Relaxed);
            }
        }
        if self.barriers != 0 {
            T_BARRIERS.fetch_add(u64::from(std::mem::take(&mut self.barriers)), Ordering::Relaxed);
        }
    }

    /// Switches to `list`: the last one's counts flushed and its following ended.
    #[inline]
    fn at(&mut self, list: usize) {
        if self.list == list {
            return;
        }
        self.flush();
        if self.followed {
            self.follow.end();
        }
        self.list = list;
        T_LISTS.fetch_add(1, Ordering::Relaxed);
        let interval = u64::from(INTERVAL.load(Ordering::Relaxed).max(1));
        self.followed = NEXT.fetch_add(1, Ordering::Relaxed) % interval == 0;
        self.ahead.clear();
    }
}

thread_local! {
    static T: RefCell<Thread> = RefCell::new(Thread::default());
}

fn key(list: &crate::host::HostList) -> usize {
    std::ptr::from_ref(list) as usize
}

/// A command of `kind` on `list`: counted; on a followed list its sets are filled by `fill`
/// and followed.
#[inline]
pub(crate) fn command(list: &crate::host::HostList, kind: usize, fill: impl FnOnce(&mut Sets)) {
    if !on() {
        return;
    }
    T.with_borrow_mut(|t| {
        t.at(key(list));
        t.cmds[kind] += 1;
        if !t.followed {
            return;
        }
        let started = std::time::Instant::now();
        let mut sets = std::mem::take(&mut t.sets);
        sets.clear();
        sets.reads.append(&mut t.ahead);
        fill(&mut sets);
        t.follow.command(kind, &sets);
        t.sets = sets;
        t.follow.sample.ns += started.elapsed().as_nanos() as u64;
    });
}

/// Reads of the next command on `list` noted ahead of it (an indirect execution's records).
pub(crate) fn ahead(list: &crate::host::HostList, at: u64, len: u64) {
    if !on() {
        return;
    }
    T.with_borrow_mut(|t| {
        t.at(key(list));
        if t.followed && at != 0 {
            t.ahead.push((at, at.saturating_add(len.max(1))));
        }
    });
}

/// A barrier call of the title's on `list`: the ranges `fill` names (`ALL` for an entry with
/// no resource).
pub(crate) fn barrier(list: &crate::host::HostList, fill: impl FnOnce(&mut dyn FnMut(Option<(u64, u64)>))) {
    if !on() {
        return;
    }
    T.with_borrow_mut(|t| {
        t.at(key(list));
        t.barriers += 1;
        if !t.followed {
            return;
        }
        let started = std::time::Instant::now();
        let mut named = std::mem::take(&mut t.named);
        named.clear();
        fill(&mut |r| match r {
            Some((at, len)) => named.push((at, at.saturating_add(len.max(1)))),
            None => named.push(ALL),
        });
        if named.is_empty() {
            named.push(ALL);
        }
        t.follow.barrier(&named);
        t.named = named;
        t.follow.sample.ns += started.elapsed().as_nanos() as u64;
    });
}

/// The ranges of the title's barrier groups `(count, groups)` (`D3D12_BARRIER_GROUP`s of
/// buffer and texture entries), for [`barrier`].
pub(crate) fn title_groups(list: &crate::host::HostList, count: u32, groups: *const u8) {
    barrier(list, |out| {
        #[repr(C)]
        struct Group {
            kind: u32,
            count: u32,
            records: *const u8,
        }
        if groups.is_null() || count > 256 {
            return out(None);
        }
        // SAFETY: the title passes `count` groups (as `barriers::read` reads them).
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        for g in groups {
            if g.records.is_null() || g.count == 0 || g.count > 1024 {
                out(None);
                continue;
            }
            match g.kind {
                // Buffer entries (`D3D12_BUFFER_BARRIER`, 40 bytes): resource at 16, offset, size.
                2 => {
                    for i in 0..g.count as usize {
                        // SAFETY: the group holds `count` records of 40 bytes.
                        let (resource, offset, size) = unsafe {
                            let r = g.records.add(40 * i);
                            (r.add(16).cast::<usize>().read_unaligned(), r.add(24).cast::<u64>().read_unaligned(), r.add(32).cast::<u64>().read_unaligned())
                        };
                        match memory(resource) {
                            Some((at, len)) => {
                                let from = offset.min(len);
                                out(Some((at + from, size.min(len - from))));
                            }
                            None => out(None),
                        }
                    }
                }
                // Texture entries (`D3D12_TEXTURE_BARRIER`, 64 bytes): resource at 24.
                1 => {
                    for i in 0..g.count as usize {
                        // SAFETY: the group holds `count` records of 64 bytes.
                        let resource = unsafe { g.records.add(64 * i + 24).cast::<usize>().read_unaligned() };
                        match memory(resource) {
                            Some(r) => out(Some(r)),
                            None => out(None),
                        }
                    }
                }
                _ => out(None),
            }
        }
    });
}

/// A full stop on `list` (`STOP_*`): every barrier call followed ends there, both windows too.
pub(crate) fn full(list: &crate::host::HostList, why: usize) {
    if !on() {
        return;
    }
    T.with_borrow_mut(|t| {
        t.at(key(list));
        if t.followed {
            t.follow.stop_all(why);
        }
    });
}

/// `list` is closed: if this thread follows it, its following ends.
pub(crate) fn closed(list: &crate::host::HostList) {
    if !on() {
        return;
    }
    T.with_borrow_mut(|t| {
        if t.list == key(list) {
            t.flush();
            if t.followed {
                t.follow.end();
            }
            t.list = 0;
            t.followed = false;
        }
    });
}

static LINES: AtomicU64 = AtomicU64::new(0);

/// The 5-s line (`frames` frames since the last).
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let s = std::mem::take(&mut *SAMPLE.lock().unwrap_or_else(|e| e.into_inner()));
    let cmds: [f64; KINDS] = std::array::from_fn(|i| T_CMDS[i].swap(0, Ordering::Relaxed) as f64);
    let barriers = T_BARRIERS.swap(0, Ordering::Relaxed) as f64;
    let lists = T_LISTS.swap(0, Ordering::Relaxed) as f64;
    let interval = INTERVAL.load(Ordering::Relaxed);
    let cost = s.ns as f64 / 1e6 / frames;
    // Keep the followed lists under ~0.1 ms of CPU a frame.
    if config().1 >= 2 {
        INTERVAL.store(config().1, Ordering::Relaxed);
    } else if cost > 0.1 && interval < 4096 {
        INTERVAL.store(interval * 2, Ordering::Relaxed);
    } else if cost < 0.03 && interval > 16 && s.lists > 0 {
        INTERVAL.store(interval / 2, Ordering::Relaxed);
    }
    LINES.fetch_add(1, Ordering::Relaxed);
    let share = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f64 / b as f64 };
    let per = |x: f64| x / frames;
    let all_cmds: u64 = s.cmds.iter().sum();
    let open: u64 = s.open.iter().sum();
    let open_share = share(open, all_cmds);
    let slid_frame = per(barriers) * share(s.slid, s.barriers);
    let disp_frame = per(cmds[DISPATCH]);
    let disp_all = s.disp_mixed + s.disp_pure;
    let free_frame = disp_frame * share(s.disp_mixed_free, disp_all);
    let mut reasons = String::new();
    for (i, n) in s.reasons.iter().enumerate() {
        if *n > 0 {
            reasons.push_str(&format!("{} {:.0}%, ", REASONS[i], 100.0 * share(*n, all_cmds)));
        }
    }
    let decision = if s.barriers < 50 || all_cmds < 500 {
        "too few followed yet"
    } else if open_share >= 0.30 {
        "stop: open commands >= 30%"
    } else if slid_frame >= 150.0 {
        "GO: >= 150 barrier calls a frame slide"
    } else {
        "barriers below 150; compute needs card time (LARP_CARD_TIMES) for the 1.5 ms rule"
    };
    tracing::info!(
        "dag stats (LARP_DAG_STATS, 5 s, per frame; {:.0} of {:.0} host lists followed, one in {interval}, cost {cost:.3} ms \
         CPU/frame): barrier calls {:.0}, of them sliding past >= 1 command {slid_frame:.0} ({:.0}%, {:.1} commands on \
         average; stops: met {:.0}%, open {:.0}%, full {:.0}%, list end {:.0}%, limit {:.0}%); dispatches {disp_frame:.0} \
         ({:.0}% in lists with draws), independent of the draws around them {free_frame:.0} ({:.0}% of those in lists \
         with draws; {:.0}% open there), in lists without draws {:.0}% free; commands draws {:.0} dispatches {:.0} \
         copies {:.0} other {:.0}, open {:.1}% (draws {:.1}%, dispatches {:.1}%; {reasons}full stops a list: title waits \
         {:.1}, layer waits {:.1}, value writes {:.1}, queries {:.1}, RT builds {:.1}; windows overflowed {}); decision: {decision}",
        s.lists,
        lists,
        per(barriers),
        100.0 * share(s.slid, s.barriers),
        share(s.slid_sum, s.slid),
        100.0 * share(s.stop_meet, s.barriers),
        100.0 * share(s.stop_open, s.barriers),
        100.0 * share(s.stop_full, s.barriers),
        100.0 * share(s.stop_end, s.barriers),
        100.0 * share(s.stop_limit, s.barriers),
        100.0 * share(s.disp_mixed, disp_all),
        100.0 * share(s.disp_mixed_free, s.disp_mixed),
        100.0 * share(s.disp_mixed_open, s.disp_mixed),
        100.0 * share(s.disp_pure_free, s.disp_pure),
        per(cmds[DRAW]),
        per(cmds[DISPATCH]),
        per(cmds[COPY]),
        per(cmds[OTHER]),
        100.0 * open_share,
        100.0 * share(s.open[DRAW], s.cmds[DRAW]),
        100.0 * share(s.open[DISPATCH], s.cmds[DISPATCH]),
        s.stops[STOP_TITLE_WAIT] as f64 / s.lists.max(1) as f64,
        s.stops[STOP_LAYER_WAIT] as f64 / s.lists.max(1) as f64,
        s.stops[STOP_VALUE_WRITE] as f64 / s.lists.max(1) as f64,
        s.stops[STOP_QUERY] as f64 / s.lists.max(1) as f64,
        s.stops[STOP_RT_BUILD] as f64 / s.lists.max(1) as f64,
        s.window_full,
    );
}

/// For the start-up pieces line.
pub(crate) fn piece() -> String {
    match config() {
        (false, _) => "LARP_DAG_STATS off".to_owned(),
        (true, 0) => "LARP_DAG_STATS on (one list in 16-4096 followed, adapting)".to_owned(),
        (true, n) => format!("LARP_DAG_STATS on (one list in {n} followed)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sets(reads: &[R], writes: &[R], open: u8) -> Sets {
        Sets { reads: reads.to_vec(), writes: writes.to_vec(), open }
    }

    #[test]
    fn a_barrier_slides_until_a_command_meets_it() {
        let mut f = Follow::default();
        f.barrier(&[(100, 200)]);
        f.command(DRAW, &sets(&[(0, 50)], &[(300, 400)], 0));
        f.command(DRAW, &sets(&[(150, 160)], &[], 0));
        assert!(f.pending.is_empty());
        assert_eq!((f.sample.slid, f.sample.slid_sum, f.sample.stop_meet), (1, 1, 1));
        f.barrier(&[ALL]);
        f.command(DRAW, &sets(&[(1, 2)], &[], 0));
        assert_eq!((f.sample.slid, f.sample.stop_meet), (1, 2));
        f.barrier(&[(100, 200)]);
        f.command(DISPATCH, &sets(&[], &[], OPEN_PICK));
        assert_eq!(f.sample.stop_open, 1);
    }

    #[test]
    fn a_dispatch_is_independent_unless_a_draw_in_its_window_conflicts() {
        let mut f = Follow::default();
        f.command(DRAW, &sets(&[(0, 10)], &[(1000, 1001)], 0));
        // Writes what no draw touches, reads what a draw only read: free.
        f.command(DISPATCH, &sets(&[(0, 10)], &[(500, 600)], 0));
        // Reads what a draw wrote: dependent.
        f.command(DISPATCH, &sets(&[(1000, 1001)], &[(700, 800)], 0));
        // Writes what a later draw reads: dependent.
        f.command(DISPATCH, &sets(&[], &[(900, 950)], 0));
        f.command(DRAW, &sets(&[(940, 941)], &[], 0));
        // A barrier naming the draw's target orders it: the next reader is free.
        f.barrier(&[(1000, 1001)]);
        f.command(DISPATCH, &sets(&[(1000, 1001)], &[(2000, 2100)], 0));
        assert_eq!(f.dispatches, vec![(false, false), (false, true), (false, true), (false, false)]);
        f.end();
    }
}
