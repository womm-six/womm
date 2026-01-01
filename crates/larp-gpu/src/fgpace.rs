//! The order and the times frame generation's pictures are shown in
//! (`crate::dlssfg`), apart from the card and the window: what waits to be
//! shown, and what the thread that shows the pictures does next. Nothing
//! here names a host object, and the clock is the caller's, so the tests
//! run the whole of it on any machine, over frames a card never ran.
//!
//! A frame's pictures are the frames generated before the title's own
//! picture, then that picture. They wait in the order they are shown in.
//! With one set of pictures a frame's pictures have to be shown before the
//! title's next present, which writes them again; with two sets, taken in
//! turn, until the present after that (`crate::dlssfg`'s `picture_sets`).

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// One of our pictures to show.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Shown {
    Generated(usize),
    Kept,
}

/// The title's frame a picture of ours is of: its count among the frames
/// our lists ran for, and the set of our pictures it is in.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub(crate) struct Frame {
    pub(crate) number: u64,
    pub(crate) set: usize,
}

/// A picture that waits to be shown: its time, which it is, and its frame.
pub(crate) type Waits = (Instant, Shown, Frame);

/// A late pacer cannot display pictures at deadlines already passed.
/// (What [`next`] does where every generation has run; its tests' model.)
/// Keep the newest one due, but never skip the title's own picture.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn take_due(waiting: &mut VecDeque<Waits>, now: Instant) -> Option<(Shown, Frame, u64)> {
    let mut skipped = 0;
    while let Some(&(at, shown, frame)) = waiting.front() {
        if at > now { break; }
        waiting.pop_front();
        if shown == Shown::Kept || waiting.front().is_none_or(|&(next, _, _)| next > now) {
            return Some((shown, frame, skipped));
        }
        skipped += 1;
    }
    None
}

/// Maximum fence-wait / schedule-shift budget for the pacer's anchor with
/// one set of pictures.
///
/// A present queues `Shown::Kept` at `interval * each / (each + 1)` after the
/// title's present, and the pacer adds the anchor shift to every waiting entry.
/// Capping the shift at `interval / (each + 1)` minus a small margin keeps
/// `Kept` strictly ahead of the next title present at 2x, 3x, and 4x.
pub(crate) fn anchor_wait_cap(interval: Duration, each: u32) -> Duration {
    let slot = interval / (each.max(1) + 1);
    let margin = Duration::from_millis(1).min(slot / 4);
    slot.saturating_sub(margin)
}

/// Maximum fence-wait / schedule-shift budget for a frame's anchor with two
/// sets of pictures, taken in turn: the frame's set is written again at the
/// title's present after the next, about two intervals after its own, and
/// everything of the frame that still waits then is let go (its own picture
/// shown at once, late). The frame's own picture is due `each` steps after
/// its first generated one: a shift of up to two intervals less those steps
/// (less half a step, for the next two frames coming a little sooner than
/// the interval says) still shows it before that present.
pub(crate) fn reuse_wait_cap(interval: Duration, each: u32) -> Duration {
    let step = interval / (each.max(1) + 1);
    let margin = step / 2;
    (interval * 2).saturating_sub(step * each.max(1)).saturating_sub(margin)
}

/// The first generated picture of a frame, until the card has made it: the
/// lane of the list that makes it there to show (the list that shows it,
/// or where it waits with the others the list that generates it), that
/// lane's fence's value behind the list, the title's present, and the
/// frame's count. The frame's pictures that wait are shown at their steps
/// from when it is made, not from the present.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Anchor {
    pub(crate) lane: usize,
    pub(crate) value: u64,
    pub(crate) since: Instant,
    pub(crate) number: u64,
}

/// The lists that generated a set's pictures, each by its lane and its
/// lane's fence's value behind it: the first frame's, and the others' (the
/// same list unless the generation ran in two).
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub(crate) struct Made {
    pub(crate) first: (usize, u64),
    pub(crate) rest: (usize, u64),
}

impl Made {
    /// The list that generated `shown` (for the title's own picture, which
    /// no list generates, the last generation's: not used).
    pub(crate) fn of(&self, shown: Shown) -> (usize, u64) {
        if shown == Shown::Generated(0) { self.first } else { self.rest }
    }
}

/// What the thread that shows the pictures does next ([`next`]).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Next {
    /// This picture is shown now; `skipped` generated ones before it were
    /// past their times and are let go.
    Show { shown: Shown, frame: Frame, skipped: u64 },
    /// Nothing to show yet: until this time at the latest (none: until a
    /// present), or until the card has reached this lane's fence's value.
    Wait { until: Option<Instant>, fence: Option<(usize, u64)> },
}

/// A frame's steps started ([`next`]): whether the card had made its first
/// generated picture or the wait for it was given up, the title's present,
/// and how long after it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Anchored {
    pub(crate) made: bool,
    pub(crate) since: Instant,
    pub(crate) took: Duration,
}

/// One step of the thread that shows the pictures, at `now`. `finished`:
/// the value of each lane's fence the card has reached; `made`: by set,
/// the lists that generated its pictures; `show_lane`: the lane the
/// pictures' lists run on; `cap`: how long a frame's first generated
/// picture is waited for before its steps start without it, and the most
/// the frame's pictures move by.
///
/// Only what is in front is acted on, so the pictures keep their order:
///
/// - a frame's steps start when the card has made its first generated
///   picture ([`Anchor`]) or `cap` after its present: its pictures then
///   move by the time that took, and none of them is shown before;
/// - of the pictures that are due, the newest one the card has generated
///   is shown and the generated ones before it are let go; the title's own
///   picture is never passed over. A generated picture whose generation
///   ran on another lane than the pictures' is not shown before the card
///   has run that generation: it is waited for, until the frame's own
///   picture is due at the latest.
///
/// Each frame that waits has an anchor of its own (`anchors`, in the
/// frames' order; [`presented`]): they start in that order, a frame's only
/// once the one before it has. `gap`: a frame's first picture is shown no
/// sooner than this after the frame before's own picture that still waits
/// (its steps then start that much later, within `cap`); zero: as soon as
/// the card has made it.
pub(crate) fn next(
    waiting: &mut VecDeque<Waits>,
    anchors: &mut VecDeque<Anchor>,
    now: Instant,
    finished: &[u64],
    made: &[Made],
    show_lane: usize,
    cap: Duration,
    gap: Duration,
) -> (Next, Vec<Anchored>) {
    let mut until: Option<Instant> = None;
    let mut fence: Option<(usize, u64)> = None;
    let mut anchored = Vec::new();
    let sooner = |until: &mut Option<Instant>, at: Instant| *until = Some(until.map_or(at, |u| u.min(at)));
    while let Some(&a) = anchors.front() {
        let there = finished[a.lane] >= a.value;
        let took = now.saturating_duration_since(a.since);
        if there || took >= cap {
            anchors.pop_front();
            anchored.push(Anchored { made: there, since: a.since, took });
            // Not sooner than `gap` after the own picture of a frame before
            // it that still waits (whose own steps have started: the
            // anchors start in order).
            let before = waiting.iter().filter(|w| w.1 == Shown::Kept && w.2.number < a.number).map(|w| w.0).max();
            let after = before.map_or(Duration::ZERO, |kept| (kept + gap).saturating_duration_since(a.since));
            let shift = took.max(after).min(cap);
            for (at, _, frame) in waiting.iter_mut() {
                if frame.number == a.number {
                    *at += shift;
                }
            }
        } else {
            sooner(&mut until, a.since + cap);
            fence = Some((a.lane, a.value));
            break;
        }
    }
    let unstarted = anchors.front().map(|a| a.number);
    // Of the pictures that are due, from the front: the newest the card has
    // generated, or the title's own, which ends the look.
    let mut pick = None;
    let mut generating = None;
    for (place, &(at, shown, frame)) in waiting.iter().enumerate() {
        let started = unstarted.is_none_or(|n| frame.number < n);
        if at > now || !started {
            if place == 0 && at > now && started {
                sooner(&mut until, at);
            }
            break;
        }
        if shown == Shown::Kept {
            pick = Some(place);
            break;
        }
        let by = made[frame.set].of(shown);
        if by.0 != show_lane && finished[by.0] < by.1 {
            // (The frame's later generated pictures wait for the same
            // generation or its second list; its own picture may be due.)
            if place == 0 {
                generating = Some((by, frame));
            }
            continue;
        }
        pick = Some(place);
    }
    if let Some(place) = pick {
        waiting.drain(..place);
        if let Some((_, shown, frame)) = waiting.pop_front() {
            return (Next::Show { shown, frame, skipped: place as u64 }, anchored);
        }
    }
    if let Some((by, frame)) = generating {
        // Until the frame's own picture is due at the latest.
        let own = waiting.iter().find(|(_, shown, of)| *shown == Shown::Kept && of.number == frame.number).map(|w| w.0);
        sooner(&mut until, own.unwrap_or(now + Duration::from_millis(2)));
        fence = Some(by);
    }
    (Next::Wait { until, fence }, anchored)
}

/// The title presented `frame`, which was generated to: its pictures wait
/// from `now`, `step` apart, the title's own last. `first_waits`: the first
/// generated picture waits with the others, due at once (else the caller
/// has shown it). `anchored_by`: the frame's steps start when the card has
/// reached this lane's fence's value ([`Anchor`]); none: at `now`.
///
/// `per_frame`: the frame's anchor joins those of the frames before it that
/// have not started; else it takes their place (as one anchor did: a frame
/// whose first picture was not made by the next present then keeps its
/// unmoved times, and its generated pictures are mostly let go).
pub(crate) fn presented(
    waiting: &mut VecDeque<Waits>,
    anchors: &mut VecDeque<Anchor>,
    now: Instant,
    frame: Frame,
    each: u32,
    step: Duration,
    first_waits: bool,
    anchored_by: Option<(usize, u64)>,
    per_frame: bool,
) {
    if first_waits {
        waiting.push_back((now, Shown::Generated(0), frame));
    }
    if !per_frame {
        anchors.clear();
    }
    if let Some((lane, value)) = anchored_by {
        anchors.push_back(Anchor { lane, value, since: now, number: frame.number });
    }
    for k in 1..each {
        waiting.push_back((now + step * k, Shown::Generated(k as usize), frame));
    }
    waiting.push_back((now + step * each, Shown::Kept, frame));
}

/// The pictures of set `only` are about to be written anew (`None`: nothing
/// may wait any longer): of what waits of those sets, the frames whose own
/// picture is to be shown now, in their order, and how many generated
/// pictures are let go. With one set that is everything that waits; with
/// two, the last frame's pictures go on waiting for their times.
pub(crate) fn catch_up(waiting: &mut VecDeque<Waits>, anchors: &mut VecDeque<Anchor>, only: Option<usize>) -> (Vec<Frame>, u64) {
    let (mut own, mut let_go) = (Vec::new(), 0);
    for (at, shown, frame) in std::mem::take(waiting) {
        if only.is_some_and(|set| set != frame.set) {
            waiting.push_back((at, shown, frame));
            continue;
        }
        // (The steps of a frame that is let go start nowhere.)
        anchors.retain(|a| a.number != frame.number);
        match shown {
            Shown::Generated(_) => let_go += 1,
            Shown::Kept => own.push(frame),
        }
    }
    if waiting.is_empty() {
        anchors.clear();
    }
    (own, let_go)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRAPHICS: usize = 0;
    const SHOWN: usize = 1;
    const EVALUATION: usize = 2;

    #[test]
    fn late_pacer_skips_only_superseded_generated_pictures() {
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let f = Frame::default();
        let batch = || VecDeque::from([(at(8), Shown::Generated(1), f), (at(16), Shown::Generated(2), f), (at(24), Shown::Kept, f)]);
        let mut q = batch();
        assert!(take_due(&mut q, at(7)).is_none());
        for (ms, want) in [(8, Shown::Generated(1)), (16, Shown::Generated(2)), (24, Shown::Kept)] {
            assert!(take_due(&mut q, at(ms)) == Some((want, f, 0)));
        }
        let mut q = batch();
        assert!(take_due(&mut q, at(17)) == Some((Shown::Generated(2), f, 1)));
        assert!(take_due(&mut q, at(24)) == Some((Shown::Kept, f, 0)));
        let mut q = batch();
        assert!(take_due(&mut q, at(40)) == Some((Shown::Kept, f, 2)));
        assert!(q.is_empty());
        // With two sets of pictures a frame's last pictures wait past the next
        // present: the title's own picture is shown before the next frame's
        // first generated one, each with its frame.
        let (older, newer) = (Frame { number: 6, set: 0 }, Frame { number: 7, set: 1 });
        let mut q = VecDeque::from([(at(8), Shown::Kept, older), (at(9), Shown::Generated(0), newer), (at(14), Shown::Generated(1), newer)]);
        assert!(take_due(&mut q, at(10)) == Some((Shown::Kept, older, 0)));
        assert!(take_due(&mut q, at(10)) == Some((Shown::Generated(0), newer, 0)));
        assert!(take_due(&mut q, at(10)).is_none());
    }

    #[test]
    fn clamp_free_anchor_wait_cap_keeps_kept_before_next_present() {
        for each in 1..=5u32 {
            let interval = Duration::from_millis(33);
            let cap = anchor_wait_cap(interval, each);
            let kept = interval * each / (each + 1) + cap;
            assert!(kept < interval, "{each}: {kept:?}");
        }
        // Concrete caps: 2x at 15 and 30 frames a second (a step less 1 ms), and 4x.
        assert_eq!(anchor_wait_cap(Duration::from_millis(66), 1), Duration::from_millis(32));
        assert_eq!(anchor_wait_cap(Duration::from_millis(34), 1), Duration::from_millis(16));
        assert_eq!(anchor_wait_cap(Duration::from_millis(64), 3), Duration::from_millis(15));
        // With two sets: until the present after next, less the frame's steps and half a step.
        // 4x at 56 frames a second: 2 x 17.8 - 3 x 4.45 - 2.225 = 20.025 ms.
        assert_eq!(reuse_wait_cap(Duration::from_micros(17_800), 3), Duration::from_micros(20_025));
        for each in 1..=5u32 {
            let interval = Duration::from_millis(20);
            let step = interval / (each + 1);
            let kept = reuse_wait_cap(interval, each) + step * each;
            assert!(kept < interval * 2 && kept > interval, "{each}: {kept:?}");
        }
    }

    /// A run of title frames over a card that is the limit: the title
    /// presents `behind` before the card has run the frame, the first
    /// frame's generation takes `first` from there and the others' `rest`
    /// (from the frame's end too). The pictures' lists run when they are
    /// sent (a queue of their own), `on_graphics`: or behind what the title
    /// sent before them, `backlog` later.
    struct Run {
        sets: usize,
        each: u32,
        /// Frame times, the card's lag at each present and the generation's times, in microseconds.
        frames: Vec<(u64, u64, u64, u64)>,
        show_lane: usize,
        evaluation: usize,
        backlog: u64,
        /// An anchor for each frame and the cap up to its set's reuse
        /// (`LARP_FG_PACE_EACH`); false: one anchor, the cap a frame.
        per_frame: bool,
    }

    #[derive(Debug)]
    struct Told {
        /// When each picture was in the window: microseconds from the start, which, its frame.
        shown: Vec<(u64, Shown, u64)>,
        let_go: u64,
        late: u64,
        /// A generated picture shown before the card had generated it.
        early: u64,
    }

    impl Run {
        fn go(&self) -> Told {
            let start = Instant::now();
            let us = |n: u64| Duration::from_micros(n);
            let (mut waiting, mut anchor) = (VecDeque::new(), VecDeque::new());
            let mut made = [Made::default(); 2];
            // The evaluation lane's fence: values and when the card reaches them.
            let mut generated: Vec<(u64, u64)> = Vec::new();
            let mut told = Told { shown: Vec::new(), let_go: 0, late: 0, early: 0 };
            let mut interval = us(self.frames[0].0);
            let mut presents = Vec::new();
            let mut at = 0;
            for &(time, ..) in &self.frames {
                presents.push(at);
                at += time;
            }
            let end = at + 200_000;
            let mut now = 0u64;
            let mut number = 0usize;
            let mut wake: Option<u64> = None;
            let mut watched: Option<(usize, u64)> = None;
            loop {
                // The next thing that happens: a present, the pacer's time, or the fence it watches.
                let present = presents.get(number).copied();
                let fence = watched.and_then(|(lane, value)| {
                    (lane == self.evaluation).then(|| generated.iter().find(|g| g.0 >= value).map(|g| g.1)).flatten()
                });
                let Some(then) = [present, wake, fence].into_iter().flatten().min() else { break };
                if then > end {
                    break;
                }
                now = now.max(then);
                // The value of each lane's fence the card has reached by `now`.
                let finished = |generated: &[(u64, u64)], now: u64| {
                    let mut f = [u64::MAX; 3];
                    f[self.evaluation] = generated.iter().filter(|g| g.1 <= now).map(|g| g.0).max().unwrap_or(0);
                    f
                };
                if present == Some(now) {
                    let (time, behind, first, rest) = self.frames[number];
                    let set = number % self.sets;
                    let (own, let_go) = catch_up(&mut waiting, &mut anchor, Some(set));
                    told.let_go += let_go;
                    for frame in own {
                        told.late += 1;
                        told.shown.push((now + self.backlog, Shown::Kept, frame.number));
                    }
                    if number > 0 {
                        interval = (interval + us(time)) / 2;
                    }
                    let frame = Frame { number: number as u64, set };
                    let values = (2 * number as u64 + 1, 2 * number as u64 + 2);
                    generated.push((values.0, now + behind + first));
                    generated.push((values.1, now + behind + rest));
                    made[set] = Made { first: (self.evaluation, values.0), rest: (self.evaluation, values.1) };
                    let first_waits = self.sets == 2 || (self.evaluation != GRAPHICS && self.show_lane == GRAPHICS);
                    assert!(first_waits, "the run models the pictures that wait for their generation");
                    presented(
                        &mut waiting,
                        &mut anchor,
                        start + us(now),
                        frame,
                        self.each,
                        interval / (self.each + 1),
                        first_waits,
                        Some(made[set].first),
                        self.per_frame,
                    );
                    number += 1;
                }
                // The pacer, until it waits.
                loop {
                    let cap = match (self.sets, self.per_frame) {
                        (2, true) => reuse_wait_cap(interval, self.each),
                        (2, false) => interval,
                        _ => anchor_wait_cap(interval, self.each),
                    };
                    let gap = if self.per_frame { interval / (self.each + 1) / 2 } else { Duration::ZERO };
                    let reached = finished(&generated, now);
                    let (step, _) = next(&mut waiting, &mut anchor, start + us(now), &reached, &made, self.show_lane, cap, gap);
                    match step {
                        Next::Show { shown, frame, skipped } => {
                            told.let_go += skipped;
                            if shown != Shown::Kept {
                                let by = made[frame.set].of(shown);
                                // (The set's lists may be a later frame's by now: then the frame is long generated.)
                                if reached[by.0] < by.1 && by.1 <= 2 * frame.number + 2 {
                                    told.early += 1;
                                }
                            }
                            told.shown.push((now + self.backlog, shown, frame.number));
                        }
                        Next::Wait { until, fence } => {
                            wake = until.map(|u| u.duration_since(start).as_micros() as u64).map(|u| u.max(now + 1));
                            watched = fence;
                            break;
                        }
                    }
                }
            }
            told
        }
    }

    /// The steps between the pictures in the window, microseconds, sorted.
    fn steps(told: &Told) -> Vec<u64> {
        let mut steps: Vec<u64> = told.shown.windows(2).map(|w| w[1].0.saturating_sub(w[0].0)).collect();
        steps.sort_unstable();
        steps
    }

    fn in_order(told: &Told) {
        let place = |shown: Shown| match shown {
            Shown::Generated(i) => i as u64,
            Shown::Kept => u64::MAX,
        };
        for w in told.shown.windows(2) {
            let (a, b) = ((w[0].2, place(w[0].1)), (w[1].2, place(w[1].1)));
            assert!(a < b, "a picture shown out of its order: {:?} then {:?}", w[0], w[1]);
            assert!(w[0].0 <= w[1].0, "time runs back: {:?} then {:?}", w[0], w[1]);
        }
    }

    /// What a measurement on the card found: frames 20.2 ms apart, the
    /// title's picture kept 11.5 ms after its present, the generation over
    /// 3.9 ms later.
    fn measured(frames: usize) -> Vec<(u64, u64, u64, u64)> {
        vec![(20_200, 11_500, 3_900, 3_900); frames]
    }

    #[test]
    fn one_set_with_the_generation_on_its_own_queue_lets_half_the_pictures_go() {
        // What the first build did, and what its run showed: 95.8 pictures/s
        // at 50.5 frames/s, two pictures a frame instead of four.
        // (With one set the next present lets every anchor go: an anchor a
        // frame changes nothing.)
        for per_frame in [false, true] {
            let run = Run { sets: 1, each: 3, frames: measured(200), show_lane: GRAPHICS, evaluation: EVALUATION, backlog: 0, per_frame };
            let told = run.go();
            in_order(&told);
            assert_eq!(told.early, 0);
            let shown = told.shown.len() as f64 / 200.0;
            assert!((1.9..=2.1).contains(&shown), "{shown} pictures a frame");
            assert!(told.let_go >= 390, "{} let go", told.let_go);
        }
    }

    #[test]
    fn two_sets_show_every_picture_a_step_apart() {
        for (show_lane, split, per_frame) in
            [(SHOWN, false, false), (SHOWN, true, false), (GRAPHICS, false, false), (SHOWN, false, true), (SHOWN, true, true), (GRAPHICS, false, true)]
        {
            let mut frames = measured(300);
            if split {
                for f in &mut frames {
                    f.2 = 1_500;
                }
            }
            let run = Run { sets: 2, each: 3, frames, show_lane, evaluation: EVALUATION, backlog: 0, per_frame };
            let told = run.go();
            in_order(&told);
            assert_eq!((told.let_go, told.late, told.early), (0, 0, 0), "{show_lane} {split}");
            assert_eq!(told.shown.len(), 300 * 4);
            // Every step is a quarter of the frame time (5.05 ms), to the microsecond's rounding.
            let steps = steps(&told);
            let (least, most) = (steps[1], steps[steps.len() - 2]);
            assert!(least >= 5_000 && most <= 5_100, "{show_lane} {split}: steps from {least} to {most} us");
        }
    }

    /// A small generator of numbers, the same on every run.
    fn noise(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    }

    #[test]
    fn two_sets_keep_the_order_and_every_picture_over_uneven_frames() {
        // Frame times from 18 to 24 ms, the card 8 to 12 ms behind at the
        // present, the generation 1.2 to 5 ms: as a pan over a busy spot.
        let mut seed = 7;
        let frames: Vec<_> = (0..2000)
            .map(|_| {
                let time = 18_000 + noise(&mut seed) % 6_000;
                let behind = 8_000 + noise(&mut seed) % 4_000;
                let first = 1_200 + noise(&mut seed) % 1_800;
                let rest = first + noise(&mut seed) % 2_000;
                (time, behind, first, rest)
            })
            .collect();
        for (show_lane, per_frame) in [(SHOWN, false), (GRAPHICS, false), (SHOWN, true), (GRAPHICS, true)] {
            let run = Run { sets: 2, each: 3, frames: frames.clone(), show_lane, evaluation: EVALUATION, backlog: 0, per_frame };
            let told = run.go();
            in_order(&told);
            assert_eq!(told.early, 0);
            // No picture is let go, and the title's own is never shown late.
            assert_eq!((told.let_go, told.late), (0, 0));
            assert_eq!(told.shown.len(), 2000 * 4);
            let steps = steps(&told);
            let (median, p99) = (steps[steps.len() / 2], steps[steps.len() * 99 / 100]);
            assert!((4_500..=6_500).contains(&median), "median step {median} us");
            assert!(p99 <= 14_000, "99th percentile step {p99} us");
        }
    }

    /// Light scenes as a play test had them: frames 16.5 to 19.5 ms apart
    /// (56 a second), the first generated picture made 10 to 22 ms after the
    /// present (median ~16 ms, 78 % of the frame), so that one frame in
    /// several is not made by the title's next present.
    fn light(frames: usize, seed: u64) -> Vec<(u64, u64, u64, u64)> {
        let mut seed = seed;
        (0..frames)
            .map(|_| {
                let time = 16_500 + noise(&mut seed) % 3_000;
                let behind = 8_000 + noise(&mut seed) % 8_000;
                let first = 2_000 + noise(&mut seed) % 4_000;
                (time, behind, first, first)
            })
            .collect()
    }

    #[test]
    fn an_anchor_a_frame_shows_the_pictures_one_anchor_let_go() {
        let frames = light(3000, 11);
        let made_late = frames.windows(2).filter(|w| w[0].1 + w[0].2 > w[0].0).count();
        assert!(made_late > 300, "the model has frames made after the next present: {made_late}");
        let mut told = [false, true].map(|per_frame| {
            let run = Run { sets: 2, each: 3, frames: frames.clone(), show_lane: SHOWN, evaluation: EVALUATION, backlog: 0, per_frame };
            let told = run.go();
            in_order(&told);
            assert_eq!(told.early, 0, "a picture shown before it was generated ({per_frame})");
            // Each frame's own picture is shown, once.
            let own: Vec<u64> = told.shown.iter().filter(|s| s.1 == Shown::Kept).map(|s| s.2).collect();
            assert_eq!(own, (0..3000).collect::<Vec<u64>>(), "an anchor a frame {per_frame}");
            told
        });
        let [one, each] = &mut told;
        let p99 = |told: &Told| {
            let steps = steps(told);
            steps[steps.len() * 99 / 100]
        };
        let (one_p99, each_p99) = (p99(one), p99(each));
        eprintln!(
            "one anchor: {} let go, {} late, p99 step {one_p99} us; an anchor a frame: {} let go, {} late, p99 step {each_p99} us",
            one.let_go, one.late, each.let_go, each.late
        );
        // One anchor: about two generated pictures let go for each frame whose anchor was lost.
        assert!(one.let_go > 300, "{} let go with one anchor", one.let_go);
        // An anchor a frame: under 1 % of the generated pictures let go, and no own picture late.
        assert!(each.let_go * 100 < 3000 * 3, "{} let go with an anchor a frame", each.let_go);
        assert_eq!(each.late, 0);
        assert!(each_p99 < one_p99, "p99 step {each_p99} us, one anchor's {one_p99} us");
        assert!(each_p99 <= 11_000, "p99 step {each_p99} us");
    }

    #[test]
    fn a_frame_not_made_by_the_next_present_keeps_its_anchor_and_starts_first() {
        let t = Instant::now();
        let ms = |n: u64| t + Duration::from_millis(n);
        let step = Duration::from_millis(4);
        let (older, newer) = (Frame { number: 4, set: 0 }, Frame { number: 5, set: 1 });
        let made = [Made { first: (EVALUATION, 9), rest: (EVALUATION, 9) }, Made { first: (EVALUATION, 11), rest: (EVALUATION, 11) }];
        let (mut waiting, mut anchors) = (VecDeque::new(), VecDeque::new());
        presented(&mut waiting, &mut anchors, t, older, 3, step, true, Some((EVALUATION, 9)), true);
        // The next present at 16 ms, the older frame not made yet: both anchors wait.
        presented(&mut waiting, &mut anchors, ms(16), newer, 3, step, true, Some((EVALUATION, 11)), true);
        assert_eq!(anchors.len(), 2);
        let cap = reuse_wait_cap(Duration::from_millis(16), 3);
        let gap = Duration::from_millis(2);
        let go = |w: &mut VecDeque<Waits>, a: &mut VecDeque<Anchor>, at: u64, reached: u64| {
            next(w, a, ms(at), &[u64::MAX, u64::MAX, reached], &made, SHOWN, cap, gap)
        };
        // Nothing made: the older frame's fence is waited for, not the newer's.
        let (did, anchored) = go(&mut waiting, &mut anchors, 17, 8);
        assert!(anchored.is_empty());
        assert_eq!(did, Next::Wait { until: Some(t + cap), fence: Some((EVALUATION, 9)) });
        // Both made at 18 ms (the generations run in order): the older frame's steps from 18 ms,
        // its own picture at 30; the newer's first picture no sooner than 2 ms after that.
        let (did, anchored) = go(&mut waiting, &mut anchors, 18, 11);
        assert_eq!(anchored.len(), 2);
        assert_eq!(did, Next::Show { shown: Shown::Generated(0), frame: older, skipped: 0 });
        let times: Vec<_> = waiting.iter().map(|w| (w.0.duration_since(t).as_millis(), w.1, w.2.number)).collect();
        assert_eq!(
            times,
            [
                (22, Shown::Generated(1), 4),
                (26, Shown::Generated(2), 4),
                (30, Shown::Kept, 4),
                (32, Shown::Generated(0), 5),
                (36, Shown::Generated(1), 5),
                (40, Shown::Generated(2), 5),
                (44, Shown::Kept, 5),
            ]
        );
        // With one anchor (as before) the older frame's anchor is gone at the next present.
        let (mut waiting, mut anchors) = (VecDeque::new(), VecDeque::new());
        presented(&mut waiting, &mut anchors, t, older, 3, step, true, Some((EVALUATION, 9)), false);
        presented(&mut waiting, &mut anchors, ms(16), newer, 3, step, true, Some((EVALUATION, 11)), false);
        assert_eq!(anchors.iter().map(|a| a.number).collect::<Vec<_>>(), [5]);
    }

    #[test]
    fn a_hitch_lets_generated_pictures_go_but_never_the_titles_own() {
        // Every 50th frame takes 120 ms and its generation 60 ms; the frame
        // after a long one comes 5 ms later.
        let mut frames = measured(600);
        for (i, f) in frames.iter_mut().enumerate() {
            if i % 50 == 49 {
                *f = (120_000, 30_000, 60_000, 60_000);
            } else if i % 50 == 0 && i != 0 {
                f.0 = 5_000;
            }
        }
        for (sets, show_lane, per_frame) in
            [(1, GRAPHICS, false), (2, SHOWN, false), (2, GRAPHICS, false), (1, GRAPHICS, true), (2, SHOWN, true), (2, GRAPHICS, true)]
        {
            let run = Run { sets, each: 3, frames: frames.clone(), show_lane, evaluation: EVALUATION, backlog: 0, per_frame };
            let told = run.go();
            in_order(&told);
            assert_eq!(told.early, 0);
            // Each frame's own picture is shown, once.
            let own: Vec<u64> = told.shown.iter().filter(|s| s.1 == Shown::Kept).map(|s| s.2).collect();
            assert_eq!(own, (0..600).collect::<Vec<u64>>(), "{sets} sets, an anchor a frame {per_frame}");
            if sets == 2 {
                // Away from the hitches nothing is let go: a few pictures a hitch.
                assert!(told.let_go <= 12 * 8, "{} let go", told.let_go);
            }
        }
    }

    #[test]
    fn the_frame_before_is_shown_out_before_a_frame_that_steps_aside() {
        let t = Instant::now();
        let ms = |n: u64| t + Duration::from_millis(n);
        let (older, newer) = (Frame { number: 6, set: 0 }, Frame { number: 7, set: 1 });
        let mut waiting = VecDeque::from([
            (ms(1), Shown::Generated(2), older),
            (ms(6), Shown::Kept, older),
            (ms(9), Shown::Generated(0), newer),
            (ms(14), Shown::Kept, newer),
        ]);
        let mut anchor = VecDeque::from([
            Anchor { lane: EVALUATION, value: 13, since: t, number: 6 },
            Anchor { lane: EVALUATION, value: 15, since: t, number: 7 },
        ]);
        // The next frame takes set 0 again: its last pictures go, the newer frame's stay, with its anchor.
        let mut kept = waiting.clone();
        let mut kept_anchor = anchor.clone();
        assert_eq!(catch_up(&mut kept, &mut kept_anchor, Some(0)), (vec![older], 1));
        assert_eq!(kept.len(), 2);
        assert_eq!(kept_anchor, VecDeque::from([anchor[1]]));
        // A frame shown as it is: everything goes, the own pictures in their order.
        assert_eq!(catch_up(&mut waiting, &mut anchor, None), (vec![older, newer], 2));
        assert!(waiting.is_empty() && anchor.is_empty());
    }

    #[test]
    fn a_generated_picture_is_not_shown_before_the_card_has_generated_it() {
        let t = Instant::now();
        let ms = |n: u64| t + Duration::from_millis(n);
        let frame = Frame { number: 3, set: 1 };
        let made = [Made::default(), Made { first: (EVALUATION, 7), rest: (EVALUATION, 8) }];
        let mut waiting = VecDeque::new();
        let mut anchor = VecDeque::new();
        presented(&mut waiting, &mut anchor, t, frame, 3, Duration::from_millis(5), true, Some((EVALUATION, 7)), true);
        let cap = Duration::from_millis(20);
        let step = |waiting: &mut VecDeque<Waits>, anchor: &mut VecDeque<Anchor>, at: u64, generated: u64| {
            next(waiting, anchor, ms(at), &[u64::MAX, u64::MAX, generated], &made, SHOWN, cap, Duration::ZERO)
        };
        // Not generated: the pacer waits for the fence, a frame at the most.
        let (did, anchored) = step(&mut waiting, &mut anchor, 3, 6);
        assert_eq!(did, Next::Wait { until: Some(ms(20)), fence: Some((EVALUATION, 7)) });
        assert!(anchored.is_empty());
        // The first frame is generated 13 ms after the present: its picture is shown, the others move by 13 ms.
        let (did, anchored) = step(&mut waiting, &mut anchor, 13, 7);
        assert_eq!(did, Next::Show { shown: Shown::Generated(0), frame, skipped: 0 });
        assert_eq!(anchored.iter().map(|a| (a.made, a.took)).collect::<Vec<_>>(), [(true, Duration::from_millis(13))]);
        assert_eq!(waiting.front().map(|w| w.0), Some(ms(18)));
        // The second picture's time comes before the generation's second list has run: waited for.
        let (did, _) = step(&mut waiting, &mut anchor, 18, 7);
        assert_eq!(did, Next::Wait { until: Some(ms(28)), fence: Some((EVALUATION, 8)) });
        let (did, _) = step(&mut waiting, &mut anchor, 19, 8);
        assert_eq!(did, Next::Show { shown: Shown::Generated(1), frame, skipped: 0 });
        // On the pictures' own lane a list stands behind the generation anyway: no wait.
        let mut waiting = VecDeque::from([(ms(1), Shown::Generated(1), frame)]);
        let made_shown = [Made::default(), Made { first: (SHOWN, 7), rest: (SHOWN, 8) }];
        let (did, _) = next(&mut waiting, &mut VecDeque::new(), ms(2), &[0, 0, 0], &made_shown, SHOWN, cap, Duration::ZERO);
        assert_eq!(did, Next::Show { shown: Shown::Generated(1), frame, skipped: 0 });
    }
}
