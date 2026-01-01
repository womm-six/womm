//! womm mip-nowait (`LARP_MIPS_NOWAIT`): which
//! of the queued mip ops a send takes. Plain data only, so the tests run
//! natively: `rustc --edition 2024 --test plan.rs`.
//!
//! womm hitch's slice took a *prefix* of the queue, and the prefix always
//! ran on to the last op that must go now (it writes a texture a list may
//! read already, or a loaded handle's). At a camera cut that op is often far
//! back, so the send made the host textures of the thousands of ops ahead of
//! it (none of them shown) on the submitting thread: 30-140 ms, and with the
//! card's memory at its budget one making alone took 0.3-0.5 s.
//!
//! [`plan`] takes instead:
//! 1. every op that must go now, and every op ahead of it that touches
//!    something it touches (a texture, or for an exchange the handle), and so
//!    on backwards: the ops it depends on, whatever their kind;
//! 2. then, in queue order, ops whose textures are made already (`ready`)
//!    and that touch nothing an op left behind before them touches, up to
//!    `room` of them, looking at most `look` ops into the queue.
//!
//! What is left keeps its order and goes back to the queue's front. Ops that
//! touch nothing in common commute: their copies write different textures,
//! read only textures no op left behind writes, and an exchange is ordered
//! with every other exchange of its handle and every op on its texture. So
//! the order each texture and each handle sees is the queue's order, as
//! with the prefix.

use std::collections::HashSet;

/// What an op touches, for ordering: a host texture (by address) or a
/// handle (an exchange's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    Texture(usize),
    Handle(u64),
}

/// An op as the plan sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
    /// What it touches (an upload one texture; a card copy two; an exchange
    /// its texture and its handle).
    pub keys: [Option<Key>; 2],
    /// It must go with this send (`crate::mipslice` `must_send`).
    pub must: bool,
    /// Every texture it names is made (or the host had no memory for it):
    /// the send records it without making anything.
    pub ready: bool,
}

impl Item {
    fn keys(&self) -> impl Iterator<Item = Key> + '_ {
        self.keys.iter().flatten().copied()
    }
}

/// What the send takes and why.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// Per op: taken now.
    pub take: Vec<bool>,
    /// Ops that must go now.
    pub must: usize,
    /// Ops taken because one that must go depends on them.
    pub deps: usize,
    /// Of those two, ops whose textures are not all made (made on the send).
    pub unready: usize,
    /// Ops taken because they were ready and there was room.
    pub ready: usize,
    /// Of the ready ones, those taken past an op left behind.
    pub past: usize,
}

/// The plan for `items` (module comment). `room`: how many ready ops the
/// send may take besides those that must go; `look`: how far into the
/// queue it looks for them.
pub fn plan(items: &[Item], room: usize, look: usize) -> Plan {
    let n = items.len();
    let mut p = Plan { take: vec![false; n], ..Plan::default() };
    if let Some(last) = items.iter().rposition(|i| i.must) {
        let mut need: HashSet<Key> = HashSet::new();
        for i in (0..=last).rev() {
            let it = &items[i];
            if it.must || it.keys().any(|k| need.contains(&k)) {
                p.take[i] = true;
                if it.must {
                    p.must += 1;
                } else {
                    p.deps += 1;
                }
                if !it.ready {
                    p.unready += 1;
                }
                need.extend(it.keys());
            }
        }
    }
    let mut behind: HashSet<Key> = HashSet::new();
    for i in 0..n.min(look) {
        if p.take[i] {
            continue;
        }
        if p.ready >= room {
            break;
        }
        let it = &items[i];
        if it.ready && !it.keys().any(|k| behind.contains(&k)) {
            p.take[i] = true;
            p.ready += 1;
            if !behind.is_empty() {
                p.past += 1;
            }
        } else {
            behind.extend(it.keys());
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    fn up(t: usize, must: bool, ready: bool) -> Item {
        Item { keys: [Some(Key::Texture(t)), None], must, ready }
    }
    fn copy(from: usize, into: usize, must: bool, ready: bool) -> Item {
        Item { keys: [Some(Key::Texture(from)), Some(Key::Texture(into))], must, ready }
    }
    fn shows(t: usize, h: u64, must: bool, ready: bool) -> Item {
        Item { keys: [Some(Key::Texture(t)), Some(Key::Handle(h))], must, ready }
    }

    /// The plan's promises: everything that must go is taken; no op left
    /// behind comes before a taken one that touches what it touches; at
    /// most `room` ready ops past those; counts add up.
    fn check(items: &[Item], room: usize, look: usize, p: &Plan) {
        assert_eq!(p.take.len(), items.len());
        for (i, it) in items.iter().enumerate() {
            if it.must {
                assert!(p.take[i], "op {i} must go");
            }
        }
        for c in 0..items.len() {
            if p.take[c] {
                continue;
            }
            for s in c + 1..items.len() {
                if p.take[s] {
                    let shared = items[c].keys().any(|k| items[s].keys().any(|l| l == k));
                    assert!(!shared, "op {s} taken past op {c} left behind, which touches what it touches");
                }
            }
        }
        assert!(p.ready <= room);
        let taken = p.take.iter().filter(|t| **t).count();
        assert_eq!(taken, p.must + p.deps + p.ready);
        let unready = items.iter().zip(&p.take).filter(|(it, t)| **t && !it.ready).count();
        assert_eq!(unready, p.unready, "only ops that must go, or that those depend on, may be unready");
        for (i, it) in items.iter().enumerate().skip(look) {
            if p.take[i] && !it.must {
                assert!(p.deps > 0, "beyond the look only dependencies are taken");
            }
        }
    }

    #[test]
    fn nothing_must_go_takes_ready_ops_up_to_the_room() {
        let items = [up(1, false, true), up(2, false, true), up(3, false, true)];
        let p = plan(&items, 2, 100);
        assert_eq!(p.take, vec![true, true, false]);
        assert_eq!((p.must, p.deps, p.ready, p.past), (0, 0, 2, 0));
        check(&items, 2, 100, &p);
    }

    #[test]
    fn an_unready_op_is_left_and_what_shares_with_it_waits_too() {
        // Upload into 1 waits for its texture; the exchange of 1 must wait
        // with it; an unrelated ready upload goes past.
        let items = [up(1, false, false), shows(1, 10, false, true), up(2, false, true)];
        let p = plan(&items, 8, 100);
        assert_eq!(p.take, vec![false, false, true]);
        assert_eq!(p.past, 1);
        check(&items, 8, 100, &p);
    }

    #[test]
    fn a_forced_op_takes_only_what_it_depends_on() {
        // r9's prefix would have taken all five. Texture 7 is shown: its
        // upload and exchange must go; the copy from 5 into 7 goes with them,
        // and so does the upload into 5 ahead of that copy. Texture 3 waits.
        let items = [
            up(3, false, false),
            up(5, false, false),
            copy(5, 7, false, true),
            up(7, true, true),
            shows(7, 1, true, true),
        ];
        let p = plan(&items, 0, 100);
        assert_eq!(p.take, vec![false, true, true, true, true]);
        assert_eq!((p.must, p.deps, p.unready, p.ready), (2, 2, 1, 0));
        check(&items, 0, 100, &p);
    }

    #[test]
    fn exchanges_of_one_handle_keep_their_order() {
        // An earlier exchange of handle 4 waits (its texture unmade); a later
        // exchange of the same handle to a ready texture must not pass it.
        let items = [up(1, false, false), shows(1, 4, false, true), up(2, false, true), shows(2, 4, false, true)];
        let p = plan(&items, 8, 100);
        assert_eq!(p.take, vec![false, false, true, false]);
        check(&items, 8, 100, &p);
    }

    #[test]
    fn a_forced_exchange_pulls_in_the_earlier_exchange_of_its_handle() {
        let items = [up(1, false, false), shows(1, 4, false, true), up(9, false, false), shows(2, 4, true, true)];
        let p = plan(&items, 0, 100);
        assert_eq!(p.take, vec![true, true, false, true]);
        assert_eq!((p.must, p.deps, p.unready), (1, 2, 1));
        check(&items, 0, 100, &p);
    }

    #[test]
    fn the_look_bounds_the_search_but_not_what_must_go() {
        let items = [up(1, false, false), up(2, false, true), up(3, false, true), up(4, true, false)];
        let p = plan(&items, 8, 2);
        assert_eq!(p.take, vec![false, true, false, true]);
        check(&items, 8, 2, &p);
    }

    #[test]
    fn randomized_plans_keep_every_promise() {
        // A small LCG, so the test needs no crate.
        let mut s: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = |m: u64| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) % m
        };
        for _ in 0..4000 {
            let n = next(40) as usize;
            let textures = 1 + next(12) as usize;
            let handles = 1 + next(5);
            let items: Vec<Item> = (0..n)
                .map(|_| {
                    let must = next(10) == 0;
                    let ready = next(3) != 0;
                    let a = next(textures as u64) as usize;
                    match next(3) {
                        0 => up(a, must, ready),
                        1 => copy(a, next(textures as u64) as usize, must, ready),
                        _ => shows(a, next(handles), must, ready),
                    }
                })
                .collect();
            let room = next(10) as usize;
            let look = next(50) as usize;
            let p = plan(&items, room, look);
            check(&items, room, look, &p);
            // Nothing that must go: every taken op is ready.
            if !items.iter().any(|i| i.must) {
                assert_eq!(p.unready, 0);
                assert_eq!(p.deps, 0);
            }
        }
    }
}
