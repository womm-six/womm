//! LOCAL (freeze, upstream issue #1058): a guard on the title's
//! range pool, the first-fit allocator whose nodes are at `[title+0x908f020]`
//! (20 bytes each: previous and next by address, next and previous free,
//! offset, size) and whose slots are at `[title+0x908eff0]` (48 bytes each:
//! the slot's two node numbers at +0 and +2, the first range's size as a
//! word at +0xC, the second's at +0xE). Every call of it is under the
//! title's lock at `title+0x76b8e70`.
//!
//! The freeze: a worker spins in the pool's first-fit search
//! (`title+0x2626867..0x2626881`, which ends only at a block that fits or at
//! the list's end) with the lock held, the other workers of the same job
//! wait for the lock and the main thread waits for the job. The search does
//! not end because the free list no longer reaches its end: the lists are
//! broken. The same pool's merge writes through a node number of 0xFFFF in
//! the other shape of it (`+0xad533c`).
//!
//! One way the title breaks them itself: a slot's range is given a new size
//! by `free(slot)` then `alloc(slot, size)` (`title+0xbc0380`), each under
//! the lock but not the pair. `alloc` (`+0xbc0530`) keeps the size as a
//! word, and `free` (`+0xbc04d0`) does nothing when that word is 0. A size
//! whose low 16 bits are 0 (65536) leaves the word 0 with the node in the
//! lists, the next `free` is skipped, and `alloc` links the node a second
//! time. Two threads giving one slot a new size at once do the same.
//!
//! The guard: `alloc` for either node of a slot first looks, under the
//! lock, whether the node is still in the lists, and if so frees it with the
//! title's own function (`+0xad5100`), which is what the skipped `free`
//! would have done; then the title's function runs with the lock still held
//! (it is recursive). Each such find is logged: the line says which of the
//! two ways it was. `LARP_POOL_GUARD=0` leaves the title alone.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

const LOCK: usize = 0x76b_8e70;
const SLOTS: usize = 0x908_eff0;
const NODES: usize = 0x908_f020;
const NODE_COUNT: usize = 0x908_f01c;

/// The title's functions the guard calls, with their first bytes.
const LOCK_TAKE: (usize, &[u8]) = (0x4b40, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28]);
const LOCK_GIVE: (usize, &[u8]) = (0x4d9_dab0, &[0x48, 0x8B, 0x01, 0xFF, 0x49, 0x10, 0x75, 0x2A]);
const NODE_FREE: (usize, &[u8]) = (0xad_5100, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53]);
/// The two functions detoured: `alloc(slot, size)` for the first node and
/// `alloc(slot, a, b, size)` for the second, with what the jump displaces.
const ALLOC_FIRST: (usize, &[u8]) = (0xbc_0530, &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20]);
const ALLOC_SECOND: (usize, &[u8]) = (0xbc_0670, &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53]);

static BASE: AtomicUsize = AtomicUsize::new(0);
static FIRST: AtomicUsize = AtomicUsize::new(0);
static SECOND: AtomicUsize = AtomicUsize::new(0);
static FOUND: AtomicU64 = AtomicU64::new(0);

/// Under the title's lock: frees the slot's node (`which`: 0 or 1) if it is
/// still in the lists.
///
/// # Safety
/// On a title thread, with the pool's lock held, in the build checked by
/// [`install`].
unsafe fn free_if_linked(base: usize, slot: u32, which: usize, asked: u32) {
    // SAFETY: the title's globals, in its image.
    let (slots, nodes, count) = unsafe {
        (
            ((base + SLOTS) as *const *const u8).read_volatile(),
            ((base + NODES) as *const *const u8).read_volatile(),
            ((base + NODE_COUNT) as *const u32).read_volatile(),
        )
    };
    if slots.is_null() || nodes.is_null() {
        return;
    }
    // SAFETY: the slot the title is about to use itself; its node is one
    // of the pool's (checked against the count).
    unsafe {
        let entry = slots.add(slot as usize * 48);
        let node = (entry.add(which * 2) as *const u16).read_unaligned();
        if u32::from(node) >= count {
            return;
        }
        let at = nodes.add(node as usize * 20);
        let links = (at as *const u64).read_unaligned();
        let size = (at.add(12) as *const u32).read_unaligned();
        // What the title's free takes for a node that is in no list.
        if size == 0 && links == u64::MAX {
            return;
        }
        let word = (entry.add(12 + which * 2) as *const u16).read_unaligned();
        let free: extern "system" fn(u32) = std::mem::transmute(base + NODE_FREE.0);
        free(u32::from(node));
        let found = FOUND.fetch_add(1, Ordering::Relaxed) + 1;
        if found <= 16 || found.is_power_of_two() {
            let how = if word == 0 && size & 0xFFFF == 0 {
                "its size's low 16 bits are 0, so the title's free skipped it"
            } else if word == 0 {
                "the slot says it holds nothing"
            } else {
                "the slot was not freed first (two threads on one slot?)"
            };
            tracing::warn!(
                "pool guard: a slot's node was still in the lists when the title allocated it again; freed first \
                 (without this the lists break and the title spins at +0x2626877 or crashes at +0xad533c) \
                 slot={slot} node={node} which={which} held_size={size} slot_word={word} asked={asked} found={found}: {how}"
            );
        }
    }
}

/// In place of the title's `alloc(slot, size)` for a slot's first node.
extern "system" fn alloc_first(slot: u32, size: u32) -> u64 {
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: the title's functions, checked by `install`; a title thread
    // calls this where it called the function.
    unsafe {
        let original: extern "system" fn(u32, u32) -> u64 = std::mem::transmute(FIRST.load(Ordering::Acquire));
        let take: extern "system" fn(usize) = std::mem::transmute(base + LOCK_TAKE.0);
        let give: extern "system" fn(usize) = std::mem::transmute(base + LOCK_GIVE.0);
        take(base + LOCK);
        free_if_linked(base, slot, 0, size);
        let result = original(slot, size);
        give(base + LOCK);
        result
    }
}

/// In place of the title's `alloc(slot, a, b, size)` for a slot's second node.
extern "system" fn alloc_second(slot: u32, a: u32, b: u32, size: u32) -> u64 {
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: as `alloc_first`.
    unsafe {
        let original: extern "system" fn(u32, u32, u32, u32) -> u64 = std::mem::transmute(SECOND.load(Ordering::Acquire));
        let take: extern "system" fn(usize) = std::mem::transmute(base + LOCK_TAKE.0);
        let give: extern "system" fn(usize) = std::mem::transmute(base + LOCK_GIVE.0);
        take(base + LOCK);
        free_if_linked(base, slot, 1, size);
        let result = original(slot, a, b, size);
        give(base + LOCK);
        result
    }
}

/// Places the guard in the image at `base` if it is the build it was read
/// from and the functions it calls are where they were. Call before the
/// title runs.
pub fn install(blake3_hex: &str, base: usize) {
    if std::env::var("LARP_POOL_GUARD").is_ok_and(|v| v.trim() == "0") {
        eprintln!("LARP_POOL_GUARD=0: the title's range pool is left alone");
        return;
    }
    if blake3_hex != BUILD {
        return;
    }
    for (rva, bytes) in [LOCK_TAKE, LOCK_GIVE, NODE_FREE] {
        // SAFETY: inside the mapped image of the build; code is readable.
        if unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) } != bytes {
            eprintln!("pool guard: not placed, title+{rva:#x} is not the code it was written for");
            return;
        }
    }
    BASE.store(base, Ordering::Relaxed);
    let places = [
        ("first", ALLOC_FIRST, alloc_first as *const () as usize, &FIRST),
        ("second", ALLOC_SECOND, alloc_second as *const () as usize, &SECOND),
    ];
    for (name, (rva, entry), hook, original) in places {
        // SAFETY: the offsets are for this exact image (its hash), mapped
        // at `base`; the displaced bytes are whole pushes and a stack
        // adjustment that no branch targets; no title code runs yet.
        match unsafe { larp_loader::detour(base + rva, entry, &[], hook, original) } {
            Ok(()) => eprintln!("pool guard: the title's range pool frees a node still in its lists before it allocates it again ({name} node, title+{rva:#x}; LARP_POOL_GUARD=0 to undo)"),
            Err(e) => eprintln!("pool guard: {name} node at title+{rva:#x} not placed: {e}"),
        }
    }
}
