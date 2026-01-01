//! womm vram-cut: less of the card's memory held
//! by the layer itself in long sessions, with nothing the title sees
//! changed. Three runtime switches, each `=0`/`off` to undo:
//!
//! - `LARP_TEXHEAP_BEST_FIT`: the streamed textures' heaps place a texture
//!   in the smallest free range it fits (D3D12 Memory Allocator's
//!   `STRATEGY_MIN_MEMORY`) instead of its default, which takes a range of
//!   the next larger size class first and the heap's untouched end before
//!   an exact-size hole: holes then fill before new space is cut, and the
//!   heaps' high-water grows less. Placement only; lifetimes as before.
//! - `LARP_SPARES_EDGE`: with the use at the budget's edge
//!   (`crate::cardmem::EDGE`) the streamed textures' pools keep no empty
//!   heap (2 a pool over the target before); the empty ones still go only
//!   after their 30-s age (`crate::texheap`).
//! - `LARP_GEOMETRY_GIVE_BACK`: a large buffer of geometry's pieces
//!   (`crate::pieces`, 256 MB, committed whole under Wine) that has been
//!   empty for a minute goes back while the use is over the target, as a
//!   piece's own buffer already does once its submissions are done; the
//!   lowest one stays.
//!
//! womm geo-pack, opt-in:
//!
//! - `LARP_GEOMETRY_PACK=1`: a new geometry piece goes to the fullest large
//!   buffer it fits in (whole buffers: the smallest free run there), the
//!   empty ones last, instead of the first fit in the lowest buffer. The
//!   emptiest buffer then gets no new piece and drains, and
//!   `LARP_GEOMETRY_GIVE_BACK` can return it. Placement only.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) mod plan;

fn read(cell: &OnceLock<bool>, var: &str, what: &str) -> bool {
    *cell.get_or_init(|| {
        let on = plan::switch_on(std::env::var(var).ok().as_deref());
        tracing::info!(on, "perf: womm vram-cut: {what} ({var}; 0 = as before)");
        on
    })
}

pub(crate) fn best_fit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read(&ON, "LARP_TEXHEAP_BEST_FIT", "streamed textures placed in the smallest free range they fit")
}

pub(crate) fn spares_edge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read(&ON, "LARP_SPARES_EDGE", "no empty streamed-texture heap kept at the budget's edge")
}

pub(crate) fn geometry_give_back() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read(&ON, "LARP_GEOMETRY_GIVE_BACK", "empty large geometry buffers given back over the target")
}

/// womm geo-pack: opt-in, off unless set (`plan::opt_in`).
pub(crate) fn geometry_pack() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = plan::opt_in(std::env::var("LARP_GEOMETRY_PACK").ok().as_deref());
        tracing::info!(
            on,
            "perf: womm geo-pack: new geometry pieces go to the fullest large buffer they fit in (LARP_GEOMETRY_PACK; \
             unset or 0 = first fit, lowest buffer first)"
        );
        on
    })
}

/// womm geo-pack, for the session watch's minute: pieces placed by
/// `LARP_GEOMETRY_PACK`, and large buffers whose last piece's space came
/// back (with or without the switch), since the start.
static PACKED: AtomicU64 = AtomicU64::new(0);
static EMPTIED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn packed() {
    PACKED.fetch_add(1, Relaxed);
}

pub(crate) fn emptied() {
    EMPTIED.fetch_add(1, Relaxed);
}

/// Pieces placed by the pack, large buffers emptied, the bytes given back.
pub(crate) fn pack_counts() -> [u64; 3] {
    [PACKED.load(Relaxed), EMPTIED.load(Relaxed), GAVE_BACK[1].load(Relaxed)]
}

/// Large geometry buffers given back, and their bytes, since the start.
static GAVE_BACK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn gave_back(bytes: u64) {
    GAVE_BACK[0].fetch_add(1, Relaxed);
    GAVE_BACK[1].fetch_add(bytes, Relaxed);
    tracing::info!(
        "womm vram-cut: an empty large geometry buffer of {} MB went back (empty for {} s, use over the target; \
         {} in the run)",
        bytes >> 20,
        plan::GIVE_BACK_AGE_MS / 1000,
        GAVE_BACK[0].load(Relaxed)
    );
}

/// For the session watch's minute: large geometry buffers given back since
/// the start.
pub(crate) fn gave_back_count() -> u64 {
    GAVE_BACK[0].load(Relaxed)
}

/// The pieces line's part.
pub(crate) fn piece() -> String {
    let b = |on: bool| if on { "on" } else { "off" };
    format!(
        "womm vram-cut: LARP_TEXHEAP_BEST_FIT {}, LARP_SPARES_EDGE {}, LARP_GEOMETRY_GIVE_BACK {}, LARP_GEOMETRY_PACK {}",
        b(best_fit()),
        b(spares_edge()),
        b(geometry_give_back()),
        b(geometry_pack())
    )
}
