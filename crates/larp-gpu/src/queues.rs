//! The host's two queues. The title has one graphics queue and four
//! compute queues, ordered against each other only by its own fences (its
//! value waits and bottom-of-pipe writes, and its queue fences). Its
//! graphics queue's submissions run on host queue [`GRAPHICS`], those of
//! its compute queues on [`COMPUTE`], one host queue for the four, in the
//! order they are submitted.
//!
//! The copies into buffers in the card's memory that a title event says
//! are final and that no list still to run depends on as they were (the
//! fed graphics heap, buffer objects, taken buffers, the pieces' bytes)
//! go to the copy queue (`crate::host::Host::copy_send`, `pieces_send`);
//! every submission's
//! queue goes behind its fence, and neither host queue waits for the other
//! on their account. Everything else of the layer's own that goes to the
//! card ahead of a submission's lists (the readback objects' bytes,
//! textures, the sends to copies in the card's memory, the card copies
//! between host copies) goes to [`GRAPHICS`],
//! whichever queue the lists run on: those sends are numbered and ordered
//! on one queue (`crate::shadow`'s notes on the relay, `QUEUE_ORDER` in `crate::host`),
//! and the relay's fetch of card copies' pieces is ordered among them
//! there. A submission's lists run on its own host queue with their
//! preludes (the fills on the card), the copies behind them and the compare
//! of copies in the card's memory.
//!
//! The two queues are ordered against each other by host fence waits
//! (`ID3D12CommandQueue::Wait` on the other queue's fence, at a value
//! already signalled), each placed by `crate::host::Host::order`, only
//! where something asks ([`WHY_TITLE`] to [`WHY_FETCH`]), the same way
//! round for both queues where the reason is what both lists touch:
//! - a value wait of the title's that a flight's bottom-of-pipe write
//!   meets;
//! - a title list with a wait for earlier work: behind everything sent to
//!   the other queue before it;
//! - a texture or a range of a host copy both touch, one writing it, or
//!   what the layer's copies on the card, its compare or its fills read
//!   and the other writes, or two compares;
//! - a texture a submission does not write that the layer's copy of a
//!   texture read back takes to the copy layout and back: behind a flight
//!   of the other queue that names it, and, as a flight may read it
//!   through a view picked from a heap (not tracked), behind every flight
//!   of the other queue unless the newest names it (`crate::host`
//!   `untold`);
//! - the other way round, a flight of the other queue whose copy back
//!   takes a texture to the copy layout and back, which the submission
//!   does not name and may reach through a view picked from a heap: behind
//!   the whole flight, where the title's waits put the submission behind a
//!   mark inside it (the copy back follows the flight's marks) or the
//!   flight does not write the texture (`crate::host` `bracketed`). The
//!   layout changes the title's barriers state order nothing here: they
//!   stand where they stand on the console (`crate::barriers`), and the
//!   title orders them by its fences;
//! - the layer's sends to the graphics queue: one goes behind every
//!   compute flight the card may still run (what their shaders read
//!   through views picked from a heap is not tracked); compute lists go
//!   behind every send before them (the graphics queue's fence is
//!   signalled behind a submission's sends), so a compute submission with
//!   sends of its own goes behind everything sent to the graphics queue
//!   before it;
//! - the relay's fetch of card copies' pieces (on the graphics queue,
//!   behind every compute flight sent before it): compute lists sent after
//!   it go behind it, so that it never reads a piece a later flight is
//!   writing.
//!
//! Settles and the title's fence waits order the queues on the CPU: what
//! they wait for has run.

use windows::Win32::Graphics::Direct3D12::{D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_DIRECT};

/// The host queue of the title's graphics queue, of the layer's own sends,
/// presents and synchronous submissions.
pub(crate) const GRAPHICS: usize = 0;
/// The host queue of the title's compute queues.
pub(crate) const COMPUTE: usize = 1;

/// The type of host queue [`COMPUTE`]. A second direct queue takes the
/// host lists as they are made (all direct) and every resource state the
/// layer moves textures to. A compute queue (`D3D12_COMMAND_LIST_TYPE_COMPUTE`)
/// would need the compute queues' host lists and their preludes made of
/// that type, and no move to or from a state of the graphics stages
/// (targets, depth, pixel-shader reads) on them. The waits between the
/// queues are fence waits, which a compute queue takes as they are.
pub(crate) const COMPUTE_TYPE: D3D12_COMMAND_LIST_TYPE = D3D12_COMMAND_LIST_TYPE_DIRECT;

/// asyncq: `LARP_COMPUTE_QUEUE` (on unless `=0`) makes host queue
/// [`COMPUTE`] a real compute queue (`D3D12_COMMAND_LIST_TYPE_COMPUTE`;
/// under vkd3d-proton a VkQueue of the compute-only family, which on NVIDIA
/// runs beside the graphics family): the title's compute lists, and every
/// list of the layer's sent with them on that queue (preludes, lists
/// behind, the title's waits recorded again, the compare of card copies),
/// are made of that type ([`list_kind`]). Only with flights
/// (`crate::host::late`) and two queues. The title has async compute only
/// with its own 5 recording threads (`LARP_SUBRENDER_WORKERS` unset or 5;
/// the larp app keeps 5 by default while this is on).
pub(crate) fn compute_lists() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = compute_queue_asked();
        let on = asked && !one() && crate::host::late();
        if on {
            tracing::info!(
                "host queues: the compute host queue is a COMPUTE queue (LARP_COMPUTE_QUEUE, on by default; =0 turns it \
                 off); the title's compute lists are compute lists; LARP_SUBRENDER_WORKERS {}",
                std::env::var("LARP_SUBRENDER_WORKERS").unwrap_or_else(|_| "unset (5: async compute on)".to_owned())
            );
            crate::host::start_queue_watchdog();
        } else if asked {
            tracing::info!(
                "host queues: LARP_COMPUTE_QUEUE is on but the compute host queue stays DIRECT (one queue: {}, flights: {})",
                one(),
                crate::host::late()
            );
        }
        on
    })
}

/// `LARP_COMPUTE_QUEUE` as set: on when unset (the default), else as
/// `larp_core::switch` reads it.
pub(crate) fn compute_queue_asked() -> bool {
    std::env::var_os("LARP_COMPUTE_QUEUE").is_none() || larp_core::switch::on("LARP_COMPUTE_QUEUE")
}

/// The type host queue [`COMPUTE`] is made with ([`compute_lists`]).
pub(crate) fn compute_type() -> D3D12_COMMAND_LIST_TYPE {
    if compute_lists() { windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE } else { COMPUTE_TYPE }
}

/// The allocator kind (`crate::allocators`) of the host lists that run on
/// host queue `queue`.
pub(crate) fn list_kind(queue: usize) -> usize {
    if queue == COMPUTE && compute_lists() { crate::allocators::COMPUTE } else { crate::allocators::DIRECT }
}

/// The allocator kind of the host list of a title list of kind `kind`.
pub(crate) fn list_kind_for(kind: u32) -> usize {
    list_kind(for_kind(kind))
}

/// The title's queue kind (`D3D12_COMMAND_LIST_TYPE`: 2 compute) as the
/// host queue its submissions run on.
pub(crate) fn for_kind(kind: u32) -> usize {
    if kind == 2 && !one() { COMPUTE } else { GRAPHICS }
}

/// `LARP_ONE_QUEUE=1`: the title's compute queues' submissions run on
/// the graphics host queue too, in the order they are submitted, to tell
/// whether a fault needs the two queues.
fn parse_one_queue(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim() == "1")
}

fn one() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_one_queue(std::env::var("LARP_ONE_QUEUE").ok().as_deref());
        if on {
            tracing::info!("host queues: one (LARP_ONE_QUEUE=1); the title's compute queues' submissions run on the graphics host queue");
        }
        on
    })
}

/// The other host queue.
pub(crate) const fn other(queue: usize) -> usize {
    1 - queue
}

/// A host queue's name for the log.
pub(crate) fn name(queue: usize) -> &'static str {
    if queue == COMPUTE { "compute" } else { "graphics" }
}

/// Why a host queue was told to wait for the other ([`waited`]): a value
/// wait of the title's met by a flight's bottom-of-pipe write.
pub(crate) const WHY_TITLE: usize = 0;
/// Its lists, or the layer's work in them (copies on the card, the
/// compare of copies in the card's memory, fills on the card), touch a
/// texture or a range of a host copy that a flight of the other queue
/// touches, one of the two writing it (a texture: or taking it to a copy
/// layout and back for a copy back).
pub(crate) const WHY_SHARED: usize = 1;
/// The layer's sends to the graphics queue: there, a send ahead of its
/// lists (readback objects' bytes and textures up, card copies, the
/// relay's fetch, tile mappings) touching what a compute
/// flight names; on
/// the compute queue, the lists behind the sends before them. (The copy
/// queue's are not waits for the other queue.)
pub(crate) const WHY_SEND: usize = 2;
/// A send on the graphics queue, or a texture a submission does not write
/// that the layer takes to a copy layout and back, where the layer cannot
/// tell whether a flight of the other queue
/// reads it (views picked from a heap by a computed index are not
/// tracked): behind every flight of the other queue. Or a texture a flight
/// of the other queue takes to a copy layout and back that the
/// submission may reach so: behind that flight.
pub(crate) const WHY_UNTOLD: usize = 3;
/// A title list with a wait for earlier work (its setup lists, run before
/// a list that reuses a transient page another queue released): behind
/// everything submitted before it on the other host queue.
pub(crate) const WHY_SETUP: usize = 4;
/// On the compute queue: behind the relay's fetch of card copies' pieces
/// on the graphics queue (a wait on the relay's own fence).
pub(crate) const WHY_FETCH: usize = 5;
/// The reasons counted.
#[cfg(feature = "diagnostics")]
const WHYS: usize = 6;

/// Diagnostics, since the last report, per host queue: the title's
/// submissions prepared for it, the `ExecuteCommandLists` of their lists,
/// of them those sent with work of the other queue the card may still run
/// that the queue was not told to wait for, the waits for the other queue
/// it was told by reason.
#[cfg(feature = "diagnostics")]
static COUNTS: [[std::sync::atomic::AtomicU64; 3 + WHYS]; 2] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3 + WHYS] }; 2];
/// Diagnostics, since the last report, per host queue: of the submissions
/// that were told to wait for [`WHY_UNTOLD`] by them, the textures
/// `crate::host`'s `untold` found in the submissions, and those its
/// `bracketed` found in the other queue's flights.
#[cfg(feature = "diagnostics")]
static UNTOLD: [[std::sync::atomic::AtomicU64; 2]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 2];
/// Diagnostics, since the last report: the graphics queue's waits for
/// [`WHY_UNTOLD`] asked by a send of the layer's, by the send's kind (the
/// `SEND_` places).
#[cfg(feature = "diagnostics")]
static UNTOLD_SENDS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The kinds of the layer's sends to the graphics queue that go behind the
/// compute flights (`crate::host::Host::graphics_send`): the readback
/// objects' bytes, the texture events' uploads, the mip handles' copies,
/// the uploads into title texture objects, the sends to copies in the
/// card's memory with the card copies between host copies, and the tile
/// mappings of reserved buffers taken out (`crate::sparse`).
pub(crate) const SEND_READBACK: usize = 0;
pub(crate) const SEND_EVENT_TEXTURES: usize = 1;
pub(crate) const SEND_MIP_HANDLES: usize = 2;
pub(crate) const SEND_OBJECT_TEXTURES: usize = 3;
pub(crate) const SEND_COPIES: usize = 4;
pub(crate) const SEND_TILES: usize = 5;

/// Diagnostics, since the last report, per host queue: of its
/// submissions against the flights of the other queue the card may still
/// run that the title's waits leave unordered, the pairs where one writes
/// a texture the other touches, a range of a host copy the other touches,
/// and the pairs that both name a copy of memory the GPU owns or a buffer
/// object.
#[cfg(feature = "diagnostics")]
static UNORDERED: [[std::sync::atomic::AtomicU64; 3]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 2];
/// Diagnostics, since the last report: settles that waited for compute
/// flights.
#[cfg(feature = "diagnostics")]
static SETTLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Diagnostics, since the last report, per host queue: title lists
/// submitted again with no reset since their last submission; of them,
/// those with a wait for earlier work; and those whose first submission
/// did work besides (not run again).
#[cfg(feature = "diagnostics")]
static REPEATS: [[std::sync::atomic::AtomicU64; 3]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 2];

/// A title list is submitted to host queue `queue` again with no reset
/// since; whether it holds a wait for earlier work, and whether its first
/// submission did other work (diagnostics).
pub(crate) fn repeated(queue: usize, syncs: bool, worked: bool) {
    #[cfg(feature = "diagnostics")]
    for (i, on) in [true, syncs, worked].into_iter().enumerate() {
        if on {
            REPEATS[queue][i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, syncs, worked);
}

#[cfg(feature = "diagnostics")]
fn count(queue: usize, at: usize) {
    COUNTS[queue][at].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// A submission is prepared for host queue `queue` (diagnostics).
pub(crate) fn submitted(queue: usize) {
    #[cfg(feature = "diagnostics")]
    count(queue, 0);
    #[cfg(not(feature = "diagnostics"))]
    let _ = queue;
}

/// A submission's lists went to host queue `queue`; `beside`: the other
/// queue had work the card may still run that this one was not told to
/// wait for (diagnostics).
pub(crate) fn sent(queue: usize, beside: bool) {
    joins_line();
    if async_stats() {
        STATS[queue][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        stats_line();
    }
    #[cfg(feature = "diagnostics")]
    {
        count(queue, 1);
        if beside {
            count(queue, 2);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, beside);
}

/// Host queue `queue` was told to wait for the other, for `why`
/// (diagnostics).
pub(crate) fn waited(queue: usize, why: usize) {
    LAST_WHY[queue].store(why as u64, std::sync::atomic::Ordering::Relaxed);
    if why < WHY_COUNT {
        JOINS[queue][why].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if async_stats() {
        STATS[queue][1 + why].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        stats_line();
    }
    #[cfg(feature = "diagnostics")]
    count(queue, 3 + why);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, why);
}

/// The textures `crate::host`'s `untold` and `bracketed` found for a
/// submission to host queue `queue`; `waited`: the queue was told to wait
/// for [`WHY_UNTOLD`] by them (diagnostics).
pub(crate) fn untold_textures(queue: usize, found: [u32; 2], waited: bool) {
    #[cfg(feature = "diagnostics")]
    if waited {
        for (c, n) in UNTOLD[queue].iter().zip(found) {
            c.fetch_add(u64::from(n), std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, found, waited);
}

/// The graphics queue was told to wait for [`WHY_UNTOLD`] by a send of the
/// layer's of `kind` (a `SEND_` place; diagnostics).
pub(crate) fn untold_send(kind: usize) {
    if async_stats() {
        UNTOLD_SENDS_REL[kind].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(feature = "diagnostics")]
    UNTOLD_SENDS[kind].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = kind;
}

/// A settle waited while compute flights were in the air (diagnostics).
pub(crate) fn settled() {
    #[cfg(feature = "diagnostics")]
    SETTLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Pairs of a submission to host queue `queue` and flights of the other
/// queue that the title's waits leave unordered: one writing a texture the
/// other touches, one writing a range of a host copy the other touches,
/// both naming a copy of memory the GPU owns or a buffer object
/// (diagnostics).
pub(crate) fn unordered(queue: usize, pairs: [u64; 3]) {
    #[cfg(feature = "diagnostics")]
    for (c, n) in UNORDERED[queue].iter().zip(pairs) {
        c.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, pairs);
}

/// Kinds of the title's bottom-of-pipe writes ([`write`]): a value of 32
/// or 64 bits, the GPU clock, the system clock.
pub(crate) const WRITE_VALUE32: usize = 0;
pub(crate) const WRITE_VALUE64: usize = 1;
pub(crate) const WRITE_GPU_CLOCK: usize = 2;
pub(crate) const WRITE_SYSTEM_CLOCK: usize = 3;
/// What became of a value write ([`write`]): at memory a value wait has
/// named; of those, the host list ended at it, the write joined to the
/// host list before (nothing recorded between), left to its flight's end
/// for want of a host list.
pub(crate) const WRITE_WAITED: usize = 4;
pub(crate) const WRITE_ENDED: usize = 5;
pub(crate) const WRITE_JOINED: usize = 6;
pub(crate) const WRITE_NO_LIST: usize = 7;

/// Diagnostics, since the last report: the title's bottom-of-pipe writes by
/// kind and what became of them (the `WRITE_` places); per host queue, the
/// groups its submissions were sent in beyond one each (each an
/// `ExecuteCommandLists` and a fence signal: a list ending at a value
/// write); waits for memory values met by a flight's write at a mark
/// before the flight's end, and at its end.
#[cfg(feature = "diagnostics")]
static WRITES: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];

/// A bottom-of-pipe write of the title's, or what became of one (a
/// `WRITE_` place; diagnostics).
pub(crate) fn write(what: usize) {
    #[cfg(feature = "diagnostics")]
    WRITES[what].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = what;
}

/// A submission to host queue `queue` was sent in one more group
/// (diagnostics).
pub(crate) fn marked(queue: usize) {
    #[cfg(feature = "diagnostics")]
    WRITES[8 + queue].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = queue;
}

/// A wait for a memory value was met by the write of a flight in the air;
/// `early`: from a mark before the flight's end (diagnostics).
pub(crate) fn met_at(early: bool) {
    #[cfg(feature = "diagnostics")]
    WRITES[if early { 10 } else { 11 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = early;
}

/// The diagnostics report's line of the bottom-of-pipe writes, per frame.
#[cfg(feature = "diagnostics")]
fn writes_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let w = WRITES.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "  bottom-of-pipe writes of the title per frame: values of 32 bits {:.1}, of 64 bits {:.1}, the GPU clock \
         {:.1}, the system clock {:.1}; of the values, {:.1} at memory a value wait has named: their host list \
         ended there {:.1}, joined to the host list before with nothing between {:.1}, left to their flight's end \
         for want of a host list {:.1}; groups the submissions were sent in beyond one each (an \
         ExecuteCommandLists and a fence signal each): graphics {:.1}, compute {:.1}; waits for memory values met \
         by a flight's write: from a mark before the flight's end {:.1}, from its end {:.1}",
        w[WRITE_VALUE32],
        w[WRITE_VALUE64],
        w[WRITE_GPU_CLOCK],
        w[WRITE_SYSTEM_CLOCK],
        w[WRITE_WAITED],
        w[WRITE_ENDED],
        w[WRITE_JOINED],
        w[WRITE_NO_LIST],
        w[8 + GRAPHICS],
        w[8 + COMPUTE],
        w[10],
        w[11],
    );
}

/// The diagnostics report's line, per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    writes_line(frames);
    use std::sync::atomic::Ordering::Relaxed;
    let c = COUNTS.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let u = UNORDERED.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let settled = SETTLED.swap(0, Relaxed) as f64 / frames;
    let r = REPEATS.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let (g, k) = (&c[GRAPHICS], &c[COMPUTE]);
    let why = |q: &[f64; 3 + WHYS], why: usize| q[3 + why];
    let t = UNTOLD.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let sends = UNTOLD_SENDS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    let untold = |q: usize| {
        format!(
            "{:.1} textures of the submissions told to wait by theirs, taken to a copy layout for a copy back and not \
             written, {:.1} of the flights they were told to wait for, taken to a copy layout for a copy back behind \
             the flight and not named by the submission",
            t[q][0], t[q][1]
        )
    };
    let (untold_g, untold_k) = (untold(GRAPHICS), untold(COMPUTE));
    tracing::debug!(
        "  host queues per frame: graphics {:.1} submissions prepared, {:.1} sent with their lists, {:.1} of them \
         with compute work on the card they were not told to wait for; {:.1} waits for compute flights (the title's \
         value waits {:.1}, a texture or range both touch {:.1}, a send touching what a flight names {:.1}, could \
         not tell {:.1} ({untold_g}; of the waits, asked by the layer's sends: {:.1} readback objects' bytes, {:.1} \
         the texture events' uploads, {:.1} the mip handles' copies, {:.1} uploads into texture objects, {:.1} sends \
         to copies in the card's memory and card copies, {:.1} tile mappings taken out), a title list's wait for \
         earlier work {:.1}); {settled:.1} settles with compute flights in the air; compute {:.1} prepared, {:.1} \
         sent, {:.1} of them with graphics work on the card they were not told to wait for; {:.1} waits for the \
         graphics queue, each by what asked the furthest (the title's value waits {:.1}, the sends ahead of them \
         {:.1}, a texture or range both touch {:.1}, could not tell {:.1} ({untold_k}), a title list's wait for earlier work {:.1}, the relay's fetch of card \
         copies' pieces {:.1}); title lists submitted again with no reset since: graphics {:.1} ({:.1} with a wait \
         for earlier work, {:.1} whose first submission did other work, not run again), compute {:.1} ({:.1}, \
         {:.1}); pairs the title's waits leave unordered, one writing what the other touches (0 if the title's \
         fences order all it shares between its queues; the layer orders those it sees): a graphics submission \
         against compute flights {:.1} by textures, {:.1} by ranges of host copies, a compute submission against \
         graphics flights {:.1}, {:.1}; such pairs that both name a copy of memory the GPU owns or a buffer object \
         (reads and writes not told apart; the layer does nothing to those in a list and leaves them to the \
         title's fences): {:.1}, {:.1}",
        g[0],
        g[1],
        g[2],
        g[3..].iter().sum::<f64>(),
        why(g, WHY_TITLE),
        why(g, WHY_SHARED),
        why(g, WHY_SEND),
        why(g, WHY_UNTOLD),
        sends[SEND_READBACK],
        sends[SEND_EVENT_TEXTURES],
        sends[SEND_MIP_HANDLES],
        sends[SEND_OBJECT_TEXTURES],
        sends[SEND_COPIES],
        sends[SEND_TILES],
        why(g, WHY_SETUP),
        k[0],
        k[1],
        k[2],
        k[3..].iter().sum::<f64>(),
        why(k, WHY_TITLE),
        why(k, WHY_SEND),
        why(k, WHY_SHARED),
        why(k, WHY_UNTOLD),
        why(k, WHY_SETUP),
        why(k, WHY_FETCH),
        r[GRAPHICS][0],
        r[GRAPHICS][1],
        r[GRAPHICS][2],
        r[COMPUTE][0],
        r[COMPUTE][1],
        r[COMPUTE][2],
        u[GRAPHICS][0],
        u[GRAPHICS][1],
        u[COMPUTE][0],
        u[COMPUTE][1],
        u[GRAPHICS][2],
        u[COMPUTE][2],
    );
}

#[cfg(test)]
mod tests {
    use super::parse_one_queue;

    #[test]
    fn one_queue_flag_trims_environment_whitespace() {
        assert!(parse_one_queue(Some("1")));
        assert!(parse_one_queue(Some(" 1 \r\n")));
        assert!(!parse_one_queue(None));
        assert!(!parse_one_queue(Some("0 ")));
        assert!(!parse_one_queue(Some("true")));
    }
}

/// perf-async: `LARP_ASYNC_STATS=1`: per host queue, the sends
/// (`ExecuteCommandLists` + signal) and the waits for the other queue by
/// reason (the `WHY_` places), said every 5 s, in release builds too.
pub(crate) fn async_stats() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_ASYNC_STATS"))
}

/// asyncq: the reason ([`waited`]'s `why`) each host queue was last told to
/// wait for the other, for the watchdog's line.
pub(crate) static LAST_WHY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(u64::MAX) }; 2];

/// asyncq: counts since start: title compute submissions (or parts of one)
/// sent to the graphics host queue because a list of theirs needs the
/// graphics queue ([`crate::host::Host::execute_late`]), depth plane passes
/// left out of a compute list (`HostList::twin_out`), title lists whose
/// host lists are made as direct lists from then on, and depth<->twin
/// copies recorded on compute lists.
pub(crate) static ASYNCQ: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
pub(crate) const ASYNCQ_REROUTED: usize = 0;
pub(crate) const ASYNCQ_PLANES_LEFT: usize = 1;
pub(crate) const ASYNCQ_LISTS_DIRECT: usize = 2;
pub(crate) const ASYNCQ_TWIN_COPIES: usize = 3;

/// asyncq: [`ASYNCQ`] as a line part.
pub(crate) fn asyncq_counts() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    format!(
        "compute submissions (or parts) sent to the graphics queue {}, depth plane passes left out of compute lists {}, \
         title compute lists made direct {}, depth/twin copies on compute lists {}",
        ASYNCQ[ASYNCQ_REROUTED].load(Relaxed),
        ASYNCQ[ASYNCQ_PLANES_LEFT].load(Relaxed),
        ASYNCQ[ASYNCQ_LISTS_DIRECT].load(Relaxed),
        ASYNCQ[ASYNCQ_TWIN_COPIES].load(Relaxed),
    )
}

static STATS: [[std::sync::atomic::AtomicU64; 7]; 2] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 7] }; 2];
/// perf-async: sends to the graphics queue told to wait for every compute
/// flight ([`WHY_UNTOLD`]) by kind (`SEND_` places).
pub(crate) static UNTOLD_SENDS_REL: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

fn stats_line() {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let last = LAST.load(Relaxed);
    if now < last + 5000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let s = STATS.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed)));
    let u = UNTOLD_SENDS_REL.each_ref().map(|c| c.swap(0, Relaxed));
    tracing::info!(
        "async stats (5 s): graphics sends {} waits for compute: title {} shared {} send {} untold {} setup {} fetch {}; \
         compute sends {} waits for graphics: title {} shared {} send {} untold {} setup {} fetch {}; graphics untold \
         waits by send kind: readback {} event-textures {} mip-handles {} object-textures {} copies {} tiles {}; {}",
        s[0][0], s[0][1], s[0][2], s[0][3], s[0][4], s[0][5], s[0][6],
        s[1][0], s[1][1], s[1][2], s[1][3], s[1][4], s[1][5], s[1][6],
        u[0], u[1], u[2], u[3], u[4], u[5],
        asyncq_counts()
    );
}

// ---------------------------------------------------------------------------
// womm idle: the joins of the two host queues, always counted, said every
// 30 s ([`joins_line`]). Nothing per frame: atomic adds where a wait is put
// on a queue, and the card's clock's per-wait stretches.

/// The `WHY_` places counted here.
pub(crate) const WHY_COUNT: usize = 6;
/// Waits put on each host queue for the other, by reason (`WHY_`).
static JOINS: [[std::sync::atomic::AtomicU64; WHY_COUNT]; 2] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; WHY_COUNT] }; 2];
/// The graphics queue's waits for compute flights asked by a send of the
/// layer's, by the send's kind (`SEND_`), whatever the reason.
static SEND_JOINS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
/// Microseconds each host queue stood at a wait for the other on the card
/// (what was sent to it before the wait had run, the other had not reached
/// the wait's value), by the wait's reason: `crate::host`'s card clock.
static HELD_US: [[std::sync::atomic::AtomicU64; WHY_COUNT]; 2] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; WHY_COUNT] }; 2];
/// Such stretches, per host queue, and the longest (us).
static HELD_N: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
static HELD_MOST_US: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// womm idle 2: where a texture send (the mip handles' copies, the
/// texture events' uploads) went: the copy queue, or the graphics queue and
/// why (`TEXSEND_`).
pub(crate) const TEXSEND_COPY: usize = 0;
/// `LARP_TEXSEND_COPY=0`, or not under Wine.
pub(crate) const TEXSEND_OFF: usize = 1;
/// A texture send of the same submission went to the graphics queue.
pub(crate) const TEXSEND_MIXED: usize = 2;
/// It writes a texture a slot or an object has shown (a list may read it).
pub(crate) const TEXSEND_SHOWN: usize = 3;
/// It writes or reads a loaded handle's texture (the title's object).
pub(crate) const TEXSEND_LOADED: usize = 4;
/// A copy between textures of different formats.
pub(crate) const TEXSEND_FORMAT: usize = 5;
static TEXSENDS: [[std::sync::atomic::AtomicU64; 6]; 2] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 6] }; 2];
/// The copy queue told to wait for the graphics queue's last texture send.
pub(crate) static TEXSEND_COPY_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A texture send of `kind` ([`SEND_MIP_HANDLES`] or
/// [`SEND_EVENT_TEXTURES`]) went where `path` says (`TEXSEND_`).
pub(crate) fn texsend(kind: usize, path: usize) {
    let row = usize::from(kind != SEND_MIP_HANDLES);
    if path < 6 {
        TEXSENDS[row][path].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The graphics queue was told to wait for compute flights by a send of the
/// layer's of `kind` (a `SEND_` place).
pub(crate) fn send_joined(kind: usize) {
    if kind < 6 {
        SEND_JOINS[kind].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Host queue `queue` stood `us` microseconds at a wait for the other,
/// put there for `why` (the card's clock).
pub(crate) fn held(queue: usize, why: usize, us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if why < WHY_COUNT {
        HELD_US[queue][why].fetch_add(us, Relaxed);
    }
    HELD_N[queue].fetch_add(1, Relaxed);
    HELD_MOST_US[queue].fetch_max(us, Relaxed);
}

/// The 30-s line of the joins (info; one line, at most every 30 s, from
/// the first send after the period).
fn joins_line() {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let last = LAST.load(Relaxed);
    if now < last + 30_000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let secs = (now - last).max(1) as f64 / 1000.0;
    let j = JOINS.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed)));
    let h = HELD_US.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / 1000.0));
    let n = HELD_N.each_ref().map(|c| c.swap(0, Relaxed));
    let most = HELD_MOST_US.each_ref().map(|c| c.swap(0, Relaxed) as f64 / 1000.0);
    let k = SEND_JOINS.each_ref().map(|c| c.swap(0, Relaxed));
    let t = TEXSENDS.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed)));
    let copy_waits = TEXSEND_COPY_WAITS.swap(0, Relaxed);
    let per = |q: usize| {
        format!(
            "{} waits (title {} shared {} send {} untold {} setup {} fetch {}), stood {:.1} ms in {} stretches \
             (title {:.1} shared {:.1} send {:.1} untold {:.1} setup {:.1} fetch {:.1}; longest {:.2} ms)",
            j[q].iter().sum::<u64>(),
            j[q][WHY_TITLE], j[q][WHY_SHARED], j[q][WHY_SEND], j[q][WHY_UNTOLD], j[q][WHY_SETUP], j[q][WHY_FETCH],
            h[q].iter().sum::<f64>(),
            n[q],
            h[q][WHY_TITLE], h[q][WHY_SHARED], h[q][WHY_SEND], h[q][WHY_UNTOLD], h[q][WHY_SETUP], h[q][WHY_FETCH],
            most[q],
        )
    };
    let tex = |r: usize| {
        format!(
            "copy queue {}, graphics {} (switch off/not Wine {}, after a graphics send {}, shown {}, loaded {}, formats {})",
            t[r][TEXSEND_COPY],
            t[r][1..].iter().sum::<u64>(),
            t[r][TEXSEND_OFF], t[r][TEXSEND_MIXED], t[r][TEXSEND_SHOWN], t[r][TEXSEND_LOADED], t[r][TEXSEND_FORMAT],
        )
    };
    tracing::info!(
        "womm idle host queue joins, last {secs:.0} s: graphics waited for compute: {}; compute waited for graphics: {}; \
         graphics waits asked by the layer's sends: readback {} event-textures {} mip-handles {} object-textures {} \
         copies {} tiles {}; texture sends (LARP_TEXSEND_COPY): mip handles {}, texture events {}; copy queue waits for a \
         graphics texture send {copy_waits}",
        per(GRAPHICS),
        per(COMPUTE),
        k[SEND_READBACK], k[SEND_EVENT_TEXTURES], k[SEND_MIP_HANDLES], k[SEND_OBJECT_TEXTURES], k[SEND_COPIES], k[SEND_TILES],
        tex(0),
        tex(1),
    );
    // womm upload-wait: the graphics-queue texture sends' waits, same window.
    crate::uploadwait::line(secs);
}
