//! Host queues of frame generation's own (off unless asked for).
//!
//! As it is, everything frame generation sends to the card goes to the
//! graphics host queue (`crate::queues::GRAPHICS`): the list that keeps the
//! title's picture and generates the frames before it, the lists that put a
//! picture into the window's buffer, and the swap chain's presents, which
//! the runtime under Wine (vkd3d-proton) runs on the thread and the Vulkan
//! queue of the host queue the swap chain was made on (the acquire of a
//! window image, its blit and the present itself). All of it stands between
//! the title's submissions, and none of it is work the title's next frame
//! waits for.
//!
//! Three switches move it, each by itself:
//!
//! - `LARP_FG_EVAL_QUEUE=compute` (the default; `direct`, or `off` for the
//!   graphics queue): the generation (DLSS's
//!   evaluations) runs on a queue of its own, the *evaluation* queue: a
//!   compute queue (under vkd3d-proton a queue of the card's compute-only
//!   family, which is what NVIDIA's cards run beside the graphics family's
//!   work; its lists are compute lists), or a second direct queue (a queue
//!   of the graphics family: the card runs those in turn, not together).
//!   With `LARP_FG_EVAL_SPLIT=1` it runs there in two lists, the first
//!   frame's and then the others' ([`evaluation_split`]).
//! - `LARP_FG_SHOW_QUEUE=1` (the default; `0`: off): the swap chain is made on a direct queue of
//!   its own (the *shown* queue), and the lists that put pictures into the
//!   window's buffers run there, so the presents leave the graphics
//!   queue's thread and Vulkan queue.
//! - `LARP_FG_QUEUE_OOB=1`: the queues of ours are named to the driver as
//!   out of band (NVAPI's `NvAPI_D3D12_NotifyOutOfBandCommandQueue`, which
//!   under Proton reaches `VK_NV_low_latency2`'s
//!   `vkQueueNotifyOutOfBandNV`): what Reflex measures of a frame is then
//!   the graphics queue's work alone.
//!
//! With a queue of ours in use a watchdog thread ([`watchdog`]) says when
//! a fence of ours stands still short of its last signal for half a second.
//!
//! What stays on the graphics queue in every mode is the copy of the
//! title's picture (and of the planes over it) into textures of ours: it
//! reads title textures, whose layouts and lifetime the layer orders on
//! that queue (`crate::barriers`, the flights of `crate::host`). **No list
//! on a queue of ours names a title texture, a title buffer or a slot of a
//! heap the title's shaders pick from**: they read and write textures of
//! frame generation's own (the kept picture, the generated ones, the input
//! copies, the colour without the interface) and the swap chain's buffers,
//! all held until the lists that name them have run (`crate::dlssfg`'s
//! retiring, by each queue's fence). So what the layer guards by its
//! submission numbers (`crate::host` `STARTED`/`FINISHED`: the hold of a
//! view's slot, the texture grace, the heaps kept) has nothing on these
//! queues to cover, and is as it was on the graphics queue.
//!
//! The queues are ordered by fence waits on the card
//! (`ID3D12CommandQueue::Wait`, at values already signalled), each put only
//! where the fence has not reached the value, in `crate::dlssfg`:
//!
//! - the generation behind the graphics queue's list that kept the title's
//!   picture, which is behind everything the title sent for the frame (its
//!   lists' copies of depth and motion vectors, the colour without the
//!   interface): the one wait a frame that is never met before it is put;
//! - a list that shows a picture, on the shown queue, behind the list that
//!   wrote it (the generation, or the keeping). **Where the pictures are
//!   shown on the graphics queue and generated on another, no wait is put
//!   on the graphics queue** (it would hold the title's next frame behind
//!   the generation, which is what the queue is there to avoid): the
//!   thread that shows the pictures (`crate::dlssfg`'s pacer) sends a
//!   generated picture's list only once the card has generated it;
//! - the other way round, what writes a texture of ours behind the last
//!   list that reads it on another queue: the next frame's keeping behind
//!   the shows of the frame before and its generation; the next generation
//!   behind the shows of the generated pictures; and a title submission
//!   with a list that copies a frame's depth and motion vectors or its
//!   colour without the interface behind the generation sent last
//!   ([`inputs_written`], from `crate::host`'s submission). These have
//!   nearly always run when the writer is sent (a frame's shows and its
//!   generation are over long before the next frame's present), so no wait
//!   is put; where one is, it is exact;
//! - a present the layer makes itself (frame generation off or stepped
//!   aside: the present's copy runs on the graphics queue): the graphics
//!   queue's list behind everything the shown queue was sent
//!   ([`before_buffer_written`]: a buffer of the swap chain is written
//!   again only when its last picture has left it), and the present behind
//!   the graphics queue's work ([`Own::present`]).
//!
//! With the pictures on a queue of their own a list runs when it is sent,
//! not behind what the title sent to the graphics queue before it (4 to
//! 11 ms of work where the card is the limit): `LARP_FG_PICTURE_SETS=2` (the
//! default; `1`: one set)
//! (`crate::dlssfg`'s `picture_sets`) then lets a frame's pictures be shown
//! at even steps from when the card has generated the first.
//!
//! `LARP_FG_STATS=1` (any mode, the graphics queue's too): a line every
//! five seconds of when the card had run frame generation's lists
//! ([`watch`]): how even the pictures reach the window's buffers on the
//! card, which the times of the calls that show them do not say.
//!
//! None of the switches changes what a pipeline is described as: the warm
//! manifest leaves them out of its identity
//! (`crate::pipeline::manifest`'s `RUNTIME_ONLY`).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    D3D12_FENCE_FLAG_NONE, ID3D12CommandAllocator, ID3D12CommandQueue, ID3D12Device, ID3D12Fence,
    ID3D12GraphicsCommandList,
};
use windows::Win32::Graphics::Dxgi::{DXGI_PRESENT, IDXGISwapChain3};
use windows::core::Interface;

/// The queues a list of frame generation's may run on: the graphics host
/// queue, the queue of the window's pictures (the swap chain's), and the
/// generation's own.
pub(crate) const LANES: usize = 3;
pub(crate) const GRAPHICS: usize = 0;
pub(crate) const SHOWN: usize = 1;
pub(crate) const EVALUATION: usize = 2;

/// What `LARP_FG_EVAL_QUEUE` asks for (the module's comment).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Evaluation {
    /// On the graphics queue, as ever.
    Graphics,
    /// On a compute queue of its own.
    Compute,
    /// On a second direct queue of its own.
    Direct,
}

const EVALUATION_WORDS: [&str; 4] = ["off", "compute", "direct", "0"];

fn evaluation_of(word: Option<&str>) -> Evaluation {
    match word {
        Some("compute") => Evaluation::Compute,
        Some("direct") => Evaluation::Direct,
        _ => Evaluation::Graphics,
    }
}

/// Where the generation is asked to run: a compute queue of its own
/// unless `LARP_FG_EVAL_QUEUE` says otherwise (`off` or `0`: the graphics
/// queue); read once.
fn asked_evaluation() -> Evaluation {
    static ASKED: OnceLock<Evaluation> = OnceLock::new();
    *ASKED.get_or_init(|| match std::env::var_os("LARP_FG_EVAL_QUEUE") {
        None => Evaluation::Compute,
        Some(_) => evaluation_of(larp_core::switch::word("LARP_FG_EVAL_QUEUE", &EVALUATION_WORDS)),
    })
}

/// A switch that is on unless set to an off word.
fn on_unless_off(name: &str) -> bool {
    std::env::var_os(name).is_none() || larp_core::switch::on(name)
}

/// Whether the window's pictures are asked to go to a queue of their own
/// (`LARP_FG_SHOW_QUEUE`, on unless `0`); read once.
fn asked_shown() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| on_unless_off("LARP_FG_SHOW_QUEUE"))
}

/// The switches as they were read, for `crate::dlssfg`'s start-up line.
pub(crate) fn switches() -> String {
    format!(
        "LARP_FG_EVAL_QUEUE={:?} (in use: {}) LARP_FG_SHOW_QUEUE={} (in use: {}) LARP_FG_EVAL_SPLIT={} LARP_FG_QUEUE_OOB={} \
         LARP_FG_STATS={}",
        asked_evaluation(),
        LANE_NAMES[evaluation_lane()],
        u8::from(asked_shown()),
        shown().is_some(),
        u8::from(evaluation_split()),
        u8::from(larp_core::switch::on("LARP_FG_QUEUE_OOB")),
        u8::from(stats()),
    )
}

/// `LARP_FG_EVAL_SPLIT=1`: a generation on the evaluation queue runs in two
/// lists, the first frame's and then the others', each with the queue's
/// fence signalled behind it: the first generated picture is there to show
/// when the first list has run, about a third of the generation's time in,
/// not when all of it has. Read once.
pub(crate) fn evaluation_split() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| larp_core::switch::on("LARP_FG_EVAL_SPLIT"))
}

/// A queue of frame generation's own: its fence, signalled behind each list
/// sent to it, and an empty list for [`Own::mark`].
pub(crate) struct Own {
    queue: ID3D12CommandQueue,
    kind: D3D12_COMMAND_LIST_TYPE,
    fence: ID3D12Fence,
    /// The last value signalled. Held for every call on the queue
    /// (`ExecuteCommandLists`, `Signal`, `Wait`, the swap chain's
    /// `Present`): they come from the thread that presents the title's
    /// frames and from the pacer's.
    sent: Mutex<u64>,
    /// The same value, for readers without the lock.
    signalled: AtomicU64,
    /// Something went to the queue since the last [`Own::mark`], and that
    /// mark's value.
    used: AtomicBool,
    marked: AtomicU64,
    /// A closed list with nothing in it, of the queue's kind, and its
    /// allocator: never reset, so it runs any number of times.
    nothing: (ID3D12CommandAllocator, ID3D12GraphicsCommandList),
    /// The last wait put on the queue for another's fence: that fence (as
    /// its address) and the value, for [`watchdog`]'s line.
    waited: (AtomicUsize, AtomicU64),
}

// SAFETY: D3D12 queues, fences, allocators and closed lists are
// free-threaded; the calls on the queue are made under `sent`.
unsafe impl Send for Own {}
// SAFETY: as above.
unsafe impl Sync for Own {}

/// Waits put on a queue of ours for another queue's fence, and on a host
/// queue for one of ours, since the last line of [`watch`]'s.
static WAITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Own {
    fn new(device: &ID3D12Device, kind: D3D12_COMMAND_LIST_TYPE) -> windows::core::Result<Own> {
        // SAFETY: plain object creation.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() })?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None)?;
            list.Close()?;
            Ok(Own {
                queue,
                kind,
                fence,
                sent: Mutex::new(0),
                signalled: AtomicU64::new(0),
                used: AtomicBool::new(false),
                marked: AtomicU64::new(0),
                nothing: (allocator, list),
                waited: (AtomicUsize::new(0), AtomicU64::new(0)),
            })
        }
    }

    /// The kind of list the queue runs.
    pub(crate) fn kind(&self) -> D3D12_COMMAND_LIST_TYPE {
        self.kind
    }

    pub(crate) fn fence(&self) -> &ID3D12Fence {
        &self.fence
    }

    /// The last value signalled on the queue's fence.
    pub(crate) fn signalled(&self) -> u64 {
        self.signalled.load(Acquire)
    }

    /// The value of the queue's fence the card has reached.
    pub(crate) fn completed(&self) -> u64 {
        // SAFETY: our fence.
        unsafe { self.fence.GetCompletedValue() }
    }

    /// Runs `list`, a closed list of the queue's kind, behind everything
    /// sent to the queue so far and behind `after` (other queues' fences,
    /// each at a value whose signal is on its queue; a wait is put only for
    /// one the card has not reached), and signals the queue's fence behind
    /// it: the value.
    pub(crate) fn run(&self, list: &ID3D12GraphicsCommandList, after: &[(&ID3D12Fence, u64)]) -> windows::core::Result<u64> {
        let list = list.cast()?;
        let mut sent = self.sent.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: our queue and fence; a closed list; fences at values
        // already signalled.
        unsafe {
            for &(fence, value) in after {
                if value != 0 && fence.GetCompletedValue() < value {
                    self.queue.Wait(fence, value)?;
                    self.waited.0.store(fence.as_raw() as usize, Relaxed);
                    self.waited.1.store(value, Relaxed);
                    WAITS[0].fetch_add(1, Relaxed);
                }
            }
            self.queue.ExecuteCommandLists(&[Some(list)]);
            let value = *sent + 1;
            self.queue.Signal(&self.fence, value)?;
            *sent = value;
            self.signalled.store(value, Release);
            self.used.store(true, Release);
            Ok(value)
        }
    }

    /// Presents `swap_chain`, which was made on this queue, behind
    /// everything sent to the queue so far and behind `after` (as for
    /// [`Own::run`]: the graphics queue's fence where a list there wrote
    /// the buffer presented).
    pub(crate) fn present(
        &self,
        swap_chain: &IDXGISwapChain3,
        flags: DXGI_PRESENT,
        after: Option<(&ID3D12Fence, u64)>,
    ) -> windows::core::HRESULT {
        let _sent = self.sent.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: our queue, the swap chain made on it, a fence at a value
        // already signalled.
        unsafe {
            if let Some((fence, value)) = after
                && value != 0
                && fence.GetCompletedValue() < value
            {
                if let Err(e) = self.queue.Wait(fence, value) {
                    return e.code();
                }
                self.waited.0.store(fence.as_raw() as usize, Relaxed);
                self.waited.1.store(value, Relaxed);
                WAITS[0].fetch_add(1, Relaxed);
            }
            self.used.store(true, Release);
            swap_chain.Present(0, flags)
        }
    }

    /// A value of the queue's fence the card reaches once it has run
    /// everything sent to the queue so far, the runtime's own work behind a
    /// present included (under vkd3d-proton the blit of the buffer
    /// presented is a submission of its own behind the lists, which a
    /// signal alone does not stand behind: an empty list is run for it to
    /// stand behind). The last mark's value again if nothing went to the
    /// queue since.
    fn mark(&self) -> u64 {
        let mut sent = self.sent.lock().unwrap_or_else(|e| e.into_inner());
        if !self.used.swap(false, Acquire) {
            return self.marked.load(Acquire);
        }
        let Ok(list) = self.nothing.1.cast() else { return self.marked.load(Acquire) };
        // SAFETY: our queue and fence; a closed list that is never reset.
        unsafe {
            self.queue.ExecuteCommandLists(&[Some(list)]);
            let value = *sent + 1;
            if self.queue.Signal(&self.fence, value).is_err() {
                return self.marked.load(Acquire);
            }
            *sent = value;
            self.signalled.store(value, Release);
            self.marked.store(value, Release);
            value
        }
    }
}

/// The queues of a run, made once.
struct Queues {
    shown: Option<Own>,
    evaluation: Option<Own>,
}

static QUEUES: OnceLock<Queues> = OnceLock::new();

/// The swap chain in use was made on the shown queue.
static IN_USE: AtomicBool = AtomicBool::new(false);

/// The generation went back to the graphics queue for the rest of the run
/// ([`evaluation_failed`]).
static EVALUATION_OFF: AtomicBool = AtomicBool::new(false);

/// Generations in a row that failed on the evaluation queue.
static EVALUATION_FAILURES: AtomicU32 = AtomicU32::new(0);

/// Makes the queues asked for, once (`crate::host`, where the swap chain is
/// made, and `crate::dlssfg`, where frame generation goes on).
fn queues(device: &ID3D12Device) -> &'static Queues {
    QUEUES.get_or_init(|| {
        let make = |what: &str, kind: D3D12_COMMAND_LIST_TYPE| match Own::new(device, kind) {
            Ok(own) => Some(own),
            Err(e) => {
                tracing::warn!(error = %e, "frame generation's queues: {what} not made; that work stays on the graphics queue");
                None
            }
        };
        let shown = asked_shown().then(|| make("the queue of the window's pictures", D3D12_COMMAND_LIST_TYPE_DIRECT)).flatten();
        let evaluation = match asked_evaluation() {
            Evaluation::Graphics => None,
            Evaluation::Compute => make("the generation's compute queue", D3D12_COMMAND_LIST_TYPE_COMPUTE),
            Evaluation::Direct => make("the generation's direct queue", D3D12_COMMAND_LIST_TYPE_DIRECT),
        };
        if larp_core::switch::on("LARP_FG_QUEUE_OOB") && (shown.is_some() || evaluation.is_some()) {
            // The shown queue presents; the generation's renders.
            let told = [
                shown.as_ref().map(|q| crate::reflex::out_of_band(&q.queue, true)),
                evaluation.as_ref().map(|q| crate::reflex::out_of_band(&q.queue, false)),
            ];
            tracing::info!(?told, "frame generation's queues: named to the driver as out of band (LARP_FG_QUEUE_OOB)");
        }
        if shown.is_some() || evaluation.is_some() {
            tracing::info!(
                "frame generation's queues: the window's pictures and the swap chain's presents {} (LARP_FG_SHOW_QUEUE); \
                 the generation {} (LARP_FG_EVAL_QUEUE)",
                if shown.is_some() { "on a direct queue of their own" } else { "on the graphics queue" },
                match evaluation.as_ref().map(|q| q.kind) {
                    None => "on the graphics queue",
                    Some(D3D12_COMMAND_LIST_TYPE_COMPUTE) => "on a compute queue of its own",
                    Some(_) => "on a direct queue of its own",
                }
            );
        }
        if shown.is_some() || evaluation.is_some() {
            let _ = std::thread::Builder::new().name("larp-fg-watchdog".into()).spawn(watchdog);
        }
        Queues { shown, evaluation }
    })
}

/// The queues are made, if any is asked for and none was made yet
/// (`crate::dlssfg`, where frame generation goes on).
pub(crate) fn prepare(device: &ID3D12Device) {
    let _ = queues(device);
}

/// The queue the swap chain is to be made on, if it is one of ours
/// (`crate::host`, where the swap chain is made); [`swap_chain_made`] says
/// whether it was.
pub(crate) fn for_swap_chain(device: &ID3D12Device) -> Option<&'static ID3D12CommandQueue> {
    queues(device).shown.as_ref().map(|q| &q.queue)
}

/// The swap chain now in use was made on the shown queue (`on`) or on the
/// graphics queue.
pub(crate) fn swap_chain_made(on: bool) {
    IN_USE.store(on, Release);
}

/// The shown queue, where the swap chain in use was made on it.
pub(crate) fn shown() -> Option<&'static Own> {
    if !IN_USE.load(Acquire) {
        return None;
    }
    QUEUES.get()?.shown.as_ref()
}

/// The evaluation queue, where there is one (whether or not the
/// generation has since gone back to the graphics queue: what was sent to
/// it before is still ordered by its fence).
fn evaluation() -> Option<&'static Own> {
    QUEUES.get()?.evaluation.as_ref()
}

/// The queue of lane `lane`, if it is one of ours and in use.
pub(crate) fn own(lane: usize) -> Option<&'static Own> {
    match lane {
        SHOWN => shown(),
        EVALUATION => evaluation(),
        _ => None,
    }
}

/// The lane the lists that put a picture into the window's buffer run on.
pub(crate) fn show_lane() -> usize {
    if shown().is_some() { SHOWN } else { GRAPHICS }
}

/// The lane DLSS's generation runs on: the evaluation queue's, unless
/// there is none or the generation went back to the graphics queue
/// ([`evaluation_ran`]).
pub(crate) fn evaluation_lane() -> usize {
    if evaluation().is_some() && !EVALUATION_OFF.load(Acquire) { EVALUATION } else { GRAPHICS }
}

/// Whether a list of the generation's may be a compute list: its states of
/// rest are then ones a compute list may name. (By what is asked, for the
/// whole run: pictures made in one state stay in it.)
pub(crate) fn evaluation_is_compute() -> bool {
    asked_evaluation() == Evaluation::Compute
}

/// A generation on the evaluation queue failed (`failed`) or went through:
/// at the second failure in a row the generation goes back to the graphics
/// queue for the rest of the run, where it has always worked; said once.
pub(crate) fn evaluation_ran(failed: bool) {
    if !failed {
        EVALUATION_FAILURES.store(0, Relaxed);
        return;
    }
    if EVALUATION_FAILURES.fetch_add(1, Relaxed) + 1 >= 2 && !EVALUATION_OFF.swap(true, Release) {
        tracing::warn!(
            "frame generation's queues: the generation failed twice in a row on its own queue (LARP_FG_EVAL_QUEUE); \
             it runs on the graphics queue for the rest of the run"
        );
    }
}

/// The values of the lanes' fences the card has reached; of a lane that is
/// no queue of ours in use, the highest there is (nothing waits for it).
/// `graphics`: frame generation's own fence on the graphics queue.
pub(crate) fn finished(graphics: &ID3D12Fence) -> [u64; LANES] {
    // SAFETY: the caller's fence.
    let mut finished = [unsafe { graphics.GetCompletedValue() }, u64::MAX, u64::MAX];
    for lane in [SHOWN, EVALUATION] {
        if let Some(own) = own(lane) {
            finished[lane] = own.completed();
        }
    }
    finished
}

/// The values last signalled on the lanes' fences (0 for a lane that is no
/// queue of ours in use); `graphics`: the value last signalled on frame
/// generation's own fence on the graphics queue.
pub(crate) fn signalled(graphics: u64) -> [u64; LANES] {
    let mut signalled = [graphics, 0, 0];
    for lane in [SHOWN, EVALUATION] {
        if let Some(own) = own(lane) {
            signalled[lane] = own.signalled();
        }
    }
    signalled
}

/// The value of the evaluation lane's fence behind the generation sent
/// last to a queue of ours (0: none yet).
static GENERATED_AT: AtomicU64 = AtomicU64::new(0);

/// A generation was sent to a queue of ours, whose fence was signalled at
/// `value` behind it.
pub(crate) fn generation_sent(value: u64) {
    GENERATED_AT.store(value, Release);
}

/// A list of a submission to host queue `queue` writes a texture of ours
/// that the generation reads (a frame's copies of depth and motion vectors,
/// its colour without the interface: `crate::host`'s submission, before the
/// lists go to the queue): the queue is put behind the generation sent
/// last, unless the card has run it. Nothing where the generation runs on
/// the graphics queue. (By the queue there is, whether or not the
/// generation has since gone back to the graphics queue: one sent before
/// may still run.)
pub(crate) fn inputs_written(host: &crate::host::Host, queue: usize) {
    let Some(own) = evaluation() else { return };
    let value = GENERATED_AT.load(Acquire);
    if value != 0 && own.completed() < value {
        host.queue_wait(queue, &own.fence, value);
        host_waited(queue, EVALUATION, value);
        WAITS[1].fetch_add(1, Relaxed);
    }
}

/// A list on the graphics queue is about to write one of the swap chain's
/// buffers (the present's copy, where frame generation does not show the
/// frame): with the swap chain on the shown queue, the graphics queue is
/// put behind everything that queue was sent, the window's pictures
/// included, unless the card has run it all.
pub(crate) fn before_buffer_written(host: &crate::host::Host) {
    let Some(shown) = shown() else { return };
    let value = shown.mark();
    if value != 0 && shown.completed() < value {
        host.queue_wait(crate::queues::GRAPHICS, &shown.fence, value);
        host_waited(crate::queues::GRAPHICS, SHOWN, value);
        WAITS[1].fetch_add(1, Relaxed);
    }
}

/// Whether the card's time of frame generation's lists is watched
/// (`LARP_FG_STATS`).
pub(crate) fn stats() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_FG_STATS"))
}

/// What a watched list of frame generation's did.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Did {
    /// Kept the title's picture (the graphics queue's list, where the
    /// generation runs on another queue).
    Kept,
    /// Generated the frames (with the keeping, where both are one list),
    /// or the last of them where the generation is two lists.
    Generated,
    /// Generated the first frame, where the generation is two lists
    /// ([`evaluation_split`]).
    GeneratedFirst,
    /// Put a generated picture into the window's buffer.
    ShownGenerated,
    /// Put the title's own picture into the window's buffer.
    ShownKept,
}

struct Watched {
    fence: ID3D12Fence,
    value: u64,
    did: Did,
    /// When the list was sent, and the title's present it belongs to.
    sent: Instant,
    present: Instant,
}

// SAFETY: a fence, which is free-threaded, and plain values.
unsafe impl Send for Watched {}

/// What the watchers saw since the last line, microseconds.
#[derive(Default)]
struct Seen {
    since: Option<Instant>,
    /// When the card had last put a picture into the window's buffer.
    last_shown: Option<Instant>,
    /// Between two pictures in the window's buffer, ending on a generated
    /// one and on the title's own.
    into_generated: Vec<u32>,
    into_kept: Vec<u32>,
    /// From the call that shows a picture to the card having copied it.
    show_took: Vec<u32>,
    /// From the title's present to its picture kept, to its frames
    /// generated; and from kept to generated where they are two lists.
    kept_after: Vec<u32>,
    generated_after: Vec<u32>,
    generation: Vec<u32>,
    /// From the title's present to its first frame generated, where the
    /// generation is two lists.
    first_after: Vec<u32>,
    /// When the card had kept the picture of a present, by the present.
    kept_at: Option<(Instant, Instant)>,
    /// Lists whose fence was not reached within the watcher's patience.
    lost: u64,
}

static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

fn us(d: Duration) -> u32 {
    d.as_micros().min(u128::from(u32::MAX)) as u32
}

fn seen(item: &Watched, at: Option<Instant>) {
    use crate::dlssfg::percentile;
    let mut slot = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = slot.get_or_insert_with(Seen::default);
    let Some(at) = at else {
        seen.lost += 1;
        return;
    };
    let since = *seen.since.get_or_insert(at);
    match item.did {
        Did::Kept => {
            seen.kept_after.push(us(at.saturating_duration_since(item.present)));
            seen.kept_at = Some((item.present, at));
        }
        Did::GeneratedFirst => seen.first_after.push(us(at.saturating_duration_since(item.present))),
        Did::Generated => {
            seen.generated_after.push(us(at.saturating_duration_since(item.present)));
            if let Some((present, kept)) = seen.kept_at
                && present == item.present
            {
                seen.generation.push(us(at.saturating_duration_since(kept)));
            }
        }
        Did::ShownGenerated | Did::ShownKept => {
            seen.show_took.push(us(at.saturating_duration_since(item.sent)));
            if let Some(before) = seen.last_shown.replace(at) {
                let step = us(at.saturating_duration_since(before));
                if item.did == Did::ShownKept { seen.into_kept.push(step) } else { seen.into_generated.push(step) }
            }
        }
    }
    let over = at.saturating_duration_since(since);
    if over < Duration::from_secs(5) {
        return;
    }
    let shown = (seen.into_generated.len() + seen.into_kept.len()) as f64 / over.as_secs_f64().max(1e-3);
    let (into_generated, into_kept) =
        (percentile(&mut seen.into_generated, 0.5), percentile(&mut seen.into_kept, 0.5));
    let mut all: Vec<u32> = seen.into_generated.iter().chain(&seen.into_kept).copied().collect();
    let p = |v: &mut Vec<u32>, share: f64| percentile(v, share);
    let line = format!(
        "frame generation on the card (LARP_FG_STATS; pictures on the {} queue, generation on the {} queue): {shown:.1} \
         pictures/s into the window's buffer; between them median {:.2} ms, 95th percentile {:.2}, 99th {:.2}, longest \
         {:.2}; median into a generated one {into_generated:.2} ms, into the title's {into_kept:.2} ms; a picture there \
         {:.2} ms after the call that shows it (median; 95th {:.2}); after the title's present its picture kept {:.2} ms \
         (median; 95th {:.2}; 0: one list with the generation), its first frame generated {:.2} ms (95th {:.2}; 0: \
         one list for all), its frames generated {:.2} ms (95th {:.2}), the generation alone {:.2} ms (95th {:.2}; over \
         {} frames); waits put on our queues {}, on a host queue for ours {}; lists not seen run {}",
        if show_lane() == SHOWN { "shown" } else { "graphics" },
        match evaluation().filter(|_| evaluation_lane() == EVALUATION).map(|q| q.kind) {
            None => "graphics",
            Some(D3D12_COMMAND_LIST_TYPE_COMPUTE) => "compute",
            Some(_) => "direct",
        },
        p(&mut all, 0.5),
        p(&mut all, 0.95),
        p(&mut all, 0.99),
        p(&mut all, 1.0),
        p(&mut seen.show_took, 0.5),
        p(&mut seen.show_took, 0.95),
        p(&mut seen.kept_after, 0.5),
        p(&mut seen.kept_after, 0.95),
        p(&mut seen.first_after, 0.5),
        p(&mut seen.first_after, 0.95),
        p(&mut seen.generated_after, 0.5),
        p(&mut seen.generated_after, 0.95),
        p(&mut seen.generation, 0.5),
        p(&mut seen.generation, 0.95),
        seen.generation.len(),
        WAITS[0].swap(0, Relaxed),
        WAITS[1].swap(0, Relaxed),
        seen.lost,
    );
    let (last_shown, kept_at) = (seen.last_shown, seen.kept_at);
    *seen = Seen { since: Some(at), last_shown, kept_at, ..Seen::default() };
    drop(slot);
    tracing::info!("{line}");
}

/// The watcher of one lane's lists: each in the order sent, its fence
/// waited for (bounded: a removed device never signals).
fn watcher(items: std::sync::mpsc::Receiver<Watched>) {
    use windows::Win32::Foundation::WAIT_OBJECT_0;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    // SAFETY: plain object creation.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else { return };
    for item in items {
        // SAFETY: a live fence and our event.
        let at = unsafe {
            if item.fence.GetCompletedValue() >= item.value {
                Some(Instant::now())
            } else if item.fence.SetEventOnCompletion(item.value, event).is_ok()
                && WaitForSingleObject(event, 2000) == WAIT_OBJECT_0
            {
                Some(Instant::now())
            } else {
                None
            }
        };
        seen(&item, at);
    }
}

/// A list of frame generation's was sent to lane `lane`, with `fence`
/// signalled at `value` behind it: with [`stats`], a thread of the lane's
/// notes when the card has run it. `present`: the title's present the list
/// belongs to.
pub(crate) fn watch(lane: usize, fence: &ID3D12Fence, value: u64, did: Did, present: Instant) {
    if !stats() {
        return;
    }
    static WATCHERS: [OnceLock<Option<Mutex<std::sync::mpsc::Sender<Watched>>>>; LANES] = [const { OnceLock::new() }; LANES];
    let watcher = WATCHERS[lane].get_or_init(|| {
        let (to, from) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name(format!("larp-fg-watch-{lane}"))
            .spawn(move || watcher(from))
            .ok()
            .map(|_| Mutex::new(to))
    });
    if let Some(to) = watcher {
        let item = Watched { fence: fence.clone(), value, did, sent: Instant::now(), present };
        let _ = to.lock().unwrap_or_else(|e| e.into_inner()).send(item);
    }
}

#[cfg(test)]
mod tests {
    use super::{Evaluation, evaluation_of};

    #[test]
    fn the_generation_stays_on_the_graphics_queue_unless_a_queue_is_named() {
        assert_eq!(evaluation_of(None), Evaluation::Graphics);
        assert_eq!(evaluation_of(Some("off")), Evaluation::Graphics);
        assert_eq!(evaluation_of(Some("0")), Evaluation::Graphics);
        assert_eq!(evaluation_of(Some("compute")), Evaluation::Compute);
        assert_eq!(evaluation_of(Some("direct")), Evaluation::Direct);
    }
}

/// The last wait a host queue was told to put for a queue of ours: the
/// host queue, our lane and the value, for [`watchdog`]'s line.
static HOST_WAITED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn host_waited(queue: usize, lane: usize, value: u64) {
    HOST_WAITED[0].store(queue as u64, Relaxed);
    HOST_WAITED[1].store(lane as u64, Relaxed);
    HOST_WAITED[2].store(value, Relaxed);
}

/// Frame generation's own fence on the graphics queue
/// (`crate::dlssfg`'s), and the value last signalled on it: the graphics
/// lane, for [`watchdog`].
static GRAPHICS_FENCE: Mutex<Option<ID3D12Fence>> = Mutex::new(None);
static GRAPHICS_SIGNALLED: AtomicU64 = AtomicU64::new(0);

/// What `crate::dlssfg` says of the pictures that wait, for [`watchdog`]'s
/// line (it must not block).
static DESCRIBE: OnceLock<fn() -> String> = OnceLock::new();

/// Frame generation's fence on the graphics queue is `fence` from now on
/// (a new swap chain's), and `describe` says what waits to be shown.
pub(crate) fn watch_graphics(fence: &ID3D12Fence, describe: fn() -> String) {
    *GRAPHICS_FENCE.lock().unwrap_or_else(|e| e.into_inner()) = Some(fence.clone());
    GRAPHICS_SIGNALLED.store(0, Relaxed);
    let _ = DESCRIBE.set(describe);
}

/// A list of frame generation's on the graphics queue was sent, with its
/// fence signalled at `value` behind it.
pub(crate) fn graphics_signalled(value: u64) {
    GRAPHICS_SIGNALLED.store(value, Relaxed);
}

/// The lanes' names, for the watchdog's line.
const LANE_NAMES: [&str; LANES] = ["graphics", "shown", "evaluation"];

/// A cheap watchdog, run where a queue of ours is in use: four times a
/// second it reads each lane's fence, and where one has stood still for
/// half a second or more short of the value last signalled on it (the card
/// has not run a list of ours sent that long ago: a fence never signalled,
/// a wait that never ends, a hung card), it says so: every lane's fence
/// values, the last wait put on each queue of ours and on a host queue for
/// ours, and what waits to be shown. At most once every five seconds; a
/// line that is never written costs nothing.
fn watchdog() {
    let mut seen: [(u64, Option<Instant>); LANES] = [(0, None); LANES];
    let mut said: Option<Instant> = None;
    loop {
        std::thread::sleep(Duration::from_millis(250));
        let now = Instant::now();
        let graphics = GRAPHICS_FENCE.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut values = [(0u64, 0u64); LANES];
        let mut fences = [0usize; LANES];
        if let Some(fence) = &graphics {
            // SAFETY: a live fence (a clone is held).
            values[GRAPHICS] = (unsafe { fence.GetCompletedValue() }, GRAPHICS_SIGNALLED.load(Relaxed));
            fences[GRAPHICS] = fence.as_raw() as usize;
        }
        let queues = QUEUES.get();
        for (lane, own) in [(SHOWN, queues.and_then(|q| q.shown.as_ref())), (EVALUATION, queues.and_then(|q| q.evaluation.as_ref()))] {
            if let Some(own) = own {
                values[lane] = (own.completed(), own.signalled());
                fences[lane] = own.fence.as_raw() as usize;
            }
        }
        let mut stuck = Duration::ZERO;
        for lane in 0..LANES {
            let (completed, signalled) = values[lane];
            // (A removed device's fence reads the highest value: not behind.)
            if completed < signalled {
                match seen[lane] {
                    (was, Some(since)) if was == completed => stuck = stuck.max(now - since),
                    _ => seen[lane] = (completed, Some(now)),
                }
            } else {
                seen[lane] = (completed, None);
            }
        }
        if stuck < Duration::from_millis(500) || said.is_some_and(|t| now - t < Duration::from_secs(5)) {
            continue;
        }
        said = Some(now);
        let name_of = |fence: usize| fences.iter().position(|&f| f != 0 && f == fence).map_or("another fence", |l| LANE_NAMES[l]);
        let lanes = (0..LANES)
            .filter(|&l| fences[l] != 0)
            .map(|l| format!("{} {}/{}", LANE_NAMES[l], values[l].0, values[l].1))
            .collect::<Vec<_>>()
            .join(", ");
        let waits = [(SHOWN, queues.and_then(|q| q.shown.as_ref())), (EVALUATION, queues.and_then(|q| q.evaluation.as_ref()))]
            .into_iter()
            .filter_map(|(lane, own)| own.map(|own| (lane, own)))
            .map(|(lane, own)| format!("{} on {} {}", LANE_NAMES[lane], name_of(own.waited.0.load(Relaxed)), own.waited.1.load(Relaxed)))
            .collect::<Vec<_>>()
            .join(", ");
        let host = [0, 1, 2].map(|i| HOST_WAITED[i].load(Relaxed));
        let state = DESCRIBE.get().map_or_else(String::new, |describe| describe());
        tracing::warn!(
            "frame generation's queues: a fence of ours has stood still for {} ms short of its last signal \
             (completed/signalled: {lanes}; last waits of our queues: {waits}; last host queue wait: queue {} on {} {}; \
             in use: shown {}, evaluation lane {}); {state}",
            stuck.as_millis(),
            host[0],
            LANE_NAMES.get(host[1] as usize).copied().unwrap_or("?"),
            host[2],
            shown().is_some(),
            LANE_NAMES[evaluation_lane()],
        );
    }
}
