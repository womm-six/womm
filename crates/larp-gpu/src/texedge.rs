//! womm tex (cutscene stutter):
//! the 0.3-0.6 s picture freezes with the card's memory at its budget.
//!
//! **Diagnostics (always on, said only above thresholds).**
//! - A host texture placed in a heap (`crate::texheap::texture`) that took
//!   [`SLOW_MAKE`] or more: its time split into the size queries, the
//!   allocator's piece (which includes any heap it made) and
//!   `CreatePlacedResource`, with the card's figures and the thread.
//! - An ask for a mip texture (`crate::texevents::Hosted::texture`) that
//!   waited [`SLOW_WAIT`] or more for one of the mip-ahead threads making the
//!   same texture (the `OnceLock`): who asked (slot, drain) and how long.
//! - The slow mip send line (`crate::mipslice`) splits "list record +
//!   submit" ([`Split`]).
//!
//! **`LARP_MIPS_EDGE` (opt-in, `=1`).** The mip-ahead threads
//! (`crate::mipsahead`) take textures a slot or object already asked for,
//! or a loaded handle's, before the others (looking [`LOOK_SHOWN`] deep), so
//! the send's must-go ops find them made instead of making them on the
//! submit thread. While the use is over the target (`crate::cardmem`
//! `over_target`), only one of them makes at a time. Exact: the same
//! textures, made by the same call; only order and overlap change.
//!
//! **`LARP_GRACE_EDGE_MB=<n>` (opt-in).** While the use is over the target,
//! the streamed textures' release grace (`crate::host` `bury_late`) is capped
//! at `n` MB instead of `LARP_STREAMED_GRACE_MB`: their pieces go back to the
//! heaps sooner, so new textures find room there instead of heaps being
//! made at the edge. The heaps themselves stay (their own 30-s grace). The
//! lower cap lets go only of textures in the grace for at least
//! `LARP_GRACE_EDGE_MIN_MS` (default 16,000), past the title's late reads.
//!
//! **Pressure for a scripted bench.** `LARP_VRAM_BUDGET_MB=<n>`: the layer
//! goes by a budget of at most `n` MB (as `--card-budget`; the lower holds):
//! its trims, spares and targets act as on a smaller card, the driver does
//! not. `LARP_VRAM_BALLAST_MB=<n>`: at the first look at the card's memory
//! the layer makes `n` MB of heaps in the card's memory (256 MB each) and
//! holds them for the run, so the real use is that much higher and the
//! driver's own budget edge comes `n` MB sooner.
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// A placed texture's making this long is said.
pub(crate) const SLOW_MAKE: Duration = Duration::from_millis(50);
/// A wait for a mip-ahead thread's making this long is said.
pub(crate) const SLOW_WAIT: Duration = Duration::from_millis(20);
/// How deep the mip-ahead threads look for a shown texture.
pub(crate) const LOOK_SHOWN: usize = 512;

fn number(var: &str) -> Option<u64> {
    std::env::var(var).ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n > 0)
}

/// `LARP_MIPS_EDGE`: on with `1`/`on`/`true`/`yes`; unset or anything else off.
pub(crate) fn mips_edge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_MIPS_EDGE")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"));
        tracing::info!(
            on,
            "perf: womm tex: mip-ahead threads make shown textures first, and one at a time while the card's use \
             is over the target (LARP_MIPS_EDGE)"
        );
        on
    })
}

/// `LARP_GRACE_EDGE_MB`: the streamed grace's cap over the target, bytes.
pub(crate) fn grace_edge() -> Option<u64> {
    static MB: OnceLock<Option<u64>> = OnceLock::new();
    let mb = *MB.get_or_init(|| {
        let mb = number("LARP_GRACE_EDGE_MB");
        tracing::info!(
            "perf: womm tex: streamed textures' release grace while the card's use is over the target: {} \
             (LARP_GRACE_EDGE_MB)",
            mb.map_or("as at any time".to_owned(), |m| format!("at most {m} MB"))
        );
        mb
    });
    mb.map(|m| m << 20)
}

/// `LARP_GRACE_EDGE_MIN_MS` (default 16,000): the shortest stay in the
/// grace before [`grace_edge`]'s lower cap may let a streamed texture go.
/// The title reads streamed textures 5 to 15 s after it let them go (see
/// `crate::host` `texture_grace`); with no floor the edge let them go at
/// once, and a read of one was an MMU fault and a device removal
/// (an Xid 13 after 3 h 50 min, shortest stay 0 ms).
pub(crate) fn grace_edge_min() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        let ms = number("LARP_GRACE_EDGE_MIN_MS").unwrap_or(16_000);
        tracing::info!(
            "perf: streamed textures let go by the lower grace cap over the target stay at least {ms} ms \
             (LARP_GRACE_EDGE_MIN_MS)"
        );
        ms
    }))
}

/// `LARP_MEM_SAMPLE_MS=<n>` (opt-in): a thread asks the system for the
/// card's memory every `n` ms and says each change of 64 MB or more in the
/// card's own use, its budget or the PC's shared with the card, with the
/// time between the two samples. The 5-s line misses the PC's shared
/// memory's jumps (+0.6 to +1.7 GB for under a second at each
/// sub-second freeze): this shows whether the jump comes
/// before the slow texture make or with it. Started at the first look
/// with a host (`crate::cardmem`); at most 120 lines a minute.
pub(crate) fn start_sampler() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let Some(ms) = number("LARP_MEM_SAMPLE_MS") else { return };
        tracing::info!("card memory: sampled every {ms} ms, changes of 64 MB or more said (LARP_MEM_SAMPLE_MS)");
        let spawned = std::thread::Builder::new().name("larp-mem-sample".into()).spawn(move || {
            const STEP: u64 = 64 << 20;
            let mut said: Option<[u64; 3]> = None;
            let mut last_at = Instant::now();
            let (mut minute, mut lines) = (Instant::now(), 0u32);
            loop {
                std::thread::sleep(Duration::from_millis(ms));
                let Some(host) = crate::host::host_if_initialized() else { continue };
                let Some([own, shared]) = host.video_memory_groups() else { continue };
                let now = [own[1], own[0], shared[1]];
                let at = Instant::now();
                match said {
                    None => said = Some(now),
                    Some(before) if (0..3).any(|i| before[i].abs_diff(now[i]) >= STEP) => {
                        if minute.elapsed() >= Duration::from_secs(60) {
                            (minute, lines) = (at, 0);
                        }
                        if lines < 120 {
                            lines += 1;
                            let d = |i: usize| (now[i] as i64 - before[i] as i64) >> 20;
                            tracing::info!(
                                "mem-sample: card's own in use {} MB ({:+}), budget {} MB ({:+}), PC's shared {} MB \
                                 ({:+}); {:.1} ms since the sample before; frame {}",
                                now[0] >> 20,
                                d(0),
                                now[1] >> 20,
                                d(1),
                                now[2] >> 20,
                                d(2),
                                at.duration_since(last_at).as_secs_f64() * 1000.0,
                                crate::frame::current()
                            );
                        }
                        said = Some(now);
                    }
                    Some(_) => {}
                }
                last_at = at;
            }
        });
        if let Err(e) = spawned {
            tracing::warn!("card memory: no sampler thread: {e}");
        }
    });
}

/// `LARP_VRAM_BUDGET_MB`: a budget cap in bytes (0: none).
pub(crate) fn budget_cap() -> u64 {
    static B: OnceLock<u64> = OnceLock::new();
    *B.get_or_init(|| {
        let mb = number("LARP_VRAM_BUDGET_MB").unwrap_or(0);
        if mb > 0 {
            tracing::info!("card memory: budget at most {mb} MB (LARP_VRAM_BUDGET_MB; the lowest of it, --card-budget and the system's holds)");
        }
        mb << 20
    })
}

struct Ballast(#[allow(dead_code)] Vec<windows::Win32::Graphics::Direct3D12::ID3D12Heap>);
// SAFETY: D3D12 heaps are free-threaded; held only.
unsafe impl Send for Ballast {}
// SAFETY: as above.
unsafe impl Sync for Ballast {}
static BALLAST: OnceLock<Ballast> = OnceLock::new();

/// `LARP_VRAM_BALLAST_MB`: made once, at the first look at the card's
/// memory with a host (`crate::cardmem`).
pub(crate) fn ballast(host: &crate::host::Host) {
    BALLAST.get_or_init(|| {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(mb) = number("LARP_VRAM_BALLAST_MB") else { return Ballast(Vec::new()) };
        const CHUNK_MB: u64 = 256;
        let mut heaps = Vec::new();
        let mut left = mb;
        while left > 0 {
            let this = left.min(CHUNK_MB);
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: this << 20,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            };
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: a plain creation into our out value.
            match unsafe { host.device.CreateHeap(&desc, &mut heap) } {
                Ok(()) => heaps.extend(heap),
                Err(e) => {
                    tracing::warn!(error = %e, "card memory: a ballast heap could not be made: stopped");
                    break;
                }
            }
            left -= this;
        }
        tracing::info!(
            "card memory: {} MB of ballast heaps made in the card's memory and held for the run (LARP_VRAM_BALLAST_MB={mb}; a \
             test of the budget's edge, not for play)",
            mb - left
        );
        Ballast(heaps)
    });
}

/// What one placed texture's making spent, from the allocator's shim (ns):
/// size queries, the piece (and any heap made), `CreatePlacedResource`,
/// and the tries (2: the 4-KiB placement failed and the default was tried).
pub(crate) fn slow_make(took: Duration, times: [u64; 4], how: u32, grow: bool, bytes: u64, what: &str) {
    if took < SLOW_MAKE {
        return;
    }
    static C: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    C[0].fetch_add(1, Relaxed);
    C[1].fetch_add(times[1] / 1_000, Relaxed);
    C[2].fetch_add(times[2] / 1_000, Relaxed);
    // womm: a make of 100 ms or more is always said (the driver's bursts).
    if took < Duration::from_millis(100) && !due(&SAID_MAKE, Duration::from_secs(1)) {
        C[3].fetch_add(1, Relaxed);
        return;
    }
    let ms = |ns: u64| ns as f64 / 1e6;
    let figures = crate::cardmem::figures();
    let shared = crate::host::host_if_initialized().and_then(|h| h.video_memory()).map_or(0, |v| v[3]);
    tracing::info!(
        "womm tex: a placed host texture took {:.1} ms to make on {}: size queries {:.1} ms, the allocator's piece \
         {:.1} ms (any heap made is in it; how {how}, may grow {grow}), CreatePlacedResource {:.1} ms, tries {}; {} KB; \
         card {} of {} MB (target {} MB), PC shared {} MB; since the start {} such makes (piece {:.0} ms, create {:.0} \
         ms in all), {} not said; made: {what}; frame {}",
        took.as_secs_f64() * 1e3,
        std::thread::current().name().unwrap_or("?"),
        ms(times[0]),
        ms(times[1]),
        ms(times[2]),
        times[3],
        bytes >> 10,
        figures.map_or(0, |f| f.used >> 20),
        figures.map_or(0, |f| f.budget >> 20),
        figures.map_or(0, |f| f.target() >> 20),
        shared >> 20,
        C[0].load(Relaxed),
        C[1].load(Relaxed) as f64 / 1e3,
        C[2].load(Relaxed) as f64 / 1e3,
        C[3].swap(0, Relaxed),
        crate::frame::current(),
    );
}

static SAID_MAKE: Mutex<Option<Instant>> = Mutex::new(None);
static SAID_WAIT: Mutex<Option<Instant>> = Mutex::new(None);

fn due(last: &Mutex<Option<Instant>>, every: Duration) -> bool {
    let mut l = last.lock().unwrap_or_else(|e| e.into_inner());
    if l.is_some_and(|at| at.elapsed() < every) {
        return false;
    }
    *l = Some(Instant::now());
    true
}

/// Waits for a mip-ahead thread's making: count, µs, longest µs, by who
/// asked (`crate::texevents::Maker`: thread, drain, slot).
static WAITS: [[AtomicU64; 3]; 3] = [const { [const { AtomicU64::new(0) }; 3] }; 3];
const BY: [&str; 3] = ["texture thread", "drain (mip send)", "slot (title thread)"];

/// An ask by `by` waited `took` for a mip-ahead thread making the same texture.
pub(crate) fn waited(by: usize, took: Duration) {
    let us = took.as_micros() as u64;
    let w = &WAITS[by.min(2)];
    w[0].fetch_add(1, Relaxed);
    w[1].fetch_add(us, Relaxed);
    w[2].fetch_max(us, Relaxed);
    if took < SLOW_WAIT || !due(&SAID_WAIT, Duration::from_secs(1)) {
        return;
    }
    let all: Vec<String> = (0..3)
        .map(|i| {
            format!(
                "{} {} ({:.1} ms, longest {:.1})",
                BY[i],
                WAITS[i][0].load(Relaxed),
                WAITS[i][1].load(Relaxed) as f64 / 1e3,
                WAITS[i][2].load(Relaxed) as f64 / 1e3
            )
        })
        .collect();
    tracing::info!(
        "womm tex: a {} waited {:.1} ms for a mip-ahead thread making the same texture; since the start: {}",
        BY[by.min(2)],
        took.as_secs_f64() * 1e3,
        all.join(", ")
    );
}

/// The parts of the mip send's "list record + submit" (µs): the list got
/// (with the upload wait decision), the copies recorded (less textures made
/// there), Close, ExecuteCommandLists, the keep and Signal (with the
/// clock's lock).
#[derive(Default, Clone, Copy)]
pub(crate) struct Split {
    pub(crate) get: u64,
    pub(crate) record: u64,
    pub(crate) close: u64,
    pub(crate) execute: u64,
    pub(crate) signal: u64,
}

impl Split {
    pub(crate) fn said(&self) -> String {
        let ms = |us: u64| us as f64 / 1e3;
        format!(
            "list got {:.1}, recorded {:.1}, Close {:.1}, ExecuteCommandLists {:.1}, keep + Signal {:.1} ms",
            ms(self.get),
            ms(self.record),
            ms(self.close),
            ms(self.execute),
            ms(self.signal)
        )
    }
}

/// The start-up pieces line's part.
pub(crate) fn pieces() -> String {
    format!(
        "womm tex: LARP_MIPS_EDGE {}, LARP_GRACE_EDGE_MB {}, LARP_VRAM_BUDGET_MB {}, LARP_VRAM_BALLAST_MB {}, slow \
         make line over {} ms",
        if mips_edge() { "on" } else { "off" },
        grace_edge().map_or("off".to_owned(), |b| (b >> 20).to_string()),
        match budget_cap() {
            0 => "off".to_owned(),
            b => (b >> 20).to_string(),
        },
        number("LARP_VRAM_BALLAST_MB").map_or("off".to_owned(), |m| m.to_string()),
        SLOW_MAKE.as_millis()
    )
}
