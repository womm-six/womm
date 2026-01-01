//! womm upload-wait (`LARP_UPLOAD_WAIT_NARROW`): a texture
//! send of the layer's on the graphics queue waits for the compute flights
//! in the air only if one of them can touch a texture it touches
//! ([`rule::decide`]). The glue is `crate::host` `Host::graphics_upload`;
//! the counts are said every 30 s with the joins line
//! (`crate::queues` `joins_line`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

mod rule;
pub(crate) use rule::{Decision, Seen};
use rule::{KEEPS, Mode};

/// The switch, read once.
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("LARP_UPLOAD_WAIT_NARROW").ok();
        let mode = rule::parse_mode(value.as_deref());
        tracing::info!(
            ?mode,
            "perf: womm upload-wait: graphics-queue texture sends wait for compute flights only if one can touch what they \
             touch (LARP_UPLOAD_WAIT_NARROW; 0 = every send waits, reads = may copy from shown textures too)"
        );
        mode
    })
}

/// [`rule::decide`] with the switch. `host_ok`: under Wine, slots held for
/// their views' age.
pub(crate) fn decide(host_ok: bool, items: impl IntoIterator<Item = (Seen, Option<Seen>)>) -> Decision {
    rule::decide(mode(), host_ok, items)
}

/// Per row (0 the mip handles' copies, 1 the texture events' uploads):
/// sends that skipped the wait with a compute flight in the air the graphics
/// queue was not behind yet (a join avoided), with none in the air, and of
/// the skipped ones those that read a shown texture (`reads` only).
static SKIPPED: [[AtomicU64; 3]; 2] = [const { [const { AtomicU64::new(0) }; 3] }; 2];
/// Per row: sends that kept the wait, by reason (`rule::KEEP_`).
static KEPT: [[AtomicU64; KEEPS]; 2] = [const { [const { AtomicU64::new(0) }; KEEPS] }; 2];

fn row(kind: usize) -> usize {
    usize::from(kind != crate::queues::SEND_MIP_HANDLES)
}

/// A send of `kind` skipped its wait; `in_air`: a compute flight the
/// graphics queue was not behind yet was in the air.
pub(crate) fn skipped(kind: usize, in_air: bool, read_shown: bool) {
    let r = &SKIPPED[row(kind)];
    r[usize::from(!in_air)].fetch_add(1, Relaxed);
    if read_shown {
        r[2].fetch_add(1, Relaxed);
    }
}

/// A send of `kind` kept its wait for `why` (`rule::KEEP_`).
pub(crate) fn kept(kind: usize, why: usize) {
    if why < KEEPS {
        KEPT[row(kind)][why].fetch_add(1, Relaxed);
    }
}

/// The 30-s line (with the joins line; nothing if no send was looked at).
pub(crate) fn line(secs: f64) {
    let s = SKIPPED.each_ref().map(|r| r.each_ref().map(|c| c.swap(0, Relaxed)));
    let k = KEPT.each_ref().map(|r| r.each_ref().map(|c| c.swap(0, Relaxed)));
    if s.iter().flatten().chain(k.iter().flatten()).all(|&n| n == 0) {
        return;
    }
    let part = |r: usize| {
        format!(
            "skipped {} (joins avoided {}, no compute flight in the air {}, of them reading a shown texture {}), kept {} \
             (switch off {}, not Wine/view ages {}, writes a shown texture {}, loaded handle {}, reads a shown texture {})",
            s[r][0] + s[r][1],
            s[r][0],
            s[r][1],
            s[r][2],
            k[r].iter().sum::<u64>(),
            k[r][rule::KEEP_OFF],
            k[r][rule::KEEP_HOST],
            k[r][rule::KEEP_WRITE_SHOWN],
            k[r][rule::KEEP_LOADED],
            k[r][rule::KEEP_READ_SHOWN],
        )
    };
    tracing::info!(
        "womm upload waits, last {secs:.0} s (LARP_UPLOAD_WAIT_NARROW {:?}): graphics-queue texture sends' waits for \
         compute: mip handles {}; texture events {}",
        mode(),
        part(0),
        part(1),
    );
}

/// The pieces line's part.
pub(crate) fn pieces() -> String {
    format!("womm upload-wait: LARP_UPLOAD_WAIT_NARROW {:?}, upload waits line every 30 s", mode())
}
