//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding.

use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set LARP_OPT_COPY_BATCH=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

/// Upstream #5522 (fog/cloud squares while turning): typed buffer views reach
/// `descriptor::host::VIEW_SLACK` bytes past the title's last element, still
/// inside their host copy. `LARP_FOG_FIX_5522=0` restores the exact bound.
/// Views only: no pipeline or shader changes.
#[inline]
pub(crate) fn fog_fix_5522() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FOG_FIX_5522", "typed buffer view slack, upstream #5522")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

/// womm idle 1: with `LARP_DEFER_LISTS=auto`, threads of ours translate
/// while the Reflex sleep is short (the card waits for the CPU), and a tie
/// keeps the title's threads for a shorter time (`crate::list::thin`).
/// `LARP_DEFER_REFLEX=0` gives back the plain auto.
#[inline]
pub(crate) fn defer_reflex() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_DEFER_REFLEX", "womm idle: deferred lists follow the Reflex sleep")
}

/// womm idle 2: the mip handles' and texture events' uploads into
/// textures no view or object has shown yet go to the copy queue, with no
/// join of the graphics and compute host queues (`crate::host`
/// `Host::mips_send`, `Host::texture_drain`). Under Wine only.
///
/// **Off unless `LARP_TEXSEND_COPY=1`** (any value but `0`/`off`).
/// An earlier test build ended once in an Xid 13 (SM warp MMU fault on the
/// graphics channel); of that build's pieces this is the only
/// one that changes GPU-side ordering and was active all along (about 8
/// copy-queue sends a second). Unset gives back the plain sends on the
/// graphics queue, joins included, until a long play clears it.
#[inline]
pub(crate) fn texsend_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_opt_in(&ON, "LARP_TEXSEND_COPY", "womm idle: unshown texture uploads on the copy queue (opt-in)")
}

/// [`env_bool`] for a switch that is off unless set: unset or empty is off,
/// `0`/`off` is off, any other value is on.
#[inline]
pub(crate) fn env_opt_in(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = opt_in(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether an opt-in switch's value turns it on: set, not empty, and not
/// `0` / `off` (trimmed, as [`flag_on`]).
fn opt_in(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_some_and(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("off"))
}

/// Whether to install the title's native fence wait detour on supported builds
/// (womm port of upstream #4477 + #5602): spin 64 times, then `WaitOnAddress`
/// with a 25 ms safety timeout; `fence::set` wakes it.
pub fn opt_fence_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_FENCE_WAIT", "title fence wait")
}

#[inline]
pub(crate) fn opt_skip_untouched_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_SKIP_UNTOUCHED_LISTS",
        "skip submitting untouched title command lists",
    )
}

#[cfg(test)]
mod tests {
    use super::flag_on;
    use std::ffi::OsStr;

    #[test]
    fn opt_in_switches_are_off_unless_set_to_something_but_zero() {
        use super::opt_in;
        assert!(!opt_in(None));
        assert!(!opt_in(Some(OsStr::new(""))));
        assert!(!opt_in(Some(OsStr::new(" 0 "))));
        assert!(!opt_in(Some(OsStr::new("OFF"))));
        assert!(opt_in(Some(OsStr::new("1"))));
        assert!(opt_in(Some(OsStr::new("on"))));
    }

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(
                !flag_on(Some(OsStr::new(v))),
                "{v:?} should turn the flag off"
            );
        }
    }
}
