//! womm upload-wait (`LARP_UPLOAD_WAIT_NARROW`): the rule that says whether a
//! texture send of the layer's on the graphics queue (the mip handles'
//! copies, the texture events' uploads) must wait for the compute flights
//! in the air. Plain data only, so the tests run natively:
//! `rustc --edition 2024 --test rule.rs`.
//!
//! Without it every such send waited for the newest compute flight the
//! graphics queue was not behind yet ([`crate::host`] `Host::graphics_send`,
//! counted as `untold`), whatever the flight touched. A compute flight can
//! reach one of these textures only through a slot made of it or a resource
//! object of it, and both ask for it first (`Hosted::shown`, set before the
//! texture is handed out); a loaded handle's texture is the title's object
//! and may be written by its lists. So a send that writes only textures no
//! slot or object has asked for, and touches no loaded handle's texture,
//! meets nothing a flight in the air can do: it needs no wait (the
//! slot-age half of the argument is in the commit that added it).

/// What the rule needs to know of a texture a send touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seen {
    /// A slot's view or a resource object asked for it (a list may read it).
    pub shown: bool,
    /// A loaded handle's texture (the title's object: its lists may write it).
    pub loaded: bool,
}

/// `LARP_UPLOAD_WAIT_NARROW`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// `0`/`off`: every send waits, as without the narrowing.
    Off,
    /// Unset, `1`/`on`/`strict`: no wait for a send that writes only unshown
    /// textures and reads only unshown ones, none of them loaded.
    Strict,
    /// `reads`/`2`: as `Strict`, but it may also read (copy from) a shown
    /// texture: a read beside the compute flights' reads (exact where
    /// vkd3d-proton keeps such textures in one image layout).
    Reads,
}

/// [`Mode`] from the variable's value (trimmed; an unknown word is
/// `Strict`, the default).
pub fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") => Mode::Off,
        Some(v) if v == "2" || v.eq_ignore_ascii_case("reads") => Mode::Reads,
        _ => Mode::Strict,
    }
}

/// Why a send keeps its wait ([`Decision::Keep`]).
pub const KEEP_OFF: usize = 0;
/// Not under Wine, or slots are not held for their views' age
/// (`crate::texevents::view_age`): a slot may be made of a texture while a
/// list sent before still runs.
pub const KEEP_HOST: usize = 1;
/// It writes a texture a slot or object has asked for.
pub const KEEP_WRITE_SHOWN: usize = 2;
/// It writes or reads a loaded handle's texture.
pub const KEEP_LOADED: usize = 3;
/// `Strict`: it reads (copies from) a shown texture.
pub const KEEP_READ_SHOWN: usize = 4;
pub const KEEPS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// The send waits for the compute flights as before, for this reason.
    Keep(usize),
    /// The send needs no wait for any compute flight; `read_shown`: it reads
    /// a shown texture (only in `Reads`).
    Skip { read_shown: bool },
}

/// The decision for a send whose copies each write `into` and read `from`
/// (none for an upload from a buffer). `host_ok`: under Wine with view ages
/// held.
pub fn decide(mode: Mode, host_ok: bool, items: impl IntoIterator<Item = (Seen, Option<Seen>)>) -> Decision {
    if mode == Mode::Off {
        return Decision::Keep(KEEP_OFF);
    }
    if !host_ok {
        return Decision::Keep(KEEP_HOST);
    }
    let mut read_shown = false;
    for (into, from) in items {
        if into.loaded || from.is_some_and(|f| f.loaded) {
            return Decision::Keep(KEEP_LOADED);
        }
        if into.shown {
            return Decision::Keep(KEEP_WRITE_SHOWN);
        }
        read_shown |= from.is_some_and(|f| f.shown);
    }
    if read_shown && mode == Mode::Strict {
        return Decision::Keep(KEEP_READ_SHOWN);
    }
    Decision::Skip { read_shown }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NEW: Seen = Seen { shown: false, loaded: false };
    const SHOWN: Seen = Seen { shown: true, loaded: false };
    const LOADED: Seen = Seen { shown: false, loaded: true };
    const LOADED_SHOWN: Seen = Seen { shown: true, loaded: true };

    #[test]
    fn modes_parse() {
        assert_eq!(parse_mode(None), Mode::Strict);
        assert_eq!(parse_mode(Some("")), Mode::Strict);
        assert_eq!(parse_mode(Some("1")), Mode::Strict);
        assert_eq!(parse_mode(Some(" strict ")), Mode::Strict);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("0 ")), Mode::Off);
        assert_eq!(parse_mode(Some("OFF")), Mode::Off);
        assert_eq!(parse_mode(Some("reads")), Mode::Reads);
        assert_eq!(parse_mode(Some("2")), Mode::Reads);
        assert_eq!(parse_mode(Some("what")), Mode::Strict);
    }

    #[test]
    fn off_and_host_keep_everything() {
        assert_eq!(decide(Mode::Off, true, [(NEW, None)]), Decision::Keep(KEEP_OFF));
        assert_eq!(decide(Mode::Strict, false, [(NEW, None)]), Decision::Keep(KEEP_HOST));
        assert_eq!(decide(Mode::Reads, false, [(NEW, None)]), Decision::Keep(KEEP_HOST));
    }

    #[test]
    fn unshown_writes_skip() {
        assert_eq!(decide(Mode::Strict, true, [(NEW, None), (NEW, Some(NEW))]), Decision::Skip { read_shown: false });
        assert_eq!(decide(Mode::Reads, true, [(NEW, None)]), Decision::Skip { read_shown: false });
        // An empty send (nothing written) meets nothing.
        assert_eq!(decide(Mode::Strict, true, []), Decision::Skip { read_shown: false });
    }

    #[test]
    fn any_shown_write_keeps() {
        assert_eq!(decide(Mode::Strict, true, [(NEW, None), (SHOWN, None)]), Decision::Keep(KEEP_WRITE_SHOWN));
        assert_eq!(decide(Mode::Reads, true, [(SHOWN, Some(NEW))]), Decision::Keep(KEEP_WRITE_SHOWN));
    }

    #[test]
    fn loaded_keeps_on_either_side() {
        assert_eq!(decide(Mode::Reads, true, [(LOADED, None)]), Decision::Keep(KEEP_LOADED));
        assert_eq!(decide(Mode::Reads, true, [(NEW, Some(LOADED))]), Decision::Keep(KEEP_LOADED));
        assert_eq!(decide(Mode::Reads, true, [(NEW, Some(LOADED_SHOWN))]), Decision::Keep(KEEP_LOADED));
        // Loaded wins over a later shown write or an earlier shown read.
        assert_eq!(decide(Mode::Strict, true, [(NEW, Some(SHOWN)), (LOADED, None)]), Decision::Keep(KEEP_LOADED));
    }

    #[test]
    fn shown_reads_depend_on_mode() {
        let items = [(NEW, Some(SHOWN)), (NEW, None)];
        assert_eq!(decide(Mode::Strict, true, items), Decision::Keep(KEEP_READ_SHOWN));
        assert_eq!(decide(Mode::Reads, true, items), Decision::Skip { read_shown: true });
        // A shown write after a shown read is the stronger reason.
        assert_eq!(decide(Mode::Strict, true, [(NEW, Some(SHOWN)), (SHOWN, None)]), Decision::Keep(KEEP_WRITE_SHOWN));
    }

    /// Randomized: the rule never skips a send that writes a shown texture or
    /// touches a loaded one, in any mode, and skips every send with neither
    /// (and no shown read in `Strict`) when the host allows it.
    #[test]
    fn randomized_never_skips_a_touched_texture() {
        let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for _ in 0..20_000 {
            let n = (next() % 6) as usize;
            let mut items = Vec::new();
            for _ in 0..n {
                let r = next();
                let into = Seen { shown: r & 7 == 0, loaded: r & 0x38 == 0 };
                let from = (r & 0x40 != 0).then_some(Seen { shown: r & 0x180 != 0, loaded: r & 0xe00 == 0 });
                items.push((into, from));
            }
            let host_ok = next() % 8 != 0;
            for mode in [Mode::Off, Mode::Strict, Mode::Reads] {
                let d = decide(mode, host_ok, items.iter().copied());
                let writes_shown = items.iter().any(|(i, _)| i.shown);
                let loaded = items.iter().any(|(i, f)| i.loaded || f.is_some_and(|f| f.loaded));
                let reads_shown = items.iter().any(|(_, f)| f.is_some_and(|f| f.shown));
                let may_skip = mode != Mode::Off && host_ok && !writes_shown && !loaded && (mode == Mode::Reads || !reads_shown);
                match d {
                    Decision::Skip { read_shown } => {
                        assert!(may_skip, "{mode:?} {host_ok} {items:?}");
                        assert_eq!(read_shown, reads_shown);
                    }
                    Decision::Keep(_) => assert!(!may_skip, "{mode:?} {host_ok} {items:?}"),
                }
            }
        }
    }
}
