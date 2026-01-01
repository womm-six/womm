//! womm tex (`LARP_TEX_COMPACT`, `crate::texcompact`): the handles'
//! side of the heaps' compaction, ported from vodka 0.7.2
//! (`mips/maintenance.rs` `candidates`, `still_movable`, `publish`;
//! LarpCity PR #5691).
//!
//! What is moved (narrower than vodka's, so that each step is provably
//! exact):
//! - a mip handle's shown texture (never a loaded handle's: those have
//!   resource objects of the title's and CPU level reads, [`level_image`]);
//! - with no change of the handle open (a change copies from the texture
//!   shown at its completion);
//! - holding every piece of its levels (`shown_whole`: each subresource was
//!   written by an upload or a card copy, so the copy moves only bytes that
//!   were written);
//! - whose first drain's copies are behind every list (`Hosted::settled`):
//!   nothing writes it any more, and what is in it is on the card;
//! - whose every user is a handle that shows it (the store's count): an open
//!   change of another handle that took it from the store would show the
//!   old one later;
//! - of one plane and one sample.
//!
//! The move is a change that keeps every level: one card copy of all
//! subresources from the old texture into the new one, then the handle's
//! exchange ([`exchange`]), under the ops' lock, in queue order; the drain
//! sends both ahead of a submission and makes the handle's slots again,
//! each held on the old texture until the new one's copy runs before every
//! list that can read it (`crate::texevents::hold`). The old texture is
//! dropped as any texture a handle stops showing: the slots and lists that
//! named it keep it until they have finished, then `crate::host::retire_late`
//! holds it through the streamed textures' grace.

use super::*;

/// Textures that show one texture: the texture, its name, the handles.
pub(crate) struct Group {
    rank: usize,
    hosted: Arc<Hosted>,
    name: Option<Name>,
    handles: Vec<Member>,
}

struct Member {
    handle: u64,
    /// A change opened and completed between the look and the publish is
    /// seen here even if it found the same texture again.
    next_change: u64,
}

impl Group {
    /// Its sparse heap's rank in the look's list.
    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    pub(crate) fn hosted(&self) -> &Arc<Hosted> {
        &self.hosted
    }
}

/// The subresources of a texture of `desc` with one plane and one sample;
/// none otherwise (vodka's `single_plane_subresources`).
pub(crate) fn single_plane_subresources(desc: &D3D12_RESOURCE_DESC) -> Option<u32> {
    use windows::Win32::Graphics::Dxgi::Common::*;
    const PLANES: [DXGI_FORMAT; 13] = [
        DXGI_FORMAT_R32G8X24_TYPELESS,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
        DXGI_FORMAT_R24G8_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_X24_TYPELESS_G8_UINT,
        DXGI_FORMAT_NV12,
        DXGI_FORMAT_P010,
        DXGI_FORMAT_P016,
        DXGI_FORMAT_420_OPAQUE,
        DXGI_FORMAT_NV11,
    ];
    if PLANES.contains(&desc.Format) || desc.SampleDesc.Count != 1 {
        return None;
    }
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize) };
    Some(u32::from(desc.MipLevels) * slices)
}

fn movable(r: &Record, hosted: &Arc<Hosted>) -> bool {
    r.loaded.is_none()
        && r.changes.is_empty()
        && r.shown_whole
        && !hosted.loaded()
        && hosted.made().is_some()
        && hosted.settled()
}

fn users_all_shown(store: &Store, g: &Group) -> bool {
    match g.name {
        Some(name) => store
            .by_name
            .get(&name)
            .is_some_and(|s| Arc::ptr_eq(&s.hosted, &g.hosted) && s.users as usize == g.handles.len()),
        None => g.handles.len() == 1,
    }
}

impl Store {
    /// The kept textures `which` picks leave the store (counted, as
    /// [`Store::drop_oldest`]'s): how many and their bytes.
    fn drop_where(&mut self, frame: u64, which: impl Fn(&Stored) -> bool) -> (u64, u64) {
        let picked: Vec<u64> = self
            .kept
            .iter()
            .filter(|(_, name)| self.by_name.get(name).is_some_and(&which))
            .map(|(&since, _)| since)
            .collect();
        let (mut dropped, mut bytes) = (0, 0);
        for since in picked {
            let Some(name) = self.kept.remove(&since) else { continue };
            let Some(s) = self.by_name.remove(&name) else { continue };
            self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
            self.going.push_back((crate::host::started(), frame, s.bytes));
            add(DROPPED, 1);
            add(DROPPED_BYTES, s.bytes);
            crate::cardmem::add(crate::cardmem::KEPT_DROPPED, 1);
            crate::cardmem::add(crate::cardmem::KEPT_DROPPED_BYTES, s.bytes);
            dropped += 1;
            bytes += s.bytes;
        }
        (dropped, bytes)
    }
}

/// One look's candidates in the sparse heaps `sparse` (those that hold
/// least first): the kept textures there are dropped first (a cache; the
/// title reads them again if it asks), then the shown textures there that
/// may move, by their heap's rank. Under the handles' lock, no driver call.
/// The kept textures dropped and their bytes.
pub(crate) fn candidates(sparse: &[u64]) -> (Vec<Group>, u64, u64) {
    let rank_of: HashMap<u64, usize> = sparse.iter().enumerate().map(|(i, &h)| (h, i)).collect();
    with_mips(|m| {
        let frame = crate::frame::current();
        let (dropped, bytes) = m.store.drop_where(frame, |s| rank_of.contains_key(&s.hosted.heap()));
        let mut groups: HashMap<*const Hosted, Group> = HashMap::new();
        let mut blocked = std::collections::HashSet::new();
        for (index, slot) in m.slots.iter().enumerate() {
            let Some(r) = slot.record.as_ref() else { continue };
            let Some((_, _, hosted)) = r.shown.as_ref() else { continue };
            let heap = hosted.heap();
            if heap == 0 {
                continue;
            }
            let Some(&rank) = rank_of.get(&heap) else { continue };
            let key = Arc::as_ptr(hosted);
            if !movable(r, hosted) {
                blocked.insert(key);
                continue;
            }
            let group = groups.entry(key).or_insert_with(|| Group {
                rank,
                hosted: hosted.clone(),
                name: r.shown_name,
                handles: Vec::new(),
            });
            if group.name != r.shown_name {
                blocked.insert(key);
            }
            group.handles.push(Member { handle: handle_of(index as u32, slot.generation), next_change: r.next_change });
        }
        let mut order: Vec<Group> = groups
            .into_iter()
            .filter(|(key, g)| !blocked.contains(key) && users_all_shown(&m.store, g))
            .map(|(_, g)| g)
            .collect();
        // A stable order, so the refusals' cursor finds its place again.
        order.sort_unstable_by_key(|g| (g.rank, g.handles[0].handle));
        (order, dropped, bytes)
    })
}

fn still_movable(m: &mut Mips, g: &Group) -> bool {
    users_all_shown(&m.store, g)
        && g.handles.iter().all(|member| {
            record_in(&mut m.slots, member.handle).is_ok_and(|r| {
                r.next_change == member.next_change
                    && r.shown_name == g.name
                    && r.shown.as_ref().is_some_and(|(_, _, h)| Arc::ptr_eq(h, &g.hosted))
                    && movable(r, &g.hosted)
            })
        })
}

/// The moves placed in a look, each a group, its new texture
/// (`Hosted::moved`) and the subresources to copy: those still movable are
/// shown from the new texture, after one card copy of every subresource
/// (all in one critical section of the handles' lock, as a change's
/// completion). The moves made and their bytes; the new textures of those
/// not made are dropped by the caller, with no lock held.
pub(crate) fn publish(placed: Vec<(Group, Arc<Hosted>, u32)>) -> (u64, u64, Vec<Arc<Hosted>>) {
    let mut stale = Vec::new();
    let (mut moved, mut bytes) = (0, 0);
    with_mips(|m| {
        for (g, new, count) in placed {
            if !still_movable(m, &g) {
                stale.push(new);
                continue;
            }
            let mut ops = vec![Op::Copy { from: g.hosted.clone(), into: new.clone(), subresources: (0..count).map(|i| (i, i)).collect() }];
            add(CARD_COPIES, u64::from(count));
            let size = g.hosted.bytes().unwrap_or(0);
            add(CARD_BYTES, size);
            for member in &g.handles {
                let Ok(r) = record_in(&mut m.slots, member.handle) else { continue };
                let Some((first, shape, _)) = r.shown.clone() else { continue };
                exchange(member.handle, r, first, shape.clone(), new.clone(), std::mem::take(&mut ops));
                r.shown = Some((first, shape, new.clone()));
            }
            if let Some(name) = g.name
                && let Some(s) = m.store.by_name.get_mut(&name)
            {
                s.hosted = new.clone();
            }
            moved += 1;
            bytes += size;
        }
    });
    (moved, bytes, stale)
}
