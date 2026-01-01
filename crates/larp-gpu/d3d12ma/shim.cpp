// The layer's use of D3D12 Memory Allocator (D3D12MemAlloc.h, D3D12MemAlloc.cpp: AMD's, v3.3.0, as
// released; LICENSE.txt, NOTICES.txt), as C functions for `larp_gpu::texheap`.
//
// A texture is placed in a piece of a heap of one of three pools of the allocator's: by what the heap
// may hold (textures that are targets, and those that are not: as the lowest heap tier wants them),
// and the textures placed on 4 KiB apart from the others (below).
// The pools have a fixed heap size. That is what keeps the allocator's own budget rule out: in its
// default pools, and in a pool that sizes its heaps itself, an allocation made while the process is
// over the system's budget gets a heap of its own before the heaps there are looked at
// (`CalcAllocationParams`, `AllocateMemory`), so their free space is never taken again and every
// texture is a heap. A pool with a fixed heap size has no such path. Whether a pool may make a heap
// is the caller's word (`grow`).
//
// A small texture is placed on 4 KiB where the host allows it (`on_4k`): at the default alignment
// every texture takes a multiple of 64 KiB, and most streamed textures are smaller than that. The
// allocator asks for it only on its own `CreateResource` path, which would own the texture; here
// the caller's `AllocateMemory` is given the sizes the device answers. These textures have heaps of
// their own: tens of thousands of pieces of a few KiB, taken and given back among pieces of
// megabytes, leave free space in which no large texture fits, and a heap is then made for one with
// hundreds of megabytes free (a drive as a Series S: 12 heaps made so with 600 to 870 MB free).
//
// The piece is the texture's private data, so it goes back to the allocator when the host destroys
// the texture, whoever held it last.
#include "D3D12MemAlloc.h"

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cstring>
#include <mutex>
#include <unordered_map>

// womm tex: the last `larp_d3d12ma_texture` of this thread, in ns: the size queries, the
// allocator's piece (with any heap it made), `CreatePlacedResource` (and the private data), and the
// tries (1 or 2). Read with `larp_d3d12ma_last_times` right after the call; diagnostics only.
struct LarpTimes {
    UINT64 info_ns, alloc_ns, create_ns, tries;
};
static thread_local LarpTimes g_larp_times = {};
static UINT64 larp_ns_since(std::chrono::steady_clock::time_point at) {
    return static_cast<UINT64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - at).count());
}
extern "C" void larp_d3d12ma_last_times(UINT64* out) {
    out[0] = g_larp_times.info_ns;
    out[1] = g_larp_times.alloc_ns;
    out[2] = g_larp_times.create_ns;
    out[3] = g_larp_times.tries;
}

// {5C2E8E1B-93F4-4B0C-A6D1-3E7F0B2A9C44}
static const GUID PIECE = { 0x5c2e8e1b, 0x93f4, 0x4b0c, { 0xa6, 0xd1, 0x3e, 0x7f, 0x0b, 0x2a, 0x9c, 0x44 } };

struct Heaps {
    D3D12MA::Allocator* allocator;
    // [0] textures that are no targets, [1] targets, [2] textures placed on 4 KiB (no targets).
    D3D12MA::Pool* pools[3];
    UINT64 block;
    // womm vram-cut (`LARP_TEXHEAP_BEST_FIT`): pieces of the pools' heaps are taken with
    // STRATEGY_MIN_MEMORY, the smallest free range that fits, so a hole of a texture's size class is
    // used before a larger range or a heap's untouched end (the default takes those first).
    // Placement only. Said once by `larp_d3d12ma_best_fit`, before the first piece.
    int best_fit;
};

static D3D12_HEAP_FLAGS holds(int target) {
    return target ? D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES : D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;
}

namespace D3D12MA { extern volatile bool g_LarpFastRefuse; }

// womm (upstream larp #3700): a TLSF heap with no room refuses at once instead of walking its
// free pieces (D3D12MemAlloc.cpp, CreateAllocationRequest). Same results; set before the allocator.
extern "C" void larp_d3d12ma_fast_refuse(int on) {
    D3D12MA::g_LarpFastRefuse = on != 0;
}

// The allocator and its pools of heaps of `block` bytes.
extern "C" HRESULT larp_d3d12ma_create(ID3D12Device* device, IDXGIAdapter* adapter, UINT64 block, Heaps** heaps) {
    *heaps = nullptr;
    D3D12MA::ALLOCATOR_DESC desc = {};
    desc.pDevice = device;
    desc.pAdapter = adapter;
    // A heap is not zeroed at its making: a piece holds what the texture before it held anyway.
    desc.Flags = D3D12MA::ALLOCATOR_FLAG_DEFAULT_POOLS_NOT_ZEROED;
    Heaps made = {};
    made.block = block;
    HRESULT hr = D3D12MA::CreateAllocator(&desc, &made.allocator);
    for (int i = 0; SUCCEEDED(hr) && i < 3; ++i) {
        D3D12MA::POOL_DESC pool = {};
        pool.HeapProperties.Type = D3D12_HEAP_TYPE_DEFAULT;
        pool.HeapFlags = holds(i == 1) | D3D12MA_RECOMMENDED_HEAP_FLAGS;
        pool.BlockSize = block;
        hr = made.allocator->CreatePool(&pool, &made.pools[i]);
    }
    if (FAILED(hr)) {
        for (D3D12MA::Pool* pool : made.pools)
            if (pool) pool->Release();
        if (made.allocator) made.allocator->Release();
        return hr;
    }
    *heaps = new Heaps(made);
    return S_OK;
}

// The most a texture takes at the default alignment for the small alignment to be asked for it.
// The host allows 4 KiB for a texture whose most detailed level is 64 KiB at most, and such a
// texture with all its levels takes under 128 KiB; the device says whether one asked is allowed.
static const UINT64 SMALL_MOST = 128 << 10;

// womm size: the host's answers to the size queries, kept by description (`LARP_SIZE_CACHE=1`).
// The same description on the same device always gets the same answer, so a kept one is exact; under
// vkd3d-proton a query can wait hundreds of ms on the device at times (womm tex's split), and a
// texture's make is then stalled where a kept answer costs a lookup. Fields are copied into a zeroed
// key so the description's padding never takes part.
struct SizeKey {
    UINT64 alignment, width;
    UINT32 dimension, height, depth_mips, format, samples, layout, flags, pad;
    bool operator==(const SizeKey& o) const { return std::memcmp(this, &o, sizeof *this) == 0; }
};
struct SizeKeyHash {
    size_t operator()(const SizeKey& k) const {
        const unsigned char* b = reinterpret_cast<const unsigned char*>(&k);
        UINT64 h = 1469598103934665603ull;
        for (size_t i = 0; i < sizeof k; i++) h = (h ^ b[i]) * 1099511628211ull;
        return static_cast<size_t>(h);
    }
};
static std::mutex g_size_lock;
static std::unordered_map<SizeKey, D3D12_RESOURCE_ALLOCATION_INFO, SizeKeyHash> g_sizes;
static std::atomic<UINT64> g_size_hits{0}, g_size_misses{0};
static bool size_cache_on() {
    static const bool on = [] {
        char v[8] = {};
        const DWORD n = GetEnvironmentVariableA("LARP_SIZE_CACHE", v, sizeof v);
        return n > 0 && n < sizeof v && v[0] == '1';
    }();
    return on;
}
static SizeKey size_key(const D3D12_RESOURCE_DESC* d) {
    SizeKey k;
    std::memset(&k, 0, sizeof k);
    k.alignment = d->Alignment;
    k.width = d->Width;
    k.dimension = static_cast<UINT32>(d->Dimension);
    k.height = d->Height;
    k.depth_mips = (static_cast<UINT32>(d->DepthOrArraySize) << 16) | d->MipLevels;
    k.format = static_cast<UINT32>(d->Format);
    k.samples = (d->SampleDesc.Count << 16) ^ d->SampleDesc.Quality;
    k.layout = static_cast<UINT32>(d->Layout);
    k.flags = static_cast<UINT32>(d->Flags);
    return k;
}
extern "C" void larp_d3d12ma_size_cache_counts(UINT64* hits, UINT64* misses) {
    *hits = g_size_hits.load();
    *misses = g_size_misses.load();
}

// DirectX-Headers exposes the COM return buffer explicitly on Windows GNU.
static D3D12_RESOURCE_ALLOCATION_INFO allocation_info_host(ID3D12Device* device, const D3D12_RESOURCE_DESC* desc);
static D3D12_RESOURCE_ALLOCATION_INFO allocation_info(ID3D12Device* device, const D3D12_RESOURCE_DESC* desc) {
    if (!size_cache_on()) return allocation_info_host(device, desc);
    const SizeKey key = size_key(desc);
    {
        std::lock_guard<std::mutex> g(g_size_lock);
        auto it = g_sizes.find(key);
        if (it != g_sizes.end()) {
            g_size_hits.fetch_add(1, std::memory_order_relaxed);
            return it->second;
        }
    }
    const D3D12_RESOURCE_ALLOCATION_INFO info = allocation_info_host(device, desc);
    g_size_misses.fetch_add(1, std::memory_order_relaxed);
    if (info.SizeInBytes != UINT64_MAX) {
        std::lock_guard<std::mutex> g(g_size_lock);
        g_sizes.emplace(key, info);
    }
    return info;
}
static D3D12_RESOURCE_ALLOCATION_INFO allocation_info_host(ID3D12Device* device, const D3D12_RESOURCE_DESC* desc) {
#if defined(_MSC_VER) || !defined(_WIN32)
    return device->GetResourceAllocationInfo(0, 1, desc);
#else
    D3D12_RESOURCE_ALLOCATION_INFO info;
    return *device->GetResourceAllocationInfo(&info, 0, 1, desc);
#endif
}

// womm (freeze fix A): a texture's bytes as the size query answers them, through the size
// cache (LARP_SIZE_CACHE) when it is on: the same driver answer, without asking the driver again.
extern "C" UINT64 larp_d3d12ma_size(ID3D12Device* device, const D3D12_RESOURCE_DESC* desc) {
    return allocation_info(device, desc).SizeInBytes;
}

// What `desc` takes placed on 4 KiB, where that is allowed and is less than `whole` (what it takes
// at the default alignment): `desc` then names that alignment, as the placed texture's description
// must. Not for a target (the host allows those only the default) nor a texture of several samples.
// A host that cannot place on 4 KiB answers with the default alignment, with a size made larger so
// that it can align the texture itself (vkd3d-proton, where the driver wants more), or with no
// size: each leaves `desc` as it was.
static bool on_4k(ID3D12Device* device, D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_ALLOCATION_INFO* whole) {
    if (whole->SizeInBytes > SMALL_MOST || desc->Alignment != 0 || desc->SampleDesc.Count != 1 ||
        desc->Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN || desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ||
        (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)))
        return false;
    desc->Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
    const D3D12_RESOURCE_ALLOCATION_INFO on = allocation_info(device, desc);
    if (on.SizeInBytes != UINT64_MAX && on.Alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT &&
        on.SizeInBytes < whole->SizeInBytes) {
        *whole = on;
        return true;
    }
    desc->Alignment = 0;
    return false;
}

// A piece of `info`'s size and alignment of a heap of the pool of targets (`target`), of the textures
// on 4 KiB (`on_small`) or of the other textures; `how` as `larp_d3d12ma_texture`'s, without the 4.
static HRESULT allocate(Heaps* heaps, const D3D12_RESOURCE_ALLOCATION_INFO* info, bool on_small, int target, BOOL grow,
                        D3D12MA::Allocation** out, UINT32* how) {
    *out = nullptr;
    *how = 0;
    D3D12MA::Allocation* piece = nullptr;
    HRESULT hr;
    if (info->SizeInBytes > heaps->block) {
        D3D12MA::ALLOCATION_DESC own = {};
        own.HeapType = D3D12_HEAP_TYPE_DEFAULT;
        own.ExtraHeapFlags = holds(target);
        own.Flags = D3D12MA::ALLOCATION_FLAG_COMMITTED;
        hr = heaps->allocator->AllocateMemory(&own, info, &piece);
        *how = 2;
    } else {
        D3D12MA::ALLOCATION_DESC in = {};
        in.CustomPool = heaps->pools[on_small ? 2 : target];
        const UINT strategy = heaps->best_fit ? D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_MEMORY : 0;
        in.Flags = static_cast<D3D12MA::ALLOCATION_FLAGS>(
            (grow ? D3D12MA::ALLOCATION_FLAG_NONE : D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE) | strategy);
        hr = heaps->allocator->AllocateMemory(&in, info, &piece);
        if (FAILED(hr) && !grow) {
            in.Flags = static_cast<D3D12MA::ALLOCATION_FLAGS>(D3D12MA::ALLOCATION_FLAG_NONE | strategy);
            hr = heaps->allocator->AllocateMemory(&in, info, &piece);
            *how = 1;
        }
    }
    if (SUCCEEDED(hr)) *out = piece;
    return hr;
}

// A texture of `desc` in `state`, placed in a piece of `info`'s size and alignment (what the device
// answered for `desc`) of a heap, of the pool of the textures on 4 KiB with `on_small`; `how` as
// `larp_d3d12ma_texture`'s, without the 4.
static HRESULT place(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* desc,
                     const D3D12_RESOURCE_ALLOCATION_INFO* info, bool on_small, D3D12_RESOURCE_STATES state, BOOL grow,
                     ID3D12Resource** texture, UINT32* how) {
    *texture = nullptr;
    const int target = (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
    D3D12MA::Allocation* piece = nullptr;
    g_larp_times.tries += 1;
    auto at = std::chrono::steady_clock::now();
    HRESULT hr = allocate(heaps, info, on_small, target, grow, &piece, how);
    g_larp_times.alloc_ns += larp_ns_since(at);
    if (FAILED(hr)) return hr;
    at = std::chrono::steady_clock::now();
    hr = device->CreatePlacedResource(piece->GetHeap(), piece->GetOffset(), desc, state, nullptr, IID_PPV_ARGS(texture));
    if (SUCCEEDED(hr)) hr = (*texture)->SetPrivateDataInterface(PIECE, piece);
    g_larp_times.create_ns += larp_ns_since(at);
    // The texture holds the piece now; where it does not, this gives the piece back.
    piece->Release();
    if (FAILED(hr) && *texture) {
        (*texture)->Release();
        *texture = nullptr;
    }
    return hr;
}

// A texture of `asked` in `state`, placed in a piece of a heap; `bytes` is the piece's size. With
// `grow` its pool may make a heap for it; without, it is placed in the heaps there are, and only
// where none has room is a heap made all the same (`how` 1: the texture is needed). A texture
// larger than a heap gets a heap of its own (`how` 2). `how` has 4 added for a texture placed on
// 4 KiB, and `saved` is what that took less than the default alignment would have. A texture the
// device said it places on 4 KiB and then does not is placed at the default alignment.
extern "C" HRESULT larp_d3d12ma_texture(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                                           D3D12_RESOURCE_STATES state, BOOL grow, ID3D12Resource** texture,
                                           UINT64* bytes, UINT32* how, UINT64* saved) {
    *texture = nullptr;
    *how = 0;
    *saved = 0;
    g_larp_times = {};
    const auto queried = std::chrono::steady_clock::now();
    D3D12_RESOURCE_DESC desc = *asked;
    const D3D12_RESOURCE_ALLOCATION_INFO whole = allocation_info(device, &desc);
    if (whole.SizeInBytes == UINT64_MAX) return E_INVALIDARG;
    D3D12_RESOURCE_ALLOCATION_INFO info = whole;
    const bool fits_4k = on_4k(device, &desc, &info);
    g_larp_times.info_ns = larp_ns_since(queried);
    if (fits_4k) {
        *bytes = info.SizeInBytes;
        if (SUCCEEDED(place(heaps, device, &desc, &info, true, state, grow, texture, how))) {
            *how += 4;
            *saved = whole.SizeInBytes - info.SizeInBytes;
            return S_OK;
        }
        desc.Alignment = 0;
    }
    *bytes = whole.SizeInBytes;
    return place(heaps, device, &desc, &whole, false, state, grow, texture, how);
}

// The bytes of the allocator's heaps of the card's own memory, and those of them in pieces taken (the
// allocator's own counts; no pass over its heaps).
extern "C" void larp_d3d12ma_bytes(Heaps* heaps, UINT64* all, UINT64* taken) {
    D3D12MA::Budget own = {};
    heaps->allocator->GetBudget(&own, nullptr);
    *all = own.Stats.BlockBytes;
    *taken = own.Stats.AllocationBytes;
}

// The pools' heaps: their count and bytes (a pass over them, for a line said now and then), and how
// many of them are empty and kept. What `larp_d3d12ma_bytes` counts beyond these bytes is in heaps
// of one texture.
extern "C" void larp_d3d12ma_blocks(Heaps* heaps, UINT64* count, UINT64* bytes, UINT64* spare) {
    *count = 0;
    *bytes = 0;
    *spare = 0;
    for (D3D12MA::Pool* pool : heaps->pools) {
        D3D12MA::Statistics s = {};
        pool->GetStatistics(&s);
        *count += s.BlockCount;
        *bytes += s.BlockBytes;
        *spare += pool->GetEmptyBlockCount();
    }
}

// A piece of `size` bytes on `alignment` for a texture the caller places itself (the title's texture
// objects, `larp_gpu::texheap::title_piece`): of the pool of targets (`target`), of the textures on
// 4 KiB (`on_4k_pool`) or of the other textures; `how` as `larp_d3d12ma_texture`'s, without the 4. The
// heap is the piece's (no reference of the caller's). The caller gives the piece to the texture
// (`larp_d3d12ma_attach`) or lets it go (`larp_d3d12ma_let_go`).
extern "C" HRESULT larp_d3d12ma_piece(Heaps* heaps, UINT64 size, UINT64 alignment, int target, int on_4k_pool,
                                         BOOL grow, D3D12MA::Allocation** piece, ID3D12Heap** heap, UINT64* offset,
                                         UINT32* how) {
    *heap = nullptr;
    *offset = 0;
    D3D12_RESOURCE_ALLOCATION_INFO info = {};
    info.SizeInBytes = size;
    info.Alignment = alignment;
    HRESULT hr = allocate(heaps, &info, on_4k_pool != 0, target, grow, piece, how);
    if (SUCCEEDED(hr)) {
        *heap = (*piece)->GetHeap();
        *offset = (*piece)->GetOffset();
    }
    return hr;
}

// `piece` becomes `texture`'s private data, given back when the host destroys the texture; the
// caller's reference on the piece goes either way.
extern "C" HRESULT larp_d3d12ma_attach(D3D12MA::Allocation* piece, ID3D12Resource* texture) {
    const HRESULT hr = texture->SetPrivateDataInterface(PIECE, piece);
    piece->Release();
    return hr;
}

// A piece no texture took.
extern "C" void larp_d3d12ma_let_go(D3D12MA::Allocation* piece) {
    piece->Release();
}

// How many empty heaps each pool keeps instead of giving them back to the driver (the number is
// `crate::cardmem`'s word). It gives nothing back: an empty heap past `count` goes in
// `larp_d3d12ma_release_aged`, once it has been empty for a while. A heap given back the moment it
// empties had a late read of the title's land in its range.
extern "C" void larp_d3d12ma_spares(Heaps* heaps, UINT64 count) {
    for (D3D12MA::Pool* pool : heaps->pools) pool->SetSpareBlocks(static_cast<size_t>(count));
}

// womm tex: the heaps `larp_d3d12ma_release_aged` gave back since the start (for the session
// watch's minute, `larp_d3d12ma_released`).
static std::atomic<UINT64> g_released_heaps{0};

// Gives back the empty heaps of every pool past the count of `larp_d3d12ma_spares` that have been
// empty for `min_age_ms` or more, the oldest first.
extern "C" void larp_d3d12ma_release_aged(Heaps* heaps, UINT64 min_age_ms) {
    UINT64 released = 0;
    for (D3D12MA::Pool* pool : heaps->pools) released += pool->ReleaseAgedSpares(min_age_ms);
    if (released) g_released_heaps.fetch_add(released, std::memory_order_relaxed);
}

// womm tex: the pools' heaps given back since the start, and their bytes (all heaps of the
// pools are `block` bytes).
extern "C" void larp_d3d12ma_released(Heaps* heaps, UINT64* count, UINT64* bytes) {
    *count = g_released_heaps.load(std::memory_order_relaxed);
    *bytes = *count * heaps->block;
}

// womm vram-cut: whether pieces of the pools' heaps are taken best fit (`Heaps::best_fit`).
extern "C" void larp_d3d12ma_best_fit(Heaps* heaps, int on) {
    heaps->best_fit = on != 0;
}

// ---------------------------------------------------------------------------------------------
// womm tex (`LARP_TEX_COMPACT`, `larp_gpu::texcompact`): compaction of the streamed textures'
// heaps, ported from vodka 0.7.2 (LarpCity PR #5691, with JamesCicada #1675, hodenbaer #1580 and
// HailLucifer666 #1678). A heap goes back only when it is empty; after a while of streaming most
// heaps hold a few textures each. The layer moves textures out of the heaps that hold little into
// the free space of fuller heaps of the same pool (never a new heap), and those heaps empty.
// Ours holds the allocator's allocation itself as the texture's private data, so the bytes each
// heap holds come from the allocator's own blocks (`Pool::GetBlockUsage`), not from a count of
// ours as in vodka's `Piece`.

// The pools a texture can be moved within: the textures that are no targets, and those on 4 KiB.
static const int MOVABLE_POOLS[2] = {0, 2};
// The most heaps of a pool looked at.
static const size_t USAGE_MOST = 1024;

// The allocation `texture` holds, with a reference; none for a texture not placed here.
static D3D12MA::Allocation* piece_of(ID3D12Resource* texture) {
    IUnknown* held = nullptr;
    UINT size = sizeof(held);
    if (FAILED(texture->GetPrivateData(PIECE, &size, &held)) || size != sizeof(held) || !held) return nullptr;
    return static_cast<D3D12MA::Allocation*>(held);
}

// The heap `texture`'s piece lies in, as a number: 0 for a texture not placed here or one with a
// heap of its own (those are never of a pool, so `larp_d3d12ma_relocate` refuses them anyway).
extern "C" UINT64 larp_d3d12ma_heap_of(ID3D12Resource* texture) {
    D3D12MA::Allocation* piece = piece_of(texture);
    if (!piece) return 0;
    const UINT64 heap = reinterpret_cast<UINT64>(piece->GetHeap());
    piece->Release();
    return heap;
}

// The heaps of the two movable pools: for each, up to `cap` in all, three numbers in `out`: its heap,
// the bytes of the pieces in it, its pool. `revisions` (3 numbers, by pool) moves with every piece
// taken or given back in a pool. The count written.
extern "C" UINT64 larp_d3d12ma_usage(Heaps* heaps, UINT64* out, UINT64 cap, UINT64* revisions) {
    UINT64 n = 0;
    static thread_local ID3D12Heap* found[USAGE_MOST];
    static thread_local UINT64 used[USAGE_MOST];
    for (int i = 0; i < 3; ++i) revisions[i] = 0;
    for (int p : MOVABLE_POOLS) {
        revisions[p] = heaps->pools[p]->GetRevision();
        const size_t all = heaps->pools[p]->GetBlockUsage(found, used, USAGE_MOST);
        for (size_t i = 0; i < all && i < USAGE_MOST && n < cap; ++i, ++n) {
            out[3 * n] = reinterpret_cast<UINT64>(found[i]);
            out[3 * n + 1] = used[i];
            out[3 * n + 2] = static_cast<UINT64>(p);
        }
    }
    return n;
}

// The movable pool that has `heap`, and the bytes of the pieces in it then; -1 for none.
static int pool_of(Heaps* heaps, ID3D12Heap* heap, UINT64* taken) {
    static thread_local ID3D12Heap* found[USAGE_MOST];
    static thread_local UINT64 used[USAGE_MOST];
    for (int p : MOVABLE_POOLS) {
        const size_t all = heaps->pools[p]->GetBlockUsage(found, used, USAGE_MOST);
        for (size_t i = 0; i < all && i < USAGE_MOST; ++i) {
            if (found[i] == heap) {
                *taken = used[i];
                return p;
            }
        }
    }
    *taken = 0;
    return -1;
}

// `larp_d3d12ma_relocate`'s refusals: only the two expected allocator answers are remembered by the
// caller (vodka 0.7.2); anything else (the driver's) is tried again.
static const UINT32 REFUSED_OTHER = 0;
static const UINT32 REFUSED_NO_FIT = 1;
static const UINT32 REFUSED_NOT_FULLER = 2;

// A texture like `old` (its description, the same pool) in `state`, placed in the free space of a
// heap there is that holds more than `old`'s heap holds: no heap is made for it. `old` is left as it
// is: the caller copies it into the new texture and lets it go. `bytes` the new piece's size,
// `heaps_out` the two heaps (from, to). Fails where there is no such place (`refusal` 1: no room in
// the pool's heaps; 2: room only in a heap that holds no more), or `old` was not placed in a
// movable pool's heap, or the driver refused (`refusal` 0).
extern "C" HRESULT larp_d3d12ma_relocate(Heaps* heaps, ID3D12Device* device, ID3D12Resource* old, INT32 state,
                                         ID3D12Resource** texture, UINT64* bytes, UINT32* refusal,
                                         UINT64* heaps_out) {
    *texture = nullptr;
    *bytes = 0;
    *refusal = REFUSED_OTHER;
    heaps_out[0] = 0;
    heaps_out[1] = 0;
    D3D12MA::Allocation* from = piece_of(old);
    if (!from) return E_FAIL;
    ID3D12Heap* const old_heap = from->GetHeap();
    from->Release();
    if (!old_heap) return E_FAIL;
    UINT64 here = 0;
    const int pool = pool_of(heaps, old_heap, &here);
    if (pool < 0) return E_FAIL;
#if defined(_MSC_VER) || !defined(_WIN32)
    const D3D12_RESOURCE_DESC desc = old->GetDesc();
#else
    D3D12_RESOURCE_DESC desc;
    old->GetDesc(&desc);
#endif
    if ((desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) ||
        desc.SampleDesc.Count != 1 || desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
        return E_FAIL;
    // The same description as `old`'s: the same answer (and with `LARP_SIZE_CACHE` the same kept one).
    const D3D12_RESOURCE_ALLOCATION_INFO info = allocation_info(device, &desc);
    if (info.SizeInBytes == UINT64_MAX || info.SizeInBytes == 0) return E_FAIL;
    D3D12MA::ALLOCATION_DESC in = {};
    in.CustomPool = heaps->pools[pool];
    in.Flags = static_cast<D3D12MA::ALLOCATION_FLAGS>(D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE |
                                                      D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_MEMORY);
    D3D12MA::Allocation* piece = nullptr;
    HRESULT hr = heaps->allocator->AllocateMemory(&in, &info, &piece);
    if (FAILED(hr) || !piece) {
        if (hr == E_OUTOFMEMORY) *refusal = REFUSED_NO_FIT;
        return FAILED(hr) ? hr : E_FAIL;
    }
    // Only into a heap that holds more than the one it leaves, or the move frees nothing (the new
    // piece not counted: it is the texture's that leaves).
    ID3D12Heap* const to = piece->GetHeap();
    UINT64 there = 0;
    const bool fuller = to && to != old_heap && pool_of(heaps, to, &there) == pool &&
                        pool_of(heaps, old_heap, &here) == pool && here != 0 &&
                        there - (std::min)(there, piece->GetSize()) > here;
    if (!fuller) {
        *refusal = REFUSED_NOT_FULLER;
        piece->Release();
        return E_FAIL;
    }
    *bytes = piece->GetSize();
    hr = device->CreatePlacedResource(to, piece->GetOffset(), &desc, static_cast<D3D12_RESOURCE_STATES>(state),
                                      nullptr, IID_PPV_ARGS(texture));
    if (SUCCEEDED(hr)) hr = (*texture)->SetPrivateDataInterface(PIECE, piece);
    // The texture holds the piece now; where it does not, this gives the piece back.
    piece->Release();
    if (FAILED(hr)) {
        if (*texture) (*texture)->Release();
        *texture = nullptr;
        *bytes = 0;
        return hr;
    }
    heaps_out[0] = reinterpret_cast<UINT64>(old_heap);
    heaps_out[1] = reinterpret_cast<UINT64>(to);
    return S_OK;
}
