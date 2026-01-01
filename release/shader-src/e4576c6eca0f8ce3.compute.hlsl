// e4576c6eca0f8ce3, compute: the title's matrix multiply for any sizes (CS_MatMul..., the non-aligned sibling of
// f8425d3c03df62a0). A speed rewrite of larp's translation (the program has no other replacement), bit-exact with
// it. Written from the translation's DXIL (its k loop read
// symbolically).
//
// What it does: C (M x N halves) += A (M x K) * B (K x N) over k in [w * 256, min(w * 256 + 256, K)). A group is
// a 32 x 32 tile of C, 64 threads (tx = lane & 7, ty = lane >> 3), a thread rows 4 ty + i, columns 4 tx + c. A, B
// and C are R16_UINT typed views, one half an element, at table 0 bytes 0, 32 and 64 (not f8425d3c's order); the constants are table 0's
// constant view at byte 96: row 0 = (offC, offA, offB, -), row 1 = (M, K, N, w). Half (r, k) of A is element
// 8 offA + r K + k (B: 8 offB + k N + n; C: 8 offC + r N + n), clamped to 134217727 as the translation does.
// Loads per K tile of 32: A row r, k = kt + 4 tx: zeros if k >= K or r >= M, else min(4, K - k) halves (the rest
// 0); B row k = kt + 4 ty + i: zeros if k >= K or the first column >= N, else 4 halves.
//
// The arithmetic is f8425d3c's (see its header): per 4 k and output
//   acc = half(half(narrow(fma32(A0, B0, f32(half(A1 B1)))) + narrow(fma32(A2, B2, f32(half(A3 B3))))) + acc)
// with the translation's NaN-preserving narrow, and C = half(C + acc) for each column below N (from the first,
// stopping at the first that is not), the stored element written (s, s, s, s); also when the k range is empty.
//
// Why it is faster than the translation: as f8425d3c's rewrite (a fast path with plain converts, redone exactly
// from the tile's starting accumulators when an accumulator is NaN; table words and constants read once; 64-bit
// LDS reads; two LDS buffers), and the translation's 13 barriers a K tile (one before each of the 8 LDS stores and
// one at each of the 4 steps of the k loop, the local-wave form of the console's one wave of 64) are one.
//
// Every float and half value is precise.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };
ByteAddressBuffer table_lists : register(t252, space1);

static const uint MAX_BYTE = 2147483584u;
static const uint MAX_ELEM = 134217727u;

uint table_word(uint b) { return table_lists.Load(((ud[1].x + b) >> 5u) << 2u); }
uint view_slot(uint e) { return min(e & 0xcfffffffu, NULL_SLOT); }   // the translation's: shift bits off, clamp

// LDS, two buffers: A as [row][k element] (8 elements of 4 halves a row), B as [k][column element].
groupshared uint2 sA[2][32 * 8];
groupshared uint2 sB[2][32 * 8];

half lo_h(uint w) { return asfloat16(uint16_t(w & 65535u)); }
half hi_h(uint w) { return asfloat16(uint16_t(w >> 16u)); }

uint narrow_exact(float f)
{
    precise half h = (half)f;
    uint b = asuint(f);
    uint m = b & 0x7fffffffu;
    uint nan = ((b >> 16u) & 32768u) | 32256u | ((m >> 13u) & 1023u);
    return m > 2139095040u ? nan : uint(asuint16(h));
}

half step_exact(uint2 a, uint b0, uint b1, uint b2, uint b3, half acc)
{
    precise half p0 = hi_h(a.x) * asfloat16(uint16_t(b1));
    precise float f0 = mad(f16tof32(a.x & 65535u), f16tof32(b0), f16tof32(uint(asuint16(p0))));
    precise half p1 = hi_h(a.y) * asfloat16(uint16_t(b3));
    precise float f1 = mad(f16tof32(a.y & 65535u), f16tof32(b2), f16tof32(uint(asuint16(p1))));
    precise half t0 = asfloat16(uint16_t(narrow_exact(f0)));
    precise half t1 = asfloat16(uint16_t(narrow_exact(f1)));
    precise half s = t0 + t1;
    precise half r = s + acc;
    return r;
}

uint ld16(RWBuffer<uint4> b, uint e) { return b.Load(min(e, MAX_ELEM)).x & 65535u; }

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint flat : SV_GroupIndex)
{
    const uint tx = flat & 7u, ty = (flat >> 3u) & 7u;
    const uint tb = ud[1].x;

    uint ce = table_lists.Load(((tb + 96u) >> 5u) << 2u);
    bool placed = (ce >> 31u) != 0u;
    uint cslot = min(placed ? HEAP_VIEW_SLOT : ce, NULL_SLOT);
    uint cbase = placed ? (ce << 4u) : 0u;
    ByteAddressBuffer cv = ResourceDescriptorHeap[cslot];
    uint4 c0 = cv.Load4(min(cbase, MAX_BYTE));
    uint4 c1 = cv.Load4(min(cbase + 16u, MAX_BYTE));
    const uint M = c1.x, K = c1.y, N = c1.z;
    const uint k0 = c1.w << 8u;
    const uint kn = k0 + 256u;
    const uint kend = kn < K ? kn : K;

    const uint row0 = (gid.x << 5u) + (ty << 2u);
    const uint col0 = (gid.y << 5u) + (tx << 2u);

    half acc[4][4];
    [unroll] for (uint i = 0; i < 4; i++) [unroll] for (uint c = 0; c < 4; c++) acc[i][c] = (half)0;

    if (k0 < kend)
    {
        RWBuffer<uint4> bufA = ResourceDescriptorHeap[view_slot(table_word(0u))];
        RWBuffer<uint4> bufB = ResourceDescriptorHeap[view_slot(table_word(32u))];
        const uint offA = c0.y << 3u, offB = c0.z << 3u;
        const bool colOut = N <= col0;

        uint2 ga[4], gb[4];
        uint kt = k0;
        [unroll] for (uint i = 0; i < 4; i++)
        {
            uint r = row0 + i;
            uint ka = kt + (tx << 2u);
            uint4 v = uint4(0, 0, 0, 0);
            if (!(K <= ka || M <= r))
            {
                uint d = K - ka;
                uint cnt = 4u < d ? 4u : d;
                uint e = offA + ka + K * r;
                v.x = ld16(bufA, e);
                if (cnt > 1u) v.y = ld16(bufA, e + 1u);
                if (cnt > 2u) v.z = ld16(bufA, e + 2u);
                if (cnt > 3u) v.w = ld16(bufA, e + 3u);
            }
            ga[i] = uint2(v.x | (v.y << 16u), v.z | (v.w << 16u));
            uint kb = kt + (ty << 2u) + i;
            uint4 u = uint4(0, 0, 0, 0);
            if (!(K <= kb || colOut))
            {
                uint e = offB + kb * N + col0;
                u = uint4(ld16(bufB, e), ld16(bufB, e + 1u), ld16(bufB, e + 2u), ld16(bufB, e + 3u));
            }
            gb[i] = uint2(u.x | (u.y << 16u), u.z | (u.w << 16u));
        }
        uint buf = 0;
        [unroll] for (uint i = 0; i < 4; i++)
        {
            sA[0][((ty << 2u) + i) * 8u + tx] = ga[i];
            sB[0][((ty << 2u) + i) * 8u + tx] = gb[i];
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint it = 0; ; )
        {
            uint ktn = kt + 32u;
            uint itn = it + 1u;
            bool more = !(ktn >= kend || itn >= 4096u);
            if (more)
            {
                [unroll] for (uint i = 0; i < 4; i++)
                {
                    uint r = row0 + i;
                    uint ka = ktn + (tx << 2u);
                    uint4 v = uint4(0, 0, 0, 0);
                    if (!(K <= ka || M <= r))
                    {
                        uint d = K - ka;
                        uint cnt = 4u < d ? 4u : d;
                        uint e = offA + ka + K * r;
                        v.x = ld16(bufA, e);
                        if (cnt > 1u) v.y = ld16(bufA, e + 1u);
                        if (cnt > 2u) v.z = ld16(bufA, e + 2u);
                        if (cnt > 3u) v.w = ld16(bufA, e + 3u);
                    }
                    ga[i] = uint2(v.x | (v.y << 16u), v.z | (v.w << 16u));
                    uint kb = ktn + (ty << 2u) + i;
                    uint4 u = uint4(0, 0, 0, 0);
                    if (!(K <= kb || colOut))
                    {
                        uint e = offB + kb * N + col0;
                        u = uint4(ld16(bufB, e), ld16(bufB, e + 1u), ld16(bufB, e + 2u), ld16(bufB, e + 3u));
                    }
                    gb[i] = uint2(u.x | (u.y << 16u), u.z | (u.w << 16u));
                }
            }

            half saved[4][4] = acc;
            for (uint q = 0; q < 8u; q++)
            {
                uint2 b0 = sB[buf][((q << 2u) + 0u) * 8u + tx];
                uint2 b1 = sB[buf][((q << 2u) + 1u) * 8u + tx];
                uint2 b2 = sB[buf][((q << 2u) + 2u) * 8u + tx];
                uint2 b3 = sB[buf][((q << 2u) + 3u) * 8u + tx];
                half2 B1[2] = { asfloat16(uint16_t2(b1.x & 65535u, b1.x >> 16u)), asfloat16(uint16_t2(b1.y & 65535u, b1.y >> 16u)) };
                half2 B3[2] = { asfloat16(uint16_t2(b3.x & 65535u, b3.x >> 16u)), asfloat16(uint16_t2(b3.y & 65535u, b3.y >> 16u)) };
                float2 F0[2] = { (float2)asfloat16(uint16_t2(b0.x & 65535u, b0.x >> 16u)), (float2)asfloat16(uint16_t2(b0.y & 65535u, b0.y >> 16u)) };
                float2 F2[2] = { (float2)asfloat16(uint16_t2(b2.x & 65535u, b2.x >> 16u)), (float2)asfloat16(uint16_t2(b2.y & 65535u, b2.y >> 16u)) };
                [unroll] for (uint i = 0; i < 4; i++)
                {
                    uint2 a = sA[buf][((ty << 2u) + i) * 8u + q];
                    float a0 = (float)lo_h(a.x);
                    half a1 = hi_h(a.x);
                    float a2 = (float)lo_h(a.y);
                    half a3 = hi_h(a.y);
                    [unroll] for (uint p = 0; p < 2; p++)
                    {
                        precise half2 p0 = a1 * B1[p];
                        precise half2 p1 = a3 * B3[p];
                        precise float2 f0 = mad(a0.xx, F0[p], (float2)p0);
                        precise float2 f1 = mad(a2.xx, F2[p], (float2)p1);
                        precise half2 t0 = (half2)f0;
                        precise half2 t1 = (half2)f1;
                        precise half2 s = t0 + t1;
                        precise half2 r = s + half2(acc[i][2 * p], acc[i][2 * p + 1]);
                        acc[i][2 * p] = r.x;
                        acc[i][2 * p + 1] = r.y;
                    }
                }
            }
            bool bad = false;
            [unroll] for (uint i = 0; i < 4; i++) [unroll] for (uint c = 0; c < 4; c++) bad = bad || isnan(acc[i][c]);
            if (bad)
            {
                acc = saved;
                for (uint q = 0; q < 8u; q++)
                {
                    uint2 b0 = sB[buf][((q << 2u) + 0u) * 8u + tx];
                    uint2 b1 = sB[buf][((q << 2u) + 1u) * 8u + tx];
                    uint2 b2 = sB[buf][((q << 2u) + 2u) * 8u + tx];
                    uint2 b3 = sB[buf][((q << 2u) + 3u) * 8u + tx];
                    uint bc0[4] = { b0.x & 65535u, b0.x >> 16u, b0.y & 65535u, b0.y >> 16u };
                    uint bc1[4] = { b1.x & 65535u, b1.x >> 16u, b1.y & 65535u, b1.y >> 16u };
                    uint bc2[4] = { b2.x & 65535u, b2.x >> 16u, b2.y & 65535u, b2.y >> 16u };
                    uint bc3[4] = { b3.x & 65535u, b3.x >> 16u, b3.y & 65535u, b3.y >> 16u };
                    [unroll] for (uint i = 0; i < 4; i++)
                    {
                        uint2 a = sA[buf][((ty << 2u) + i) * 8u + q];
                        [unroll] for (uint c = 0; c < 4; c++)
                            acc[i][c] = step_exact(a, bc0[c], bc1[c], bc2[c], bc3[c], acc[i][c]);
                    }
                }
            }

            if (!more) break;
            buf ^= 1u;
            [unroll] for (uint i = 0; i < 4; i++)
            {
                sA[buf][((ty << 2u) + i) * 8u + tx] = ga[i];
                sB[buf][((ty << 2u) + i) * 8u + tx] = gb[i];
            }
            GroupMemoryBarrierWithGroupSync();
            kt = ktn;
            it = itn;
        }
    }

    RWBuffer<uint4> bufC = ResourceDescriptorHeap[view_slot(table_word(64u))];
    const uint offC = c0.x << 3u;
    [unroll] for (uint i = 0; i < 4; i++)
    {
        uint r = row0 | i;
        if (M <= r || N <= col0) continue;
        uint e0 = offC + N * r + col0;
        [unroll] for (uint c = 0; c < 4; c++)
        {
            if (c > 0u && !(N > (col0 | c))) break;
            uint e = min(e0 + c, MAX_ELEM);
            precise half s = asfloat16(uint16_t(bufC.Load(e).x & 65535u)) + acc[i][c];
            uint sv = asuint16(s);
            bufC[e] = uint4(sv, sv, sv, sv);
        }
    }
}
