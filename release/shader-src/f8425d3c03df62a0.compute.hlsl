// f8425d3c03df62a0, compute: CS_MatMulAlignedOperation. A speed rewrite of larp's translation (the program has no
// other replacement), bit-exact with it. Written from the translation's DXIL (and a
// symbolic reading of its k loop).
//
// What it does: C (M x N halves) += A (M x K) * B (K x N), for the k range [w * 256, min(w * 256 + 256, K)) of
// this dispatch. A group is a 64 x 64 tile of C, 16 x 16 threads, a thread 4 rows (4 ty + i) x 4 columns
// (4 tx + c). A, B and C are R16G16B16A16_UINT typed views (one element = 4 halves) at table 0 bytes 64, 0 and
// 32; the constants are table 0's constant view at byte 96: row 0 = (offC, offA, offB, -), row 1 = (M, K, N, w).
// Element index of half (r, k) of A: (k + r K + 8 offA) >> 2 (and so for B with N, C with N), clamped to
// 134217727 as the translation does; a load whose first k (or row/column) is out of range reads zeros.
//
// The arithmetic, exactly the translation's (the console's v_pk_mul_f16 / v_pk_fma_f16 / v_add_f16 chain):
// per 4 k values (k0..k3) and per output,
//   t0 = narrow(fma32(f32(A[k0]), f32(B[k0]), f32(half(A[k1] * B[k1]))))
//   t1 = narrow(fma32(f32(A[k2]), f32(B[k2]), f32(half(A[k3] * B[k3]))))
//   acc = half(half(t0 + t1) + acc)
// where fma32 is DXIL FMad and narrow is fptrunc to half, except that a NaN float gives
// sign | 0x7e00 | mantissa >> 13 (the translation's select). At the end C = half(C + acc) per element, also when
// the k range is empty.
//
// Why it is faster: the translation's narrow is a convert plus six integer ops and a select per value (64 per
// thread per 8 k), and every half sits in its own 32-bit register with masks and shifts around it. Here a tile
// first runs a fast path with plain converts; a NaN anywhere in an output's chain makes that output's
// accumulator NaN (a half add of a NaN is a NaN, and nothing later removes it), so when no accumulator of the
// thread is NaN at the end of the tile, no narrow had a NaN input and the plain convert gave the select's value
// everywhere. Otherwise the thread runs the tile again from the saved accumulators with the translation's exact
// forms (`EXACT`). Also: the table words and constants are read once, the k loop reads A and B as 64-bit LDS
// words, the barrier is a group barrier (the tile reads only LDS), and the next tile's A/B global loads are
// issued before the current tile's math (two LDS buffers, one barrier a tile).
//
// Every float and half value is precise (no contraction of the half/float math).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };
ByteAddressBuffer table_lists : register(t252, space1);

static const uint MAX_BYTE = 2147483584u;
static const uint MAX_ELEM = 134217727u;

uint table_word(uint b) { return table_lists.Load(((ud[1].x + b) >> 5u) << 2u); }
uint view_slot(uint e) { return min(e & 0xcfffffffu, NULL_SLOT); }   // the translation's: shift bits off, clamp

// LDS, two buffers: A as [row][k element] (16 elements of 4 halves a row), B as [k][column element].
groupshared uint2 sA[2][64 * 16];
groupshared uint2 sB[2][64 * 16];

uint2 pack4(uint4 v) { return uint2((v.x & 65535u) | ((v.y & 65535u) << 16u), (v.z & 65535u) | ((v.w & 65535u) << 16u)); }

half lo_h(uint w) { return asfloat16(uint16_t(w & 65535u)); }
half hi_h(uint w) { return asfloat16(uint16_t(w >> 16u)); }

// The translation's narrow (fptrunc with the NaN select), on the float's bits.
uint narrow_exact(float f)
{
    precise half h = (half)f;
    uint b = asuint(f);
    uint m = b & 0x7fffffffu;
    uint nan = ((b >> 16u) & 32768u) | 32256u | ((m >> 13u) & 1023u);
    return m > 2139095040u ? nan : uint(asuint16(h));
}

// One output's 4-k step, exact form: a = A's halves (k0,k1),(k2,k3); b0..b3 = B[k0..k3] at this column (bits).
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

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint tx = tid.x, ty = tid.y;
    const uint tb = ud[1].x;

    // Constants (table 0 byte 96, a constant view).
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

    const uint row0 = (gid.x << 6u) + (ty << 2u);
    const uint col0 = (gid.y << 6u) + (tx << 2u);

    half acc[4][4];
    [unroll] for (uint i = 0; i < 4; i++) [unroll] for (uint c = 0; c < 4; c++) acc[i][c] = (half)0;

    if (k0 < kend)
    {
        RWBuffer<uint4> bufA = ResourceDescriptorHeap[view_slot(table_word(64u))];
        RWBuffer<uint4> bufB = ResourceDescriptorHeap[view_slot(table_word(0u))];
        const uint offA = c0.y << 3u, offB = c0.z << 3u;
        const bool colOut = N <= col0;

        // Global loads of a tile into registers (the translation's guards and indices).
        uint2 ga[4], gb[4];
        uint kt = k0;
        {
            [unroll] for (uint i = 0; i < 4; i++)
            {
                uint r = row0 + i;
                uint ka = kt + (tx << 2u);
                ga[i] = uint2(0, 0);
                if (!(K <= ka || M <= r)) ga[i] = pack4(bufA.Load(min((ka + K * r + offA) >> 2u, MAX_ELEM)));
                uint kb = kt + (ty << 2u) + i;
                gb[i] = uint2(0, 0);
                if (!(K <= kb || colOut)) gb[i] = pack4(bufB.Load(min((kb * N + col0 + offB) >> 2u, MAX_ELEM)));
            }
        }
        uint buf = 0;
        [unroll] for (uint i = 0; i < 4; i++)
        {
            sA[0][((ty << 2u) + i) * 16u + tx] = ga[i];
            sB[0][((ty << 2u) + i) * 16u + tx] = gb[i];
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint it = 0; ; )
        {
            uint ktn = kt + 64u;
            uint itn = it + 1u;
            bool more = !(ktn >= kend || itn >= 4096u);
            if (more)
            {
                [unroll] for (uint i = 0; i < 4; i++)
                {
                    uint r = row0 + i;
                    uint ka = ktn + (tx << 2u);
                    ga[i] = uint2(0, 0);
                    if (!(K <= ka || M <= r)) ga[i] = pack4(bufA.Load(min((ka + K * r + offA) >> 2u, MAX_ELEM)));
                    uint kb = ktn + (ty << 2u) + i;
                    gb[i] = uint2(0, 0);
                    if (!(K <= kb || colOut)) gb[i] = pack4(bufB.Load(min((kb * N + col0 + offB) >> 2u, MAX_ELEM)));
                }
            }

            half saved[4][4] = acc;
            // Fast path: plain converts. Column pairs as half2 / float2.
            for (uint q = 0; q < 16u; q++)
            {
                uint2 b0 = sB[buf][((q << 2u) + 0u) * 16u + tx];
                uint2 b1 = sB[buf][((q << 2u) + 1u) * 16u + tx];
                uint2 b2 = sB[buf][((q << 2u) + 2u) * 16u + tx];
                uint2 b3 = sB[buf][((q << 2u) + 3u) * 16u + tx];
                half2 B0[2] = { asfloat16(uint16_t2(b0.x & 65535u, b0.x >> 16u)), asfloat16(uint16_t2(b0.y & 65535u, b0.y >> 16u)) };
                half2 B1[2] = { asfloat16(uint16_t2(b1.x & 65535u, b1.x >> 16u)), asfloat16(uint16_t2(b1.y & 65535u, b1.y >> 16u)) };
                half2 B2[2] = { asfloat16(uint16_t2(b2.x & 65535u, b2.x >> 16u)), asfloat16(uint16_t2(b2.y & 65535u, b2.y >> 16u)) };
                half2 B3[2] = { asfloat16(uint16_t2(b3.x & 65535u, b3.x >> 16u)), asfloat16(uint16_t2(b3.y & 65535u, b3.y >> 16u)) };
                float2 F0[2] = { (float2)B0[0], (float2)B0[1] };
                float2 F2[2] = { (float2)B2[0], (float2)B2[1] };
                [unroll] for (uint i = 0; i < 4; i++)
                {
                    uint2 a = sA[buf][((ty << 2u) + i) * 16u + q];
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
                // Exact path, from the tile's starting accumulators.
                acc = saved;
                for (uint q = 0; q < 16u; q++)
                {
                    uint2 b0 = sB[buf][((q << 2u) + 0u) * 16u + tx];
                    uint2 b1 = sB[buf][((q << 2u) + 1u) * 16u + tx];
                    uint2 b2 = sB[buf][((q << 2u) + 2u) * 16u + tx];
                    uint2 b3 = sB[buf][((q << 2u) + 3u) * 16u + tx];
                    uint bc0[4] = { b0.x & 65535u, b0.x >> 16u, b0.y & 65535u, b0.y >> 16u };
                    uint bc1[4] = { b1.x & 65535u, b1.x >> 16u, b1.y & 65535u, b1.y >> 16u };
                    uint bc2[4] = { b2.x & 65535u, b2.x >> 16u, b2.y & 65535u, b2.y >> 16u };
                    uint bc3[4] = { b3.x & 65535u, b3.x >> 16u, b3.y & 65535u, b3.y >> 16u };
                    [unroll] for (uint i = 0; i < 4; i++)
                    {
                        uint2 a = sA[buf][((ty << 2u) + i) * 16u + q];
                        [unroll] for (uint c = 0; c < 4; c++)
                            acc[i][c] = step_exact(a, bc0[c], bc1[c], bc2[c], bc3[c], acc[i][c]);
                    }
                }
            }

            if (!more) break;
            buf ^= 1u;
            [unroll] for (uint i = 0; i < 4; i++)
            {
                sA[buf][((ty << 2u) + i) * 16u + tx] = ga[i];
                sB[buf][((ty << 2u) + i) * 16u + tx] = gb[i];
            }
            // One barrier a tile: the other buffer's last readers (the tile before) passed the previous barrier.
            GroupMemoryBarrierWithGroupSync();
            kt = ktn;
            it = itn;
        }
    }

    // C = half(C + acc), four rows (skipped when the row or the first column is out of range).
    RWBuffer<uint4> bufC = ResourceDescriptorHeap[view_slot(table_word(32u))];
    const uint offC = c0.x << 3u;
    [unroll] for (uint i = 0; i < 4; i++)
    {
        uint r = row0 | i;
        if (M <= r || N <= col0) continue;
        uint e = min((N * r + col0 + offC) >> 2u, MAX_ELEM);
        uint4 cv4 = bufC.Load(e);
        uint4 o;
        precise half s0 = asfloat16(uint16_t(cv4.x & 65535u)) + acc[i][0];
        precise half s1 = asfloat16(uint16_t(cv4.y & 65535u)) + acc[i][1];
        precise half s2 = asfloat16(uint16_t(cv4.z & 65535u)) + acc[i][2];
        precise half s3 = asfloat16(uint16_t(cv4.w & 65535u)) + acc[i][3];
        o = uint4(asuint16(s0), asuint16(s1), asuint16(s2), asuint16(s3));
        bufC[e] = o;
    }
}
