#include "mmid-k80.cuh"
#include "mmvq-k80.cuh"

// A block computes MMID_K80_ROWS output rows for up to S (token, expert slot) pairs routed to one expert, S
// being 16 or 32 (#609). Each step decodes one 32-value slice of its rows into shared memory and reuses
// it for every slot; each warp then multiplies a 32-row x S-slot tile, 4 x S/4 outputs per thread.
#define MMID_K80_ROWS    128
#define MMID_K80_SLICE   32
#define MMID_K80_THREADS 128
#define MMID_K80_PLAN_THREADS 256

struct mmid_k80_tile { int expert, first, n; };

static __global__ void mmid_k80_count(const char * __restrict__ ids, const int64_t ids_nb0, const int64_t ids_nb1,
        const int n_used, const int n_tokens, int * __restrict__ counts) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_used*n_tokens) {
        return;
    }
    const int t = i / n_used, k = i % n_used;
    const int e = *(const int32_t *) (ids + t*ids_nb1 + k*ids_nb0);
    if (e >= 0) {
        atomicAdd(&counts[e], 1);
    }
}

// One block: each expert's first slot and tiles, in expert order.
static __global__ void mmid_k80_plan(const int * __restrict__ counts, const int n_experts, const int tile_slots,
        int * __restrict__ cursor, mmid_k80_tile * __restrict__ tiles, int * __restrict__ n_tiles) {
    __shared__ int first_slot;
    __shared__ int first_tile;
    if (threadIdx.x == 0) {
        first_slot = 0;
        first_tile = 0;
    }
    __syncthreads();
    for (int e0 = 0; e0 < n_experts; e0 += MMID_K80_PLAN_THREADS) {
        const int e = e0 + threadIdx.x;
        const int c = e < n_experts ? counts[e] : 0;
        // serial scan by thread 0: n_experts is small (≤ a few hundred)
        __shared__ int slot_off[MMID_K80_PLAN_THREADS];
        __shared__ int tile_off[MMID_K80_PLAN_THREADS];
        if (threadIdx.x == 0) {
            int s = first_slot, t = first_tile;
            for (int j = 0; j < MMID_K80_PLAN_THREADS && e0 + j < n_experts; ++j) {
                const int cj = counts[e0 + j];
                slot_off[j] = s;
                tile_off[j] = t;
                s += cj;
                t += (cj + tile_slots - 1) / tile_slots;
            }
            first_slot = s;
            first_tile = t;
        }
        __syncthreads();
        if (e < n_experts) {
            cursor[e] = slot_off[threadIdx.x];
            for (int i = 0; i*tile_slots < c; ++i) {
                tiles[tile_off[threadIdx.x] + i] = { e, slot_off[threadIdx.x] + i*tile_slots, min(tile_slots, c - i*tile_slots) };
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *n_tiles = first_tile;
    }
}

static __global__ void mmid_k80_scatter(const char * __restrict__ ids, const int64_t ids_nb0, const int64_t ids_nb1,
        const int n_used, const int n_tokens, int * __restrict__ cursor, int * __restrict__ slots) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_used*n_tokens) {
        return;
    }
    const int t = i / n_used, k = i % n_used;
    const int e = *(const int32_t *) (ids + t*ids_nb1 + k*ids_nb0);
    if (e >= 0) {
        slots[atomicAdd(&cursor[e], 1)] = i; // i = t*n_used + k
    }
}

static __device__ __forceinline__ float mmid_k80_magic(const uint32_t bits) {
    return __int_as_float(0x4B000000u | bits) - 8388608.0f; // exact for bits < 2^23, no int->float conversion
}

template <int k>
static __device__ __forceinline__ float mmid_k80_byte(const uint32_t q) {
    return __int_as_float(__byte_perm(q, 0x4B000000u, 0x7440 + k));
}

static __device__ __forceinline__ void k80_iq_decode4(const uint32_t g, const uint32_t sgn, const float scale, float * w) {
    w[0] = __uint_as_float(__float_as_uint((mmid_k80_byte<0>(g) - 8388608.0f) * scale) ^ (sgn << 31));
    w[1] = __uint_as_float(__float_as_uint((mmid_k80_byte<1>(g) - 8388608.0f) * scale) ^ ((sgn << 30) & 0x80000000u));
    w[2] = __uint_as_float(__float_as_uint((mmid_k80_byte<2>(g) - 8388608.0f) * scale) ^ ((sgn << 29) & 0x80000000u));
    w[3] = __uint_as_float(__float_as_uint((mmid_k80_byte<3>(g) - 8388608.0f) * scale) ^ ((sgn << 28) & 0x80000000u));
}

// The raw bits of one 32-value slice of one row, loaded a slice ahead of their decode to hide load latency.
template <ggml_type type> struct mmid_k80_raw;

template <> struct mmid_k80_raw<GGML_TYPE_Q4_K> {
    uint32_t q[8];   // 32 bytes of quants; the slice is the low or high nibbles
    half2    dm;
    uint8_t  sc, m;  // the slice's 6-bit scale and min
    int      shift;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_q4_K * b = (const block_q4_K *) row + j/8;
        const int sb = j % 8;
        const uint8_t * s = b->scales;
        if (sb < 4) {
            sc = s[sb] & 63;
            m  = s[sb + 4] & 63;
        } else {
            sc = (s[sb + 4] & 0xF) | ((s[sb - 4] >> 6) << 4);
            m  = (s[sb + 4] >>  4) | ((s[sb]     >> 6) << 4);
        }
        dm = b->dm;
        const uint32_t * qs = (const uint32_t *) (b->qs + (sb/2)*32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = qs[i];
        }
        shift = (sb % 2)*4;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float2 f = __half22float2(dm);
        const float d = f.x*sc, mn = f.y*m;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = (q[i] >> shift) & 0x0F0F0F0Fu;
            w[4*i + 0] = fmaf(d, mmid_k80_magic( v        & 0xFF), -mn);
            w[4*i + 1] = fmaf(d, mmid_k80_magic((v >>  8) & 0xFF), -mn);
            w[4*i + 2] = fmaf(d, mmid_k80_magic((v >> 16) & 0xFF), -mn);
            w[4*i + 3] = fmaf(d, mmid_k80_magic( v >> 24),         -mn);
        }
    }
};

template <> struct mmid_k80_raw<GGML_TYPE_Q6_K> {
    uint16_t ql[16], qh[16]; // 32 bytes each; block_q6_K is 2-byte aligned
    half     d;
    int8_t   sc0, sc1;       // scales of the slice's two 16-value halves
    int      lshift, hshift;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_q6_K * b = (const block_q6_K *) row + j/8;
        const int sb = j % 8, n = sb / 4, qq = sb % 4;
        const uint16_t * l = (const uint16_t *) (b->ql + n*64 + (qq % 2)*32);
        const uint16_t * h = (const uint16_t *) (b->qh + n*32);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            ql[i] = l[i];
            qh[i] = h[i];
        }
        d   = b->d;
        sc0 = b->scales[n*8 + 2*qq];
        sc1 = b->scales[n*8 + 2*qq + 1];
        lshift = (qq / 2)*4;
        hshift = 2*qq;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float df = __half2float(d);
        const float d0 = df*sc0, d1 = df*sc1;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const uint32_t lo = (ql[i/2] >> (8*(i % 2))) & 0xFF;
            const uint32_t hi = (qh[i/2] >> (8*(i % 2))) & 0xFF;
            const uint32_t v  = ((lo >> lshift) & 0xF) | (((hi >> hshift) & 3) << 4);
            w[i] = (i < 16 ? d0 : d1) * (mmid_k80_magic(v) - 32.0f);
        }
    }
};

// q5_1: one 32-value slice is one block; value i takes nibble i%16 of qs and bit i of qh (#609).
template <> struct mmid_k80_raw<GGML_TYPE_Q5_1> {
    uint32_t qs[4], qh;
    half2    dm;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_q5_1 * b = (const block_q5_1 *) row + j;
        const uint32_t * q = (const uint32_t *) b->qs;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qs[i] = q[i];
        }
        qh = *(const uint32_t *) b->qh;
        dm = b->dm;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float2 f = __half22float2(dm);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t q  = (qs[i/4] >> (8*(i % 4))) & 0xFF;
            const uint32_t lo = (q & 0xF)  | (((qh >> i)        & 1) << 4);
            const uint32_t hi = (q >> 4)   | (((qh >> (i + 16)) & 1) << 4);
            w[i]      = fmaf(f.x, mmid_k80_magic(lo), f.y);
            w[i + 16] = fmaf(f.x, mmid_k80_magic(hi), f.y);
        }
    }
};

// q8_0: one 32-value slice is one block of signed bytes; block_q8_0 is 2-byte aligned (#609).
template <> struct mmid_k80_raw<GGML_TYPE_Q8_0> {
    uint16_t qs[16];
    half     d;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_q8_0 * b = (const block_q8_0 *) row + j;
        const uint16_t * q = (const uint16_t *) b->qs;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            qs[i] = q[i];
        }
        d = b->d;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float df = __half2float(d);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const uint32_t v = ((qs[i/2] >> (8*(i % 2))) & 0xFF) ^ 0x80; // int8 + 128
            w[i] = df*(mmid_k80_magic(v) - 128.0f);
        }
    }
};

// IQ4_NL: one 32-value slice is one block; byte i of qs indexes value i in its low nibble and value 16 + i in
// its high nibble. block_iq4_nl is 18 bytes, so its qs is only 2-byte aligned.
template <> struct mmid_k80_raw<GGML_TYPE_IQ4_NL> {
    uint16_t qs[8];
    half     d;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_iq4_nl * b = (const block_iq4_nl *) row + j;
        const uint16_t * q = (const uint16_t *) b->qs;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qs[i] = q[i];
        }
        d = b->d;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float df = __half2float(d);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = k80_iq4nl_lookup4(qs[i]); // values 2i, 16+2i, 2i+1, 16+2i+1, each + 128
            w[2*i]          = df*(mmid_k80_magic( v        & 0xFF) - 128.0f);
            w[2*i + 16]     = df*(mmid_k80_magic((v >>  8) & 0xFF) - 128.0f);
            w[2*i + 1]      = df*(mmid_k80_magic((v >> 16) & 0xFF) - 128.0f);
            w[2*i + 16 + 1] = df*(mmid_k80_magic( v >> 24)         - 128.0f);
        }
    }
};

// IQ3_S: one 32-value slice is sub-block ib = j%8 of block j/8; block_iq3_s is 110 bytes (2-byte aligned).
template <> struct mmid_k80_raw<GGML_TYPE_IQ3_S> {
    uint16_t qs[4];
    uint16_t signs[2];
    half     d;
    uint8_t  qh, sc;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_iq3_s * b = (const block_iq3_s *) row + (j >> 3);
        const int ib = j & 7;
        const uint16_t * q = (const uint16_t *) (b->qs + 8*ib);
        const uint16_t * s = (const uint16_t *) (b->signs + 4*ib);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qs[i] = q[i];
        }
        signs[0] = s[0];
        signs[1] = s[1];
        qh = b->qh[ib];
        sc = (b->scales[ib >> 1] >> (4*(ib & 1))) & 0xFu;
        d  = b->d;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float scale = __half2float(d) * fmaf(2.0f, mmid_k80_magic(sc), 1.0f);
        const uint32_t qh32 = qh;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t q2 = qs[il];
            const uint32_t sg = (signs[il >> 1] >> (8*(il & 1))) & 0xFFu;
            const uint32_t g1 = __ldg(&iq3s_grid[(q2 & 0xFFu) | ((qh32 << (8 - 2*il)) & 0x100u)]);
            const uint32_t g2 = __ldg(&iq3s_grid[(q2 >> 8)    | ((qh32 << (7 - 2*il)) & 0x100u)]);
            k80_iq_decode4(g1, sg,      scale, w + 8*il + 0);
            k80_iq_decode4(g2, sg >> 4, scale, w + 8*il + 4);
        }
    }
};

// IQ3_XXS: one 32-value slice is sub-block ib = j%8 of block j/8; block_iq3_xxs is 98 bytes (2-byte aligned).
template <> struct mmid_k80_raw<GGML_TYPE_IQ3_XXS> {
    uint16_t q3[4];
    uint16_t gas[2];
    half     d;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_iq3_xxs * b = (const block_iq3_xxs *) row + (j >> 3);
        const int ib = j & 7;
        const uint16_t * q = (const uint16_t *) (b->qs + 8*ib);
        const uint16_t * g = (const uint16_t *) (b->qs + QK_K/4 + 4*ib);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q3[i] = q[i];
        }
        gas[0] = g[0];
        gas[1] = g[1];
        d = b->d;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const uint32_t aux32 = (uint32_t) gas[0] | ((uint32_t) gas[1] << 16);
        const float scale = (__half2float(d) * 0.5f) * (0.5f + mmid_k80_magic(aux32 >> 28));
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t q2 = q3[il];
            const uint32_t sg = k80_ksigns(aux32 >> (7*il));
            const uint32_t g1 = __ldg(&iq3xxs_grid[q2 & 0xFFu]);
            const uint32_t g2 = __ldg(&iq3xxs_grid[q2 >> 8]);
            k80_iq_decode4(g1, sg,      scale, w + 8*il + 0);
            k80_iq_decode4(g2, sg >> 4, scale, w + 8*il + 4);
        }
    }
};

// IQ2_XXS: one 32-value slice is sub-block ib = j%8 of block j/8; block_iq2_xxs is 66 bytes (2-byte aligned).
template <> struct mmid_k80_raw<GGML_TYPE_IQ2_XXS> {
    uint16_t q2[4];
    half     d;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_iq2_xxs * b = (const block_iq2_xxs *) row + (j >> 3);
        const int ib = j & 7;
        const uint16_t * q = b->qs + 4*ib;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q2[i] = q[i];
        }
        d = b->d;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
        const float scale = (__half2float(d) * 0.25f) * (0.5f + mmid_k80_magic(aux32 >> 28));
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t gidx = (q2[il >> 1] >> (8*(il & 1))) & 0xFFu;
            const uint32_t sg   = k80_ksigns(aux32 >> (7*il));
            const uint2 g       = __ldg((const uint2 *) (iq2xxs_grid + gidx));
            k80_iq_decode4(g.x, sg,      scale, w + 8*il + 0);
            k80_iq_decode4(g.y, sg >> 4, scale, w + 8*il + 4);
        }
    }
};

// IQ2_XS: one 32-value slice is sub-block ib = j%8 of block j/8; block_iq2_xs is 74 bytes (2-byte aligned).
template <> struct mmid_k80_raw<GGML_TYPE_IQ2_XS> {
    uint16_t q2[4];
    half     d;
    uint8_t  sc;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_iq2_xs * b = (const block_iq2_xs *) row + (j >> 3);
        const int ib = j & 7;
        const uint16_t * q = b->qs + 4*ib;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q2[i] = q[i];
        }
        sc = b->scales[ib];
        d  = b->d;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float df = __half2float(d) * 0.25f;
        const float s0 = df * (0.5f + mmid_k80_magic(sc & 0xFu));
        const float s1 = df * (0.5f + mmid_k80_magic(sc >> 4));
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const float scale = il < 2 ? s0 : s1;
            const uint32_t qv = q2[il];
            const uint32_t sg = k80_ksigns(qv >> 9);
            const uint2 g     = __ldg((const uint2 *) (iq2xs_grid + (qv & 511u)));
            k80_iq_decode4(g.x, sg,      scale, w + 8*il + 0);
            k80_iq_decode4(g.y, sg >> 4, scale, w + 8*il + 4);
        }
    }
};

// IQ2_S: one 32-value slice is sub-block ib = j%8 of block j/8; block_iq2_s is 82 bytes (2-byte aligned).
template <> struct mmid_k80_raw<GGML_TYPE_IQ2_S> {
    uint16_t ql[2];
    uint16_t sg[2];
    half     d;
    uint8_t  qh, sc;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_iq2_s * b = (const block_iq2_s *) row + (j >> 3);
        const int ib = j & 7;
        const uint16_t * l = (const uint16_t *) (b->qs + 4*ib);
        const uint16_t * s = (const uint16_t *) (b->qs + QK_K/8 + 4*ib);
        ql[0] = l[0]; ql[1] = l[1];
        sg[0] = s[0]; sg[1] = s[1];
        qh = b->qh[ib];
        sc = b->scales[ib];
        d  = b->d;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float df = __half2float(d) * 0.25f;
        const float s0 = df * (0.5f + mmid_k80_magic(sc & 0xFu));
        const float s1 = df * (0.5f + mmid_k80_magic(sc >> 4));
        const uint32_t qh32 = qh;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const float scale = il < 2 ? s0 : s1;
            const uint32_t q_lo  = (ql[il >> 1] >> (8*(il & 1))) & 0xFFu;
            const uint32_t signs = (sg[il >> 1] >> (8*(il & 1))) & 0xFFu;
            const uint2 g        = __ldg((const uint2 *) (iq2s_grid + (q_lo | ((qh32 << (8 - 2*il)) & 0x300u))));
            k80_iq_decode4(g.x, signs,      scale, w + 8*il + 0);
            k80_iq_decode4(g.y, signs >> 4, scale, w + 8*il + 4);
        }
    }
};

// Q2_0 (QK2_0 = 64, 18 bytes/block): one 32-value slice is half (j&1) of block j/2 (8 bytes of qs).
#ifdef QK2_0
template <> struct mmid_k80_raw<GGML_TYPE_Q2_0> {
    uint16_t qs[4];
    half     d;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_q2_0 * b = (const block_q2_0 *) row + (j >> 1);
        const uint16_t * q = (const uint16_t *) (b->qs + (j & 1)*8);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qs[i] = q[i];
        }
        d = b->d;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float df = __half2float(d);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t q  = (uint32_t) qs[2*i] | ((uint32_t) qs[2*i + 1] << 16);
            const uint32_t c0 =  q       & 0x03030303u;
            const uint32_t c1 = (q >> 2) & 0x03030303u;
            const uint32_t c2 = (q >> 4) & 0x03030303u;
            const uint32_t c3 = (q >> 6) & 0x03030303u;
            w[16*i +  0] = df * (mmid_k80_byte<0>(c0) - (8388608.0f + 1.0f));
            w[16*i +  1] = df * (mmid_k80_byte<0>(c1) - (8388608.0f + 1.0f));
            w[16*i +  2] = df * (mmid_k80_byte<0>(c2) - (8388608.0f + 1.0f));
            w[16*i +  3] = df * (mmid_k80_byte<0>(c3) - (8388608.0f + 1.0f));
            w[16*i +  4] = df * (mmid_k80_byte<1>(c0) - (8388608.0f + 1.0f));
            w[16*i +  5] = df * (mmid_k80_byte<1>(c1) - (8388608.0f + 1.0f));
            w[16*i +  6] = df * (mmid_k80_byte<1>(c2) - (8388608.0f + 1.0f));
            w[16*i +  7] = df * (mmid_k80_byte<1>(c3) - (8388608.0f + 1.0f));
            w[16*i +  8] = df * (mmid_k80_byte<2>(c0) - (8388608.0f + 1.0f));
            w[16*i +  9] = df * (mmid_k80_byte<2>(c1) - (8388608.0f + 1.0f));
            w[16*i + 10] = df * (mmid_k80_byte<2>(c2) - (8388608.0f + 1.0f));
            w[16*i + 11] = df * (mmid_k80_byte<2>(c3) - (8388608.0f + 1.0f));
            w[16*i + 12] = df * (mmid_k80_byte<3>(c0) - (8388608.0f + 1.0f));
            w[16*i + 13] = df * (mmid_k80_byte<3>(c1) - (8388608.0f + 1.0f));
            w[16*i + 14] = df * (mmid_k80_byte<3>(c2) - (8388608.0f + 1.0f));
            w[16*i + 15] = df * (mmid_k80_byte<3>(c3) - (8388608.0f + 1.0f));
        }
    }
};
#endif // QK2_0

static __device__ __forceinline__ void k80_mxfp4_decode4(const uint32_t q, const float scale,
        float & w0, float & w1, float & w2, float & w3) {
    const uint32_t m    = __byte_perm(0x4C484440u, 0x70605850u, q);
    const uint32_t neg  = __byte_perm(0x00000000u, 0x7F7F7F7Fu, q >> 1);
    const uint32_t code = (m ^ neg) + (neg & 0x01010101u);
    w0 = scale * (__int_as_float(__byte_perm(code, 0x42000000u, 0x7044)) - 48.0f);
    w1 = scale * (__int_as_float(__byte_perm(code, 0x42000000u, 0x7144)) - 48.0f);
    w2 = scale * (__int_as_float(__byte_perm(code, 0x42000000u, 0x7244)) - 48.0f);
    w3 = scale * (__int_as_float(__byte_perm(code, 0x42000000u, 0x7344)) - 48.0f);
}

// Q5_K: 176 bytes / 256 elems (4-byte aligned). Identical to Q4_K plus 32 bytes of qh bit sb.
template <> struct mmid_k80_raw<GGML_TYPE_Q5_K> {
    uint32_t q[8], qh[8];
    half2    dm;
    uint8_t  sc, m;
    int      shift, hsh;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_q5_K * b = (const block_q5_K *) row + (j >> 3);
        const int sb = j & 7;
        const uint8_t * s = b->scales;
        if (sb < 4) {
            sc = s[sb] & 63;
            m  = s[sb + 4] & 63;
        } else {
            sc = (s[sb + 4] & 0xF) | ((s[sb - 4] >> 6) << 4);
            m  = (s[sb + 4] >>  4) | ((s[sb]     >> 6) << 4);
        }
        dm = b->dm;
        const uint32_t * qs = (const uint32_t *) (b->qs + (sb >> 1)*32);
        const uint32_t * hp = (const uint32_t *) b->qh;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i]  = qs[i];
            qh[i] = hp[i];
        }
        shift = (sb & 1)*4;
        hsh   = sb;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float2 f = __half22float2(dm);
        const float d = f.x*sc, mn = f.y*m;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = ((q[i] >> shift) & 0x0F0F0F0Fu) | (((qh[i] >> hsh) & 0x01010101u) << 4);
            w[4*i + 0] = fmaf(d, mmid_k80_byte<0>(v) - 8388608.0f, -mn);
            w[4*i + 1] = fmaf(d, mmid_k80_byte<1>(v) - 8388608.0f, -mn);
            w[4*i + 2] = fmaf(d, mmid_k80_byte<2>(v) - 8388608.0f, -mn);
            w[4*i + 3] = fmaf(d, mmid_k80_byte<3>(v) - 8388608.0f, -mn);
        }
    }
};

// IQ4_XS: 136 bytes / 256 elems (4-byte aligned). Slice j is sub-block ib = j%8 of block j/8.
template <> struct mmid_k80_raw<GGML_TYPE_IQ4_XS> {
    uint32_t qs[4];
    half     d;
    uint8_t  ls;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_iq4_xs * b = (const block_iq4_xs *) row + (j >> 3);
        const int ib = j & 7;
        const uint32_t * q = (const uint32_t *) (b->qs + 16*ib);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qs[i] = q[i];
        }
        d  = b->d;
        ls = ((b->scales_l[ib >> 1] >> (4*(ib & 1))) & 0xFu) | (((b->scales_h >> (2*ib)) & 3u) << 4);
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float dl = __half2float(d) * (mmid_k80_magic(ls) - 32.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t a = k80_iq4nl_lookup4(qs[i]);
            const uint32_t p = k80_iq4nl_lookup4(qs[i] >> 16);
            w[4*i +  0] = dl * (mmid_k80_byte<0>(a) - (8388608.0f + 128.0f));
            w[4*i + 16] = dl * (mmid_k80_byte<1>(a) - (8388608.0f + 128.0f));
            w[4*i +  1] = dl * (mmid_k80_byte<2>(a) - (8388608.0f + 128.0f));
            w[4*i + 17] = dl * (mmid_k80_byte<3>(a) - (8388608.0f + 128.0f));
            w[4*i +  2] = dl * (mmid_k80_byte<0>(p) - (8388608.0f + 128.0f));
            w[4*i + 18] = dl * (mmid_k80_byte<1>(p) - (8388608.0f + 128.0f));
            w[4*i +  3] = dl * (mmid_k80_byte<2>(p) - (8388608.0f + 128.0f));
            w[4*i + 19] = dl * (mmid_k80_byte<3>(p) - (8388608.0f + 128.0f));
        }
    }
};

// IQ1_S: 50 bytes / 256 elems (2-byte aligned). Slice j is sub-block ib = j%8 of block j/8.
template <> struct mmid_k80_raw<GGML_TYPE_IQ1_S> {
    uint16_t qs[2];
    uint16_t qh;
    half     d;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_iq1_s * b = (const block_iq1_s *) row + (j >> 3);
        const int ib = j & 7;
        const uint16_t * q = (const uint16_t *) (b->qs + 4*ib);
        qs[0] = q[0];
        qs[1] = q[1];
        qh = b->qh[ib];
        d  = b->d;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float dl    = __half2float(d) * fmaf(2.0f, mmid_k80_magic((qh >> 12) & 7u), 1.0f);
        const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
        const float off   = dl * delta;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t qb = (qs[il >> 1] >> (8*(il & 1))) & 0xFFu;
            const uint32_t g  = __ldg(&iq1s_grid_gpu[qb | (((qh >> (3*il)) & 7u) << 8)]);
            const uint32_t g0 =  g       & 0x0F0F0F0Fu;
            const uint32_t g1 = (g >> 4) & 0x0F0F0F0Fu;
            w[8*il + 0] = fmaf(dl, mmid_k80_byte<0>(g0) - 8388608.0f, off);
            w[8*il + 1] = fmaf(dl, mmid_k80_byte<1>(g0) - 8388608.0f, off);
            w[8*il + 2] = fmaf(dl, mmid_k80_byte<2>(g0) - 8388608.0f, off);
            w[8*il + 3] = fmaf(dl, mmid_k80_byte<3>(g0) - 8388608.0f, off);
            w[8*il + 4] = fmaf(dl, mmid_k80_byte<0>(g1) - 8388608.0f, off);
            w[8*il + 5] = fmaf(dl, mmid_k80_byte<1>(g1) - 8388608.0f, off);
            w[8*il + 6] = fmaf(dl, mmid_k80_byte<2>(g1) - 8388608.0f, off);
            w[8*il + 7] = fmaf(dl, mmid_k80_byte<3>(g1) - 8388608.0f, off);
        }
    }
};

// IQ1_M: 56 bytes / 256 elems (2-byte aligned). Slice j is sub-block ib = j%8 of block j/8.
template <> struct mmid_k80_raw<GGML_TYPE_IQ1_M> {
    uint16_t qs[2];
    uint16_t qh;
    uint16_t sc[4];
    int      ib;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_iq1_m * b = (const block_iq1_m *) row + (j >> 3);
        ib = j & 7;
        const uint16_t * q = (const uint16_t *) (b->qs + 4*ib);
        qs[0] = q[0];
        qs[1] = q[1];
        qh = *(const uint16_t *) (b->qh + 2*ib);
        const uint16_t * s = (const uint16_t *) b->scales;
        sc[0] = s[0]; sc[1] = s[1]; sc[2] = s[2]; sc[3] = s[3];
    }

    __device__ __forceinline__ void decode(float * w) const {
        const uint16_t d_u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u);
        const float d = __half2float(__ushort_as_half(d_u16));
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const int ib16 = 2*ib + (il >> 1);
            const uint32_t scb = (sc[ib16 >> 2] >> (3*(ib16 & 3))) & 7u;
            const float dl     = d * fmaf(2.0f, mmid_k80_magic(scb), 1.0f);
            const uint32_t qhb = (qh >> (8*(il >> 1))) & 0xFFu;
            const int hsh      = 4*(il & 1);
            const float delta  = (qhb & (0x08u << hsh)) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);
            const float off    = dl * delta;
            const uint32_t qb  = (qs[il >> 1] >> (8*(il & 1))) & 0xFFu;
            const uint32_t g   = __ldg(&iq1s_grid_gpu[qb | (((qhb >> hsh) & 7u) << 8)]);
            const uint32_t g0  =  g       & 0x0F0F0F0Fu;
            const uint32_t g1  = (g >> 4) & 0x0F0F0F0Fu;
            w[8*il + 0] = fmaf(dl, mmid_k80_byte<0>(g0) - 8388608.0f, off);
            w[8*il + 1] = fmaf(dl, mmid_k80_byte<1>(g0) - 8388608.0f, off);
            w[8*il + 2] = fmaf(dl, mmid_k80_byte<2>(g0) - 8388608.0f, off);
            w[8*il + 3] = fmaf(dl, mmid_k80_byte<3>(g0) - 8388608.0f, off);
            w[8*il + 4] = fmaf(dl, mmid_k80_byte<0>(g1) - 8388608.0f, off);
            w[8*il + 5] = fmaf(dl, mmid_k80_byte<1>(g1) - 8388608.0f, off);
            w[8*il + 6] = fmaf(dl, mmid_k80_byte<2>(g1) - 8388608.0f, off);
            w[8*il + 7] = fmaf(dl, mmid_k80_byte<3>(g1) - 8388608.0f, off);
        }
    }
};

// NVFP4: 36 bytes / 64 elems (4-byte aligned). Slice j is half (j & 1) of block (j >> 1), holding two 16-elem sub-blocks.
#ifdef QK_NVFP4
template <> struct mmid_k80_raw<GGML_TYPE_NVFP4> {
    uint32_t qs[4];
    uint8_t  d0, d1;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_nvfp4 * b = (const block_nvfp4 *) row + (j >> 1);
        const int h = j & 1;
        d0 = b->d[2*h + 0];
        d1 = b->d[2*h + 1];
        const uint32_t * q = (const uint32_t *) (b->qs + 16*h);
        qs[0] = q[0]; qs[1] = q[1]; qs[2] = q[2]; qs[3] = q[3];
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float s0 = ggml_cuda_ue4m3_to_fp32(d0);
        const float s1 = ggml_cuda_ue4m3_to_fp32(d1);
        k80_mxfp4_decode4(qs[0],       s0, w[ 0], w[ 8], w[ 1], w[ 9]);
        k80_mxfp4_decode4(qs[0] >> 16, s0, w[ 2], w[10], w[ 3], w[11]);
        k80_mxfp4_decode4(qs[1],       s0, w[ 4], w[12], w[ 5], w[13]);
        k80_mxfp4_decode4(qs[1] >> 16, s0, w[ 6], w[14], w[ 7], w[15]);
        k80_mxfp4_decode4(qs[2],       s1, w[16], w[24], w[17], w[25]);
        k80_mxfp4_decode4(qs[2] >> 16, s1, w[18], w[26], w[19], w[27]);
        k80_mxfp4_decode4(qs[3],       s1, w[20], w[28], w[21], w[29]);
        k80_mxfp4_decode4(qs[3] >> 16, s1, w[22], w[30], w[23], w[31]);
    }
};
#endif // QK_NVFP4

// MXFP4: 17 bytes / 32 elems (1-byte aligned). Slice j is block j.
template <> struct mmid_k80_raw<GGML_TYPE_MXFP4> {
    uint8_t qs[16];
    uint8_t e;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_mxfp4 * b = (const block_mxfp4 *) row + j;
        e = b->e;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            qs[i] = b->qs[i];
        }
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float sc = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q16 = (uint32_t) qs[2*i] | ((uint32_t) qs[2*i + 1] << 8);
            k80_mxfp4_decode4(q16, sc, w[2*i], w[2*i + 16], w[2*i + 1], w[2*i + 17]);
        }
    }
};

// Q2_K: 84 bytes / 256 elems (4-byte aligned). Slice j is sub-block sb = j%8 (n = sb/4, qidx = sb%4).
template <> struct mmid_k80_raw<GGML_TYPE_Q2_K> {
    uint32_t qs[8];
    half2    dm;
    uint8_t  sc0, sc1;
    int      shift;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_q2_K * b = (const block_q2_K *) row + (j >> 3);
        const int sb = j & 7, n = sb >> 2, qidx = sb & 3;
        const uint32_t * q = (const uint32_t *) (b->qs + 32*n);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qs[i] = q[i];
        }
        dm    = b->dm;
        sc0   = b->scales[8*n + 2*qidx + 0];
        sc1   = b->scales[8*n + 2*qidx + 1];
        shift = 2*qidx;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float2 f = __half22float2(dm);
        const float d0 = f.x * mmid_k80_magic(sc0 & 0xFu), m0 = f.y * mmid_k80_magic(sc0 >> 4);
        const float d1 = f.x * mmid_k80_magic(sc1 & 0xFu), m1 = f.y * mmid_k80_magic(sc1 >> 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float d  = i < 4 ? d0 : d1;
            const float mn = i < 4 ? m0 : m1;
            const uint32_t v = (qs[i] >> shift) & 0x03030303u;
            w[4*i + 0] = fmaf(d, mmid_k80_byte<0>(v) - 8388608.0f, -mn);
            w[4*i + 1] = fmaf(d, mmid_k80_byte<1>(v) - 8388608.0f, -mn);
            w[4*i + 2] = fmaf(d, mmid_k80_byte<2>(v) - 8388608.0f, -mn);
            w[4*i + 3] = fmaf(d, mmid_k80_byte<3>(v) - 8388608.0f, -mn);
        }
    }
};

// Q3_K: 110 bytes / 256 elems (2-byte aligned). Slice j is sub-block sb = j%8 (n = sb/4, qidx = sb%4).
template <> struct mmid_k80_raw<GGML_TYPE_Q3_K> {
    uint16_t qs[16], hm[16];
    half     d;
    uint8_t  us0, us1;
    int      qsh, hsh;

    static __device__ __forceinline__ uint8_t get_q3_scale(const uint8_t * s, const int is) {
        if (is < 4)       { return (s[is]     & 0xFu) | (((s[is + 8] >> 0) & 3u) << 4); }
        else if (is < 8)  { return (s[is]     & 0xFu) | (((s[is + 4] >> 2) & 3u) << 4); }
        else if (is < 12) { return (s[is - 8] >> 4)   | (((s[is]     >> 4) & 3u) << 4); }
        else              { return (s[is - 8] >> 4)   | (((s[is - 4] >> 6) & 3u) << 4); }
    }

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_q3_K * b = (const block_q3_K *) row + (j >> 3);
        const int sb = j & 7, n = sb >> 2, qidx = sb & 3;
        const uint16_t * q = (const uint16_t *) (b->qs + 32*n);
        const uint16_t * h = (const uint16_t *) b->hmask;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            qs[i] = q[i];
            hm[i] = h[i];
        }
        d   = b->d;
        us0 = get_q3_scale(b->scales, 8*n + 2*qidx + 0);
        us1 = get_q3_scale(b->scales, 8*n + 2*qidx + 1);
        qsh = 2*qidx;
        hsh = 4*n + qidx;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float df = __half2float(d);
        const float d0 = df * (mmid_k80_magic(us0) - 32.0f);
        const float d1 = df * (mmid_k80_magic(us1) - 32.0f);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const uint32_t qb = (qs[i >> 1] >> (8*(i & 1))) & 0xFFu;
            const uint32_t hb = (hm[i >> 1] >> (8*(i & 1))) & 0xFFu;
            const uint32_t v  = ((qb >> qsh) & 3u) | (((hb >> hsh) & 1u) << 2);
            w[i] = (i < 16 ? d0 : d1) * (mmid_k80_magic(v) - 4.0f);
        }
    }
};

// Q4_0: 18 bytes / 32 elems (2-byte aligned). Slice j is block j.
template <> struct mmid_k80_raw<GGML_TYPE_Q4_0> {
    uint16_t qs[8];
    half     d;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_q4_0 * b = (const block_q4_0 *) row + j;
        const uint16_t * q = (const uint16_t *) b->qs;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qs[i] = q[i];
        }
        d = b->d;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float df = __half2float(d);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q  = qs[i];
            const uint32_t lo =  q       & 0x0F0Fu;
            const uint32_t hi = (q >> 4) & 0x0F0Fu;
            w[2*i +  0] = df * (mmid_k80_byte<0>(lo) - (8388608.0f + 8.0f));
            w[2*i +  1] = df * (mmid_k80_byte<1>(lo) - (8388608.0f + 8.0f));
            w[2*i + 16] = df * (mmid_k80_byte<0>(hi) - (8388608.0f + 8.0f));
            w[2*i + 17] = df * (mmid_k80_byte<1>(hi) - (8388608.0f + 8.0f));
        }
    }
};

// Q5_0: 22 bytes / 32 elems (2-byte aligned). Slice j is block j.
template <> struct mmid_k80_raw<GGML_TYPE_Q5_0> {
    uint16_t qs[8];
    uint16_t qh0, qh1;
    half     d;

    __device__ __forceinline__ void load(const char * __restrict__ row, const int j) {
        const block_q5_0 * b = (const block_q5_0 *) row + j;
        const uint16_t * q = (const uint16_t *) b->qs;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qs[i] = q[i];
        }
        const uint16_t * h = (const uint16_t *) b->qh;
        qh0 = h[0];
        qh1 = h[1];
        d   = b->d;
    }

    __device__ __forceinline__ void decode(float * w) const {
        const float df = __half2float(d);
        const uint32_t qh = (uint32_t) qh0 | ((uint32_t) qh1 << 16);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t q  = (qs[i >> 1] >> (8*(i & 1))) & 0xFFu;
            const uint32_t lo = (q & 0xFu) | (((qh >> i)        & 1u) << 4);
            const uint32_t hi = (q >> 4)   | (((qh >> (i + 16)) & 1u) << 4);
            w[i]      = df * (mmid_k80_magic(lo) - 16.0f);
            w[i + 16] = df * (mmid_k80_magic(hi) - 16.0f);
        }
    }
};

// One tile of up to S slots, computing 4*SJ of them: a tile with few slots skips the FMAs of the empty ones (#628).
template <ggml_type type, int S, int SJ>
static __device__ __forceinline__ void mmid_k80_tile_gemm(
        float (&ws)[MMID_K80_SLICE][MMID_K80_ROWS], float (&xs)[MMID_K80_SLICE][S],
        const mmid_k80_tile tile, const char * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int * __restrict__ slots, const int K, const int64_t row_nb, const int64_t expert_nb, const int n_used,
        const int ne11, const int64_t y_nb1, const int64_t y_nb2, const int64_t dst_nb1, const int64_t dst_nb2) {
    constexpr int P = S/16; // slots each thread loads, 4 values each
    const int tid  = threadIdx.x;
    const int row0 = blockIdx.x*MMID_K80_ROWS;

    // decode: thread -> one row's whole slice; load: thread -> P slots (ls, ls + 16, ...), 4 values each
    const char * wrow = x + tile.expert*expert_nb + (row0 + tid)*row_nb;
    const int ls = tid / 8, lk = (tid % 8)*4;
    const float * yrow[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        yrow[p] = nullptr;
        if (ls + 16*p < tile.n) {
            const int s = slots[tile.first + ls + 16*p];
            yrow[p] = y + (s / n_used)*y_nb2 + ((s % n_used) % ne11)*y_nb1;
        }
    }
    // compute: each warp a 32-row x 4*SJ-slot tile, each thread 4 rows x SJ slots
    const int lane = tid % WARP_SIZE;
    const int cr = (tid / WARP_SIZE)*32 + (lane % 8)*4, cs = (lane / 8)*SJ;
    float acc[4][SJ] = {};

    mmid_k80_raw<type> raw;
    raw.load(wrow, 0);
    float4 xv[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        xv[p] = yrow[p] ? *(const float4 *) (yrow[p] + lk) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (int kb = 0; kb < K; kb += MMID_K80_SLICE) {
        float w[MMID_K80_SLICE];
        raw.decode(w);
#pragma unroll
        for (int i = 0; i < MMID_K80_SLICE; ++i) {
            ws[i][tid] = w[i];
        }
#pragma unroll
        for (int p = 0; p < P; ++p) {
            xs[lk + 0][ls + 16*p] = xv[p].x;
            xs[lk + 1][ls + 16*p] = xv[p].y;
            xs[lk + 2][ls + 16*p] = xv[p].z;
            xs[lk + 3][ls + 16*p] = xv[p].w;
        }
        __syncthreads();
        if (kb + MMID_K80_SLICE < K) { // the next slice's loads overlap this slice's FMAs
            raw.load(wrow, kb/MMID_K80_SLICE + 1);
#pragma unroll
            for (int p = 0; p < P; ++p) {
                xv[p] = yrow[p] ? *(const float4 *) (yrow[p] + kb + MMID_K80_SLICE + lk) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int k = 0; k < MMID_K80_SLICE; ++k) {
            const float4 a = *(const float4 *) &ws[k][cr];
            const float av[4] = {a.x, a.y, a.z, a.w};
            float cv[SJ];
            if constexpr (SJ == 2) {
                const float2 c = *(const float2 *) &xs[k][cs];
                cv[0] = c.x; cv[1] = c.y;
            } else {
#pragma unroll
                for (int j = 0; j < SJ; j += 4) {
                    const float4 c = *(const float4 *) &xs[k][cs + j];
                    cv[j] = c.x; cv[j + 1] = c.y; cv[j + 2] = c.z; cv[j + 3] = c.w;
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < SJ; ++j) {
                    acc[i][j] = fmaf(av[i], cv[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < SJ; ++j) {
        if (cs + j < tile.n) {
            const int s = slots[tile.first + cs + j];
            float * d = dst + (s / n_used)*dst_nb2 + (s % n_used)*dst_nb1 + row0 + cr;
            *(float4 *) d = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
        }
    }
}

template <ggml_type type, int S>
static __global__ void __launch_bounds__(MMID_K80_THREADS) mmid_k80_gemm(
        const char * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int * __restrict__ slots, const mmid_k80_tile * __restrict__ tiles, const int * __restrict__ n_tiles,
        const int K, const int64_t row_nb, const int64_t expert_nb, const int n_used, const int ne11,
        const int64_t y_nb1, const int64_t y_nb2, const int64_t dst_nb1, const int64_t dst_nb2) {
    static_assert(S == 16 || S == 32, "a tile holds 16 or 32 slots");
    if ((int) blockIdx.y >= *n_tiles) {
        return;
    }
    const mmid_k80_tile tile = tiles[blockIdx.y];
    __shared__ float ws[MMID_K80_SLICE][MMID_K80_ROWS];
    __shared__ float xs[MMID_K80_SLICE][S];
#define MMID_K80_TILE_GEMM(SJ) mmid_k80_tile_gemm<type, S, SJ>(ws, xs, tile, x, y, dst, slots, K, row_nb, expert_nb, n_used, ne11, \
        y_nb1, y_nb2, dst_nb1, dst_nb2)
    if (tile.n <= 8) {
        MMID_K80_TILE_GEMM(2);
    } else if (S == 16 || tile.n <= 16) {
        MMID_K80_TILE_GEMM(4);
    } else {
        MMID_K80_TILE_GEMM(S/4);
    }
#undef MMID_K80_TILE_GEMM
}

// The fewest tokens at which this path beats ggml's per-expert dequant + SGEMM, per weight type; 0 for unsupported.
static int mmid_k80_min_tokens(const ggml_type type, const int64_t n_experts) {
    static const bool disabled = (getenv("GGML_K80_DISABLE_MMID") != nullptr);
    if (disabled) {
        return 0;
    }
    static const int override_min = [] {
        const char * v = getenv("GGML_K80_MMID_MIN_TOKENS");
        return v ? atoi(v) : 0;
    }();
    int base = 0;
    switch (type) {
        case GGML_TYPE_Q4_K:    base = 64; break;
        case GGML_TYPE_Q5_K:    base = 64; break;
        case GGML_TYPE_Q6_K:    base = 128; break;
        case GGML_TYPE_Q2_K:    base = 32; break;
        case GGML_TYPE_Q3_K:    base = 32; break;
        case GGML_TYPE_Q4_0:    base = 64; break;
        case GGML_TYPE_Q5_0:    base = 64; break;
        case GGML_TYPE_Q5_1:    base = 64; break;
        case GGML_TYPE_Q8_0:    base = 64; break;
        case GGML_TYPE_MXFP4:   base = 32; break;
#ifdef QK_NVFP4
        case GGML_TYPE_NVFP4:   base = 32; break;
#endif
        case GGML_TYPE_IQ4_NL:  base = 32; break;
        case GGML_TYPE_IQ4_XS:  base = 32; break;
        case GGML_TYPE_IQ3_S:   base = 32; break;
        case GGML_TYPE_IQ3_XXS: base = 32; break;
        case GGML_TYPE_IQ2_XXS: base = 32; break;
        case GGML_TYPE_IQ2_XS:  base = 32; break;
        case GGML_TYPE_IQ2_S:   base = 32; break;
        case GGML_TYPE_IQ1_S:   base = 32; break;
        case GGML_TYPE_IQ1_M:   base = 32; break;
#ifdef QK2_0
        case GGML_TYPE_Q2_0:    base = 32; break;
#endif
        default:                return 0;
    }
    if (override_min > 0) {
        return override_min;
    }
    // On high-expert MoEs (>= 32 experts), the non-mmid fallback on Kepler requires a CPU-syncing per-expert cuBLAS
    // loop; lower the threshold to 9 (right above mmvq_k80_id's 1..8) so every batch stays GPU-only and graph-safe.
    return n_experts >= 32 ? 9 : base;
}

// The alignment the rows need: Q4_K, Q5_K, Q5_1, IQ4_XS, NVFP4, Q2_K read uint32; MXFP4 reads uint8; others uint16.
static int mmid_k80_align(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_IQ4_XS:
#ifdef QK_NVFP4
        case GGML_TYPE_NVFP4:
#endif
        case GGML_TYPE_Q2_K:
            return 4;
        case GGML_TYPE_MXFP4:
            return 1;
        default:
            return 2;
    }
}

bool ggml_cuda_should_use_mmid_k80(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc) {
    const int min_tokens = mmid_k80_min_tokens(src0->type, src0->ne[2]);
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc < 500 // Kepler
        && min_tokens > 0 && dst->ne[2] >= min_tokens
        && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32
        && src0->ne[3] == 1 && src1->ne[3] == 1
        && src0->ne[0] % ggml_blck_size(src0->type) == 0 && src0->ne[0] % MMID_K80_SLICE == 0
        && src0->ne[1] % MMID_K80_ROWS == 0
        && (src1->ne[1] == 1 || src1->ne[1] == ids->ne[0])
        && ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && (uintptr_t) dst->data % 16 == 0 // dst is written as float4
        && src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 && (uintptr_t) src1->data % 16 == 0
        && src0->nb[1] % mmid_k80_align(src0->type) == 0 && (uintptr_t) src0->data % mmid_k80_align(src0->type) == 0;
}

// Slots per tile: 32 once an expert averages 24 tokens, else 16. 64 measured slower at every batch: its 181+
// registers cut the blocks per SM. GGML_K80_MMID_SLOTS=16|32 overrides the choice for measurements.
static int mmid_k80_tile_slots(const int n_slots, const int n_experts) {
    static const int forced = [] {
        const char * v = getenv("GGML_K80_MMID_SLOTS");
        const int s = v ? atoi(v) : 0;
        return s == 16 || s == 32 ? s : 0;
    }();
    if (forced) {
        return forced;
    }
    return n_slots / n_experts >= 24 ? 32 : 16;
}

void ggml_cuda_mul_mat_id_k80(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    const int n_experts = src0->ne[2];
    const int n_used    = ids->ne[0];
    const int n_tokens  = ids->ne[1];
    const int n_slots   = n_used*n_tokens;
    const int S         = mmid_k80_tile_slots(n_slots, n_experts);
    const int max_tiles = (n_slots + S - 1)/S + n_experts;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int> counts(ctx.pool(), 2*n_experts + 1 + n_slots);
    ggml_cuda_pool_alloc<mmid_k80_tile> tiles(ctx.pool(), max_tiles);
    int * cursor  = counts.get() + n_experts;
    int * n_tiles = cursor + n_experts;
    int * slots   = n_tiles + 1;

    CUDA_CHECK(cudaMemsetAsync(counts.get(), 0, n_experts*sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
    const int nb = (n_slots + 255)/256;
    mmid_k80_count<<<nb, 256, 0, stream>>>((const char *) ids->data, ids->nb[0], ids->nb[1], n_used, n_tokens, counts.get());
    mmid_k80_plan<<<1, MMID_K80_PLAN_THREADS, 0, stream>>>(counts.get(), n_experts, S, cursor, tiles.get(), n_tiles);
    mmid_k80_scatter<<<nb, 256, 0, stream>>>((const char *) ids->data, ids->nb[0], ids->nb[1], n_used, n_tokens, cursor, slots);

    const dim3 grid(src0->ne[1]/MMID_K80_ROWS, max_tiles);
    const int64_t fs = sizeof(float);
#define MMID_K80_GEMM(T, S) mmid_k80_gemm<T, S><<<grid, MMID_K80_THREADS, 0, stream>>>((const char *) src0->data, \
        (const float *) src1->data, (float *) dst->data, slots, tiles.get(), n_tiles, src0->ne[0], src0->nb[1], src0->nb[2], \
        n_used, src1->ne[1], src1->nb[1]/fs, src1->nb[2]/fs, dst->nb[1]/fs, dst->nb[2]/fs)
#define MMID_K80_GEMM_S(T) if (S == 32) { MMID_K80_GEMM(T, 32); } else { MMID_K80_GEMM(T, 16); }
    switch (src0->type) {
        case GGML_TYPE_Q4_K:    MMID_K80_GEMM_S(GGML_TYPE_Q4_K);    break;
        case GGML_TYPE_Q5_K:    MMID_K80_GEMM_S(GGML_TYPE_Q5_K);    break;
        case GGML_TYPE_Q6_K:    MMID_K80_GEMM_S(GGML_TYPE_Q6_K);    break;
        case GGML_TYPE_Q2_K:    MMID_K80_GEMM_S(GGML_TYPE_Q2_K);    break;
        case GGML_TYPE_Q3_K:    MMID_K80_GEMM_S(GGML_TYPE_Q3_K);    break;
        case GGML_TYPE_Q4_0:    MMID_K80_GEMM_S(GGML_TYPE_Q4_0);    break;
        case GGML_TYPE_Q5_0:    MMID_K80_GEMM_S(GGML_TYPE_Q5_0);    break;
        case GGML_TYPE_Q5_1:    MMID_K80_GEMM_S(GGML_TYPE_Q5_1);    break;
        case GGML_TYPE_Q8_0:    MMID_K80_GEMM_S(GGML_TYPE_Q8_0);    break;
        case GGML_TYPE_MXFP4:   MMID_K80_GEMM_S(GGML_TYPE_MXFP4);   break;
#ifdef QK_NVFP4
        case GGML_TYPE_NVFP4:   MMID_K80_GEMM_S(GGML_TYPE_NVFP4);   break;
#endif
        case GGML_TYPE_IQ4_NL:  MMID_K80_GEMM_S(GGML_TYPE_IQ4_NL);  break;
        case GGML_TYPE_IQ4_XS:  MMID_K80_GEMM_S(GGML_TYPE_IQ4_XS);  break;
        case GGML_TYPE_IQ3_S:   MMID_K80_GEMM_S(GGML_TYPE_IQ3_S);   break;
        case GGML_TYPE_IQ3_XXS: MMID_K80_GEMM_S(GGML_TYPE_IQ3_XXS); break;
        case GGML_TYPE_IQ2_XXS: MMID_K80_GEMM_S(GGML_TYPE_IQ2_XXS); break;
        case GGML_TYPE_IQ2_XS:  MMID_K80_GEMM_S(GGML_TYPE_IQ2_XS);  break;
        case GGML_TYPE_IQ2_S:   MMID_K80_GEMM_S(GGML_TYPE_IQ2_S);   break;
        case GGML_TYPE_IQ1_S:   MMID_K80_GEMM_S(GGML_TYPE_IQ1_S);   break;
        case GGML_TYPE_IQ1_M:   MMID_K80_GEMM_S(GGML_TYPE_IQ1_M);   break;
#ifdef QK2_0
        case GGML_TYPE_Q2_0:    MMID_K80_GEMM_S(GGML_TYPE_Q2_0);    break;
#endif
        default: GGML_ABORT("mmid_k80: unsupported type %s", ggml_type_name(src0->type));
    }
#undef MMID_K80_GEMM_S
#undef MMID_K80_GEMM
    CUDA_CHECK(cudaGetLastError());
}
