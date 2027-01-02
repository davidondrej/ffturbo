#pragma once

#include "pq_math.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define FFTURBO_HAS_NEON 1
#else
#define FFTURBO_HAS_NEON 0
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#define FFTURBO_HAS_AVX2 1
#else
#define FFTURBO_HAS_AVX2 0
#endif

namespace ffturbo::pq {

// Pure-integer Q14 separable 2-pass bicubic scaler (Keys B=0, C=0.6 — exact match to SWS_BICUBIC & Metal bicubic).
// Zero floating-point operations in both filter table construction and pixel loops.
//
// Arithmetic invariant:
//   - Tap weights w_q14[t] are exact __int128 rational Keys(B=0, C=0.6) weights quantized to Q14
//     with exact unity sum: sum_t w_q14[t] == 16384 (1 << 14).
//   - Horizontal pass: u8 * Q14 -> int32 accumulator -> (acc + 128) >> 8 -> int16_t Q6 ([-2610, +18926]).
//     Preserves full negative/positive bicubic ringing with 1/64 LSB precision and zero clamping.
//   - Vertical pass: int16_t Q6 * Q14 -> int32 accumulator -> clamp((acc + 524288) >> 20, 0, 255) -> uint8_t.
//   - Rolling L1/L2-hot ring buffer: only next_pow2(v_taps) intermediate rows live in cache at any instant.

struct AxisFilterQ14 {
    int crop_len = 0;
    int dst_len = 0;
    int filter_size = 0;    // exact tap count (<= crop_len)
    int stride_taps = 0;    // padded tap stride (SIMD-friendly on hpass, tight on vpass)
    int simd_safe_end = 0;  // max o where start[o] + simd_load_bytes <= crop_len
    bool identity = false;  // true when crop_len == dst_len
    bool simd_safe = false; // true when every row has start[o] + stride_taps <= crop_len
    std::vector<int32_t> start;   // [dst_len], crop-relative start index
    std::vector<int16_t> weights; // [dst_len * stride_taps], exact Q14 (sum == 16384)

    // Exact integer Keys bicubic (B=0, C=0.6) multiplied by 5 * V^3 for d = u / V (u >= 0, V > 0).
    static inline __int128 keys_cubic_raw(__int128 u, __int128 V) {
        if (u < V) {
            // 7*u^3 - 12*u^2*V + 5*V^3
            return 7 * u * u * u - 12 * u * u * V + 5 * V * V * V;
        }
        if (u < 2 * V) {
            // -3*(u - 2V)^2*(u - V)
            __int128 a = u - 2 * V;
            return -3 * a * a * (u - V);
        }
        return 0;
    }

    void build(int src_crop_len, int out_len, bool pad_for_h_simd = true) {
        crop_len = src_crop_len;
        dst_len = out_len;
        identity = (crop_len == dst_len);
        start.assign((size_t)dst_len, 0);
        weights.clear();
        if (identity || crop_len <= 0 || dst_len <= 0) {
            filter_size = 1;
            stride_taps = 1;
            simd_safe = false;
            return;
        }

        // Reduce ratio crop_len / dst_len by gcd so V^3 stays compact in __int128
        int g = std::gcd(crop_len, dst_len);
        int64_t rc = crop_len / g;
        int64_t rd = dst_len / g;

        // Filter widening factor s = max(rc / rd, 1) = S_num / S_den
        int64_t s_num = (rc > rd) ? rc : 1;
        int64_t s_den = (rc > rd) ? rd : 1;
        __int128 V = (__int128)2 * rd * s_num;
        __int128 denom_2x = (__int128)2 * rd * s_den;

        // Pass 1: find exact tight maximum active tap span across all output positions
        int tight_max = 1;
        for (int o = 0; o < dst_len; o++) {
            __int128 center_scaled = (__int128)(2 * o + 1) * rc * s_den;
            int64_t x_lo = div_floor_i128(center_scaled - 2 * V - rd * s_den, denom_2x);
            int64_t x_hi = div_ceil_i128(center_scaled + 2 * V - rd * s_den, denom_2x);
            int first_active = crop_len - 1, last_active = 0;
            bool any = false;
            for (int64_t x = x_lo; x <= x_hi; x++) {
                __int128 diff = (__int128)(2 * x + 1) * rd * s_den - center_scaled;
                __int128 u = (diff < 0) ? -diff : diff;
                if (u >= 2 * V || keys_cubic_raw(u, V) == 0) continue;
                int cx = (int)std::clamp<int64_t>(x, 0, crop_len - 1);
                first_active = std::min(first_active, cx);
                last_active = std::max(last_active, cx);
                any = true;
            }
            if (any) tight_max = std::max(tight_max, last_active - first_active + 1);
        }
        filter_size = std::clamp(tight_max, 1, crop_len);

        if (pad_for_h_simd) {
#if FFTURBO_HAS_NEON
            int padded = ((filter_size + 3) / 4) * 4;
#else
            int align = (filter_size <= 8) ? 8 : 16;
            int padded = ((filter_size + align - 1) / align) * align;
#endif
            if (crop_len >= padded && padded >= filter_size) {
                stride_taps = padded;
                simd_safe = true;
            } else {
                stride_taps = filter_size;
                simd_safe = false;
            }
        } else {
            stride_taps = filter_size;
            simd_safe = false;
        }

        weights.assign((size_t)dst_len * (size_t)stride_taps, 0);
        std::vector<__int128> raw((size_t)stride_taps);

        for (int o = 0; o < dst_len; o++) {
            __int128 C2 = (__int128)(2 * o + 1) * rc;
            __int128 center_scaled = C2 * s_den;
            int64_t x_lo = div_floor_i128(center_scaled - 2 * V - rd * s_den, denom_2x);
            int64_t x_hi = div_ceil_i128(center_scaled + 2 * V - rd * s_den, denom_2x);

            int first_active = crop_len - 1;
            bool any = false;
            for (int64_t x = x_lo; x <= x_hi; x++) {
                __int128 diff = (__int128)(2 * x + 1) * rd * s_den - center_scaled;
                __int128 u = (diff < 0) ? -diff : diff;
                if (u >= 2 * V || keys_cubic_raw(u, V) == 0) continue;
                int cx = (int)std::clamp<int64_t>(x, 0, crop_len - 1);
                first_active = std::min(first_active, cx);
                any = true;
            }
            if (!any) {
                first_active = (int)std::clamp<int64_t>(div_floor_i128(C2, (__int128)2 * rd), 0, crop_len - 1);
            }

            int st = first_active;
            if (st + stride_taps > crop_len) st = std::max(0, crop_len - stride_taps);
            start[(size_t)o] = st;

            std::fill(raw.begin(), raw.end(), (__int128)0);
            __int128 wsum = 0;
            for (int64_t x = x_lo; x <= x_hi; x++) {
                __int128 diff = (__int128)(2 * x + 1) * rd * s_den - center_scaled;
                __int128 u = (diff < 0) ? -diff : diff;
                if (u >= 2 * V) continue;
                __int128 w = keys_cubic_raw(u, V);
                if (w == 0) continue;
                int cx = (int)std::clamp<int64_t>(x, 0, crop_len - 1);
                int idx = std::clamp(cx - st, 0, stride_taps - 1);
                raw[(size_t)idx] += w;
                wsum += w;
            }

            int16_t* dst_w = weights.data() + (size_t)o * (size_t)stride_taps;
            if (wsum == 0) {
                dst_w[0] = 16384;
                continue;
            }

            int32_t qsum = 0;
            int best_idx = 0;
            __int128 best_val = raw[0];
            for (int t = 0; t < stride_taps; t++) {
                int16_t q = (int16_t)div_round_i128(raw[(size_t)t] * 16384, wsum);
                dst_w[t] = q;
                qsum += q;
                if (raw[(size_t)t] > best_val) { best_val = raw[(size_t)t]; best_idx = t; }
            }
            // Absorb rounding residual into peak center tap so sum == 16384 identically
            dst_w[best_idx] = (int16_t)(dst_w[best_idx] + (16384 - qsum));
        }

        // Compute prefix length safe for wider SIMD loads (e.g., 8B load for 4-tap tail, 16B load for 12-tap)
        int load_bytes = (stride_taps == 12) ? 16 : ((stride_taps + 7) & ~7);
        simd_safe_end = 0;
        if (simd_safe) {
            while (simd_safe_end < dst_len && start[(size_t)simd_safe_end] + load_bytes <= crop_len)
                simd_safe_end++;
        }
    }
};

// --- Horizontal pass kernels (uint8_t src row -> int16_t Q6 tmp row) ---

inline void hpass_row_scalar(const uint8_t* src, int16_t* dst, const AxisFilterQ14& f) {
    if (f.identity) {
        for (int o = 0; o < f.dst_len; o++) dst[o] = (int16_t)((int32_t)src[o] << 6);
        return;
    }
    const int stride = f.stride_taps;
    const int32_t* st = f.start.data();
    const int16_t* wt = f.weights.data();
    for (int o = 0; o < f.dst_len; o++) {
        const uint8_t* s = src + st[o];
        const int16_t* w = wt + (size_t)o * (size_t)stride;
        int32_t acc = 128;
        for (int t = 0; t < stride; t++) acc += (int32_t)s[t] * (int32_t)w[t];
        dst[o] = (int16_t)(acc >> 8);
    }
}

#if FFTURBO_HAS_NEON
inline void hpass_row_neon(const uint8_t* src, int16_t* dst, const AxisFilterQ14& f) {
    if (f.identity) {
        int o = 0;
        for (; o + 16 <= f.dst_len; o += 16) {
            uint8x16_t v = vld1q_u8(src + o);
            vst1q_s16(dst + o,     vreinterpretq_s16_u16(vshll_n_u8(vget_low_u8(v), 6)));
            vst1q_s16(dst + o + 8, vreinterpretq_s16_u16(vshll_n_u8(vget_high_u8(v), 6)));
        }
        for (; o < f.dst_len; o++) dst[o] = (int16_t)((int32_t)src[o] << 6);
        return;
    }
    if (!f.simd_safe) { hpass_row_scalar(src, dst, f); return; }

    const int stride = f.stride_taps;
    const int safe_end = f.simd_safe_end;
    const int32_t* st = f.start.data();
    const int16_t* wt = f.weights.data();
    int o = 0;

    if (stride == 4) {
        for (; o + 4 <= safe_end; o += 4) {
            const int16_t* w = wt + (size_t)o * 4;
            int16x4_t p0 = vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src + st[o + 0]))));
            int16x4_t p1 = vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src + st[o + 1]))));
            int16x4_t p2 = vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src + st[o + 2]))));
            int16x4_t p3 = vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src + st[o + 3]))));

            int32x4_t s0 = vmull_s16(p0, vld1_s16(w + 0));
            int32x4_t s1 = vmull_s16(p1, vld1_s16(w + 4));
            int32x4_t s2 = vmull_s16(p2, vld1_s16(w + 8));
            int32x4_t s3 = vmull_s16(p3, vld1_s16(w + 12));

            int32x4_t sum = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            vst1_s16(dst + o, vqrshrn_n_s32(sum, 8));
        }
    } else if (stride == 8) {
        for (; o + 4 <= safe_end; o += 4) {
            const int16_t* w = wt + (size_t)o * 8;
            int16x8_t p0 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src + st[o + 0])));
            int16x8_t p1 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src + st[o + 1])));
            int16x8_t p2 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src + st[o + 2])));
            int16x8_t p3 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src + st[o + 3])));

            int16x8_t w0 = vld1q_s16(w + 0);
            int16x8_t w1 = vld1q_s16(w + 8);
            int16x8_t w2 = vld1q_s16(w + 16);
            int16x8_t w3 = vld1q_s16(w + 24);

            int32x4_t s0 = vmlal_high_s16(vmull_s16(vget_low_s16(p0), vget_low_s16(w0)), p0, w0);
            int32x4_t s1 = vmlal_high_s16(vmull_s16(vget_low_s16(p1), vget_low_s16(w1)), p1, w1);
            int32x4_t s2 = vmlal_high_s16(vmull_s16(vget_low_s16(p2), vget_low_s16(w2)), p2, w2);
            int32x4_t s3 = vmlal_high_s16(vmull_s16(vget_low_s16(p3), vget_low_s16(w3)), p3, w3);

            int32x4_t sum = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            vst1_s16(dst + o, vqrshrn_n_s32(sum, 8));
        }
    } else if (stride == 12) {
        for (; o + 4 <= safe_end; o += 4) {
            const int16_t* w = wt + (size_t)o * 12;
            uint8x16_t r0 = vld1q_u8(src + st[o + 0]);
            uint8x16_t r1 = vld1q_u8(src + st[o + 1]);
            uint8x16_t r2 = vld1q_u8(src + st[o + 2]);
            uint8x16_t r3 = vld1q_u8(src + st[o + 3]);

            int16x8_t p0a = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(r0)));
            int16x8_t p1a = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(r1)));
            int16x8_t p2a = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(r2)));
            int16x8_t p3a = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(r3)));

            int16x4_t p0b = vget_low_s16(vreinterpretq_s16_u16(vmovl_high_u8(r0)));
            int16x4_t p1b = vget_low_s16(vreinterpretq_s16_u16(vmovl_high_u8(r1)));
            int16x4_t p2b = vget_low_s16(vreinterpretq_s16_u16(vmovl_high_u8(r2)));
            int16x4_t p3b = vget_low_s16(vreinterpretq_s16_u16(vmovl_high_u8(r3)));

            int16x8_t w0a = vld1q_s16(w + 0),  w1a = vld1q_s16(w + 12);
            int16x8_t w2a = vld1q_s16(w + 24), w3a = vld1q_s16(w + 36);

            int32x4_t s0 = vmlal_s16(vmlal_high_s16(vmull_s16(vget_low_s16(p0a), vget_low_s16(w0a)), p0a, w0a), p0b, vld1_s16(w + 8));
            int32x4_t s1 = vmlal_s16(vmlal_high_s16(vmull_s16(vget_low_s16(p1a), vget_low_s16(w1a)), p1a, w1a), p1b, vld1_s16(w + 20));
            int32x4_t s2 = vmlal_s16(vmlal_high_s16(vmull_s16(vget_low_s16(p2a), vget_low_s16(w2a)), p2a, w2a), p2b, vld1_s16(w + 32));
            int32x4_t s3 = vmlal_s16(vmlal_high_s16(vmull_s16(vget_low_s16(p3a), vget_low_s16(w3a)), p3a, w3a), p3b, vld1_s16(w + 44));

            int32x4_t sum = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            vst1_s16(dst + o, vqrshrn_n_s32(sum, 8));
        }
    } else if (stride == 16) {
        for (; o + 4 <= safe_end; o += 4) {
            const int16_t* w = wt + (size_t)o * 16;
            uint8x16_t r0 = vld1q_u8(src + st[o + 0]);
            uint8x16_t r1 = vld1q_u8(src + st[o + 1]);
            uint8x16_t r2 = vld1q_u8(src + st[o + 2]);
            uint8x16_t r3 = vld1q_u8(src + st[o + 3]);

            int16x8_t p0a = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(r0))), p0b = vreinterpretq_s16_u16(vmovl_high_u8(r0));
            int16x8_t p1a = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(r1))), p1b = vreinterpretq_s16_u16(vmovl_high_u8(r1));
            int16x8_t p2a = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(r2))), p2b = vreinterpretq_s16_u16(vmovl_high_u8(r2));
            int16x8_t p3a = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(r3))), p3b = vreinterpretq_s16_u16(vmovl_high_u8(r3));

            int16x8_t w0a = vld1q_s16(w + 0),  w0b = vld1q_s16(w + 8);
            int16x8_t w1a = vld1q_s16(w + 16), w1b = vld1q_s16(w + 24);
            int16x8_t w2a = vld1q_s16(w + 32), w2b = vld1q_s16(w + 40);
            int16x8_t w3a = vld1q_s16(w + 48), w3b = vld1q_s16(w + 56);

            int32x4_t s0 = vmlal_high_s16(vmlal_s16(vmlal_high_s16(vmull_s16(vget_low_s16(p0a), vget_low_s16(w0a)), p0a, w0a), vget_low_s16(p0b), vget_low_s16(w0b)), p0b, w0b);
            int32x4_t s1 = vmlal_high_s16(vmlal_s16(vmlal_high_s16(vmull_s16(vget_low_s16(p1a), vget_low_s16(w1a)), p1a, w1a), vget_low_s16(p1b), vget_low_s16(w1b)), p1b, w1b);
            int32x4_t s2 = vmlal_high_s16(vmlal_s16(vmlal_high_s16(vmull_s16(vget_low_s16(p2a), vget_low_s16(w2a)), p2a, w2a), vget_low_s16(p2b), vget_low_s16(w2b)), p2b, w2b);
            int32x4_t s3 = vmlal_high_s16(vmlal_s16(vmlal_high_s16(vmull_s16(vget_low_s16(p3a), vget_low_s16(w3a)), p3a, w3a), vget_low_s16(p3b), vget_low_s16(w3b)), p3b, w3b);

            int32x4_t sum = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            vst1_s16(dst + o, vqrshrn_n_s32(sum, 8));
        }
    } else {
        auto dot_long = [&](const uint8_t* sp, const int16_t* wp) -> int32x4_t {
            uint8x16_t r = vld1q_u8(sp);
            int16x8_t pa = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(r)));
            int16x8_t pb = vreinterpretq_s16_u16(vmovl_high_u8(r));
            int16x8_t wa = vld1q_s16(wp), wb = vld1q_s16(wp + 8);
            int32x4_t acc = vmull_s16(vget_low_s16(pa), vget_low_s16(wa));
            acc = vmlal_high_s16(acc, pa, wa);
            acc = vmlal_s16(acc, vget_low_s16(pb), vget_low_s16(wb));
            acc = vmlal_high_s16(acc, pb, wb);
            int t = 16;
            for (; t + 16 <= stride; t += 16) {
                r = vld1q_u8(sp + t);
                pa = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(r)));
                pb = vreinterpretq_s16_u16(vmovl_high_u8(r));
                wa = vld1q_s16(wp + t); wb = vld1q_s16(wp + t + 8);
                acc = vmlal_s16(acc, vget_low_s16(pa), vget_low_s16(wa));
                acc = vmlal_high_s16(acc, pa, wa);
                acc = vmlal_s16(acc, vget_low_s16(pb), vget_low_s16(wb));
                acc = vmlal_high_s16(acc, pb, wb);
            }
            if (t + 8 <= stride) {
                pa = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(sp + t)));
                wa = vld1q_s16(wp + t);
                acc = vmlal_s16(acc, vget_low_s16(pa), vget_low_s16(wa));
                acc = vmlal_high_s16(acc, pa, wa);
                t += 8;
            }
            if (t + 4 <= stride) {
                int16x4_t pc = vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(sp + t))));
                acc = vmlal_s16(acc, pc, vld1_s16(wp + t));
            }
            return acc;
        };
        for (; o + 4 <= safe_end; o += 4) {
            int32x4_t s0 = dot_long(src + st[o + 0], wt + (size_t)(o + 0) * (size_t)stride);
            int32x4_t s1 = dot_long(src + st[o + 1], wt + (size_t)(o + 1) * (size_t)stride);
            int32x4_t s2 = dot_long(src + st[o + 2], wt + (size_t)(o + 2) * (size_t)stride);
            int32x4_t s3 = dot_long(src + st[o + 3], wt + (size_t)(o + 3) * (size_t)stride);
            int32x4_t sum = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            vst1_s16(dst + o, vqrshrn_n_s32(sum, 8));
        }
    }
    for (; o < f.dst_len; o++) {
        const uint8_t* s = src + st[o];
        const int16_t* w = wt + (size_t)o * (size_t)stride;
        int32_t acc = 128;
        for (int t = 0; t < stride; t++) acc += (int32_t)s[t] * (int32_t)w[t];
        dst[o] = (int16_t)(acc >> 8);
    }
}
#endif

#if FFTURBO_HAS_AVX2
inline void hpass_row_avx2(const uint8_t* src, int16_t* dst, const AxisFilterQ14& f) {
    if (f.identity) {
        int o = 0;
        for (; o + 16 <= f.dst_len; o += 16) {
            __m128i u8 = _mm_loadu_si128((const __m128i*)(src + o));
            __m256i s16 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(u8), 6);
            _mm256_storeu_si256((__m256i*)(dst + o), s16);
        }
        for (; o < f.dst_len; o++) dst[o] = (int16_t)((int32_t)src[o] << 6);
        return;
    }
    if (!f.simd_safe) { hpass_row_scalar(src, dst, f); return; }

    const int stride = f.stride_taps;
    const int32_t* st = f.start.data();
    const int16_t* wt = f.weights.data();
    const __m128i bias128 = _mm_set1_epi32(128);
    int o = 0;

    if (stride == 8) {
        for (; o + 4 <= f.dst_len; o += 4) {
            // Pair pixels (o, o+1) into one YMM and (o+2, o+3) into a second YMM
            __m128i p0 = _mm_loadl_epi64((const __m128i*)(src + st[o + 0]));
            __m128i p1 = _mm_loadl_epi64((const __m128i*)(src + st[o + 1]));
            __m128i p2 = _mm_loadl_epi64((const __m128i*)(src + st[o + 2]));
            __m128i p3 = _mm_loadl_epi64((const __m128i*)(src + st[o + 3]));

            __m256i v01 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(p0, p1));
            __m256i v23 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(p2, p3));

            const int16_t* w = wt + (size_t)o * 8;
            __m256i m01 = _mm256_madd_epi16(v01, _mm256_loadu_si256((const __m256i*)(w + 0)));
            __m256i m23 = _mm256_madd_epi16(v23, _mm256_loadu_si256((const __m256i*)(w + 16)));

            // Single-uop horizontal reduction (zero phaddd): [p0, p1, p2, p3]
            __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(m01, m23), _mm256_unpackhi_epi32(m01, m23));
            __m256i s02 = _mm256_add_epi32(s01, _mm256_shuffle_epi32(s01, _MM_SHUFFLE(1, 0, 3, 2)));
            __m128i sum = _mm_unpacklo_epi32(_mm256_castsi256_si128(s02), _mm256_extracti128_si256(s02, 1));
            sum = _mm_srai_epi32(_mm_add_epi32(sum, bias128), 8);
            _mm_storel_epi64((__m128i*)(dst + o), _mm_packs_epi32(sum, sum));
        }
    } else if (stride == 16) {
        for (; o + 4 <= f.dst_len; o += 4) {
            const int16_t* w = wt + (size_t)o * 16;
            __m256i m0 = _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(src + st[o + 0]))),
                                           _mm256_loadu_si256((const __m256i*)(w + 0)));
            __m256i m1 = _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(src + st[o + 1]))),
                                           _mm256_loadu_si256((const __m256i*)(w + 16)));
            __m256i m2 = _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(src + st[o + 2]))),
                                           _mm256_loadu_si256((const __m256i*)(w + 32)));
            __m256i m3 = _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(src + st[o + 3]))),
                                           _mm256_loadu_si256((const __m256i*)(w + 48)));

            __m256i a01 = _mm256_add_epi32(_mm256_unpacklo_epi32(m0, m1), _mm256_unpackhi_epi32(m0, m1));
            __m256i a23 = _mm256_add_epi32(_mm256_unpacklo_epi32(m2, m3), _mm256_unpackhi_epi32(m2, m3));
            __m256i b   = _mm256_add_epi32(_mm256_unpacklo_epi64(a01, a23), _mm256_unpackhi_epi64(a01, a23));
            __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
            sum = _mm_srai_epi32(_mm_add_epi32(sum, bias128), 8);
            _mm_storel_epi64((__m128i*)(dst + o), _mm_packs_epi32(sum, sum));
        }
    } else {
        for (; o + 4 <= f.dst_len; o += 4) {
            const uint8_t* sp0 = src + st[o + 0];
            const uint8_t* sp1 = src + st[o + 1];
            const uint8_t* sp2 = src + st[o + 2];
            const uint8_t* sp3 = src + st[o + 3];
            const int16_t* wp0 = wt + (size_t)(o + 0) * (size_t)stride;
            const int16_t* wp1 = wt + (size_t)(o + 1) * (size_t)stride;
            const int16_t* wp2 = wt + (size_t)(o + 2) * (size_t)stride;
            const int16_t* wp3 = wt + (size_t)(o + 3) * (size_t)stride;
            __m256i m0 = _mm256_setzero_si256(), m1 = _mm256_setzero_si256();
            __m256i m2 = _mm256_setzero_si256(), m3 = _mm256_setzero_si256();
            for (int t = 0; t < stride; t += 16) {
                m0 = _mm256_add_epi32(m0, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sp0 + t))),
                                                            _mm256_loadu_si256((const __m256i*)(wp0 + t))));
                m1 = _mm256_add_epi32(m1, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sp1 + t))),
                                                            _mm256_loadu_si256((const __m256i*)(wp1 + t))));
                m2 = _mm256_add_epi32(m2, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sp2 + t))),
                                                            _mm256_loadu_si256((const __m256i*)(wp2 + t))));
                m3 = _mm256_add_epi32(m3, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sp3 + t))),
                                                            _mm256_loadu_si256((const __m256i*)(wp3 + t))));
            }
            __m256i a01 = _mm256_add_epi32(_mm256_unpacklo_epi32(m0, m1), _mm256_unpackhi_epi32(m0, m1));
            __m256i a23 = _mm256_add_epi32(_mm256_unpacklo_epi32(m2, m3), _mm256_unpackhi_epi32(m2, m3));
            __m256i b   = _mm256_add_epi32(_mm256_unpacklo_epi64(a01, a23), _mm256_unpackhi_epi64(a01, a23));
            __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
            sum = _mm_srai_epi32(_mm_add_epi32(sum, bias128), 8);
            _mm_storel_epi64((__m128i*)(dst + o), _mm_packs_epi32(sum, sum));
        }
    }
    for (; o < f.dst_len; o++) {
        const uint8_t* s = src + st[o];
        const int16_t* w = wt + (size_t)o * (size_t)stride;
        int32_t acc = 128;
        for (int t = 0; t < stride; t++) acc += (int32_t)s[t] * (int32_t)w[t];
        dst[o] = (int16_t)(acc >> 8);
    }
}
#endif

// --- Vertical pass kernels (K int16_t Q6 rows -> uint8_t output row) ---

inline void vpass_row_scalar(const int16_t* const* rows, const int16_t* w, int taps,
                             uint8_t* dst, int width, bool v_identity) {
    if (v_identity) {
        const int16_t* r = rows[0];
        for (int x = 0; x < width; x++) dst[x] = (uint8_t)std::clamp(((int32_t)r[x] + 32) >> 6, 0, 255);
        return;
    }
    for (int x = 0; x < width; x++) {
        int32_t acc = 1 << 19;
        for (int t = 0; t < taps; t++) acc += (int32_t)rows[t][x] * (int32_t)w[t];
        dst[x] = (uint8_t)std::clamp(acc >> 20, 0, 255);
    }
}

#if FFTURBO_HAS_NEON
inline void vpass_row_neon(const int16_t* const* rows, const int16_t* w, int taps,
                           uint8_t* dst, int width, bool v_identity) {
    if (v_identity) {
        const int16_t* r = rows[0];
        int x = 0;
        for (; x + 16 <= width; x += 16) {
            int16x8_t a = vrshrq_n_s16(vld1q_s16(r + x), 6);
            int16x8_t b = vrshrq_n_s16(vld1q_s16(r + x + 8), 6);
            vst1q_u8(dst + x, vcombine_u8(vqmovun_s16(a), vqmovun_s16(b)));
        }
        for (; x < width; x++) dst[x] = (uint8_t)std::clamp(((int32_t)r[x] + 32) >> 6, 0, 255);
        return;
    }
    // Compact non-zero vertical taps once per scanline (zero branches inside x loop)
    const int16_t* nz_rows[64];
    int16_t nz_w[64];
    int nz = 0;
    if (taps <= 64) {
        for (int t = 0; t < taps; t++) {
            if (w[t] != 0) { nz_rows[nz] = rows[t]; nz_w[nz] = w[t]; nz++; }
        }
    }
    const int16_t* const* ruse = (nz > 0) ? nz_rows : rows;
    const int16_t* wuse = (nz > 0) ? nz_w : w;
    const int nuse = (nz > 0) ? nz : taps;

    int x = 0;
    for (; x + 16 <= width; x += 16) {
        int16x8_t r0 = vld1q_s16(ruse[0] + x);
        int16x8_t r1 = vld1q_s16(ruse[0] + x + 8);
        int16_t w0 = wuse[0];
        int32x4_t a0 = vmull_n_s16(vget_low_s16(r0), w0);
        int32x4_t a1 = vmull_high_n_s16(r0, w0);
        int32x4_t a2 = vmull_n_s16(vget_low_s16(r1), w0);
        int32x4_t a3 = vmull_high_n_s16(r1, w0);
        for (int t = 1; t < nuse; t++) {
            int16_t wt = wuse[t];
            r0 = vld1q_s16(ruse[t] + x);
            r1 = vld1q_s16(ruse[t] + x + 8);
            a0 = vmlal_n_s16(a0, vget_low_s16(r0), wt);
            a1 = vmlal_high_n_s16(a1, r0, wt);
            a2 = vmlal_n_s16(a2, vget_low_s16(r1), wt);
            a3 = vmlal_high_n_s16(a3, r1, wt);
        }
        int16x8_t p0 = vcombine_s16(vqmovn_s32(vrshrq_n_s32(a0, 20)), vqmovn_s32(vrshrq_n_s32(a1, 20)));
        int16x8_t p1 = vcombine_s16(vqmovn_s32(vrshrq_n_s32(a2, 20)), vqmovn_s32(vrshrq_n_s32(a3, 20)));
        vst1q_u8(dst + x, vcombine_u8(vqmovun_s16(p0), vqmovun_s16(p1)));
    }
    for (; x < width; x++) {
        int32_t acc = 1 << 19;
        for (int t = 0; t < nuse; t++) acc += (int32_t)ruse[t][x] * (int32_t)wuse[t];
        dst[x] = (uint8_t)std::clamp(acc >> 20, 0, 255);
    }
}
#endif

#if FFTURBO_HAS_AVX2
inline void vpass_row_avx2(const int16_t* const* rows, const int16_t* w, int taps,
                           uint8_t* dst, int width, bool v_identity) {
    if (v_identity) {
        const int16_t* r = rows[0];
        const __m256i bias32 = _mm256_set1_epi16(32);
        int x = 0;
        for (; x + 16 <= width; x += 16) {
            __m256i v = _mm256_srai_epi16(_mm256_add_epi16(_mm256_loadu_si256((const __m256i*)(r + x)), bias32), 6);
            __m256i p = _mm256_packus_epi16(v, v);
            __m128i lo = _mm256_castsi256_si128(p);
            __m128i hi = _mm256_extracti128_si256(p, 1);
            _mm_storeu_si128((__m128i*)(dst + x), _mm_unpacklo_epi64(lo, hi));
        }
        for (; x < width; x++) dst[x] = (uint8_t)std::clamp(((int32_t)r[x] + 32) >> 6, 0, 255);
        return;
    }
    // Filter out zero-padded trailing taps once per row
    int active_taps = taps;
    while (active_taps > 0 && w[active_taps - 1] == 0) active_taps--;

    const __m256i bias = _mm256_set1_epi32(1 << 19);
    int x = 0;
    for (; x + 16 <= width; x += 16) {
        __m256i acc_lo = bias;
        __m256i acc_hi = bias;
        int t = 0;
        for (; t + 1 < active_taps; t += 2) {
            uint32_t wp = (uint32_t)(uint16_t)w[t] | ((uint32_t)(uint16_t)w[t + 1] << 16);
            __m256i wv = _mm256_set1_epi32((int32_t)wp);
            __m256i r0 = _mm256_loadu_si256((const __m256i*)(rows[t] + x));
            __m256i r1 = _mm256_loadu_si256((const __m256i*)(rows[t + 1] + x));
            acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r1), wv));
            acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r1), wv));
        }
        if (t < active_taps) {
            __m256i wv = _mm256_set1_epi32((int32_t)(uint16_t)w[t]);
            __m256i r0 = _mm256_loadu_si256((const __m256i*)(rows[t] + x));
            __m256i z = _mm256_setzero_si256();
            acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, z), wv));
            acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, z), wv));
        }
        __m256i s_lo = _mm256_srai_epi32(acc_lo, 20);
        __m256i s_hi = _mm256_srai_epi32(acc_hi, 20);
        // packs_epi32 restores linear order [0..7 | 8..15] directly!
        __m256i p16 = _mm256_packs_epi32(s_lo, s_hi);
        __m256i p8  = _mm256_packus_epi16(p16, p16);
        __m128i lo = _mm256_castsi256_si128(p8);
        __m128i hi = _mm256_extracti128_si256(p8, 1);
        _mm_storeu_si128((__m128i*)(dst + x), _mm_unpacklo_epi64(lo, hi));
    }
    for (; x < width; x++) {
        int32_t acc = 1 << 19;
        for (int t = 0; t < active_taps; t++) acc += (int32_t)rows[t][x] * (int32_t)w[t];
        dst[x] = (uint8_t)std::clamp(acc >> 20, 0, 255);
    }
}
#endif

// Single-plane reusable separable Q14 bicubic scaler with L1/L2-hot rolling ring buffer
class PlaneScalerQ14 {
public:
    void configure(int crop_w, int crop_h, int out_w, int out_h) {
        h_.build(crop_w, out_w, true);
        v_.build(crop_h, out_h, false);
        int need_slots = std::max(1, v_.stride_taps);
        ring_slots_ = 1;
        while (ring_slots_ < need_slots) ring_slots_ <<= 1;
        ring_mask_ = ring_slots_ - 1;
        row_stride_ = ((out_w + 15) & ~15);
        ring_.assign((size_t)ring_slots_ * (size_t)row_stride_, 0);
        row_ptrs_.resize((size_t)std::max(1, v_.stride_taps));
    }

    // Scale src (pointing at crop origin (crop_x, crop_y)) into dst (pointing at pad origin (pad_x, pad_y)).
    // If force_scalar is true, uses reference scalar path (for SIMD bit-exactness verification).
    void scale(const uint8_t* src, int src_stride, uint8_t* dst, int dst_stride, bool force_scalar = false) {
        const int out_w = h_.dst_len;
        const int out_h = v_.dst_len;
        if (out_w <= 0 || out_h <= 0) return;

        if (h_.identity && v_.identity) {
            for (int y = 0; y < out_h; y++)
                std::memcpy(dst + (size_t)y * (size_t)dst_stride, src + (size_t)y * (size_t)src_stride, (size_t)out_w);
            return;
        }

        const int vtaps = v_.identity ? 1 : v_.stride_taps;
        int computed_up_to = -1;

        for (int oy = 0; oy < out_h; oy++) {
            int sy0 = v_.identity ? oy : v_.start[(size_t)oy];
            int sy1 = sy0 + vtaps - 1;
            int fill_start = std::max(sy0, computed_up_to + 1);
            for (int sy = fill_start; sy <= sy1; sy++) {
                int16_t* slot = ring_.data() + (size_t)(sy & ring_mask_) * (size_t)row_stride_;
                const uint8_t* srow = src + (size_t)sy * (size_t)src_stride;
                if (force_scalar) {
                    hpass_row_scalar(srow, slot, h_);
                } else {
#if FFTURBO_HAS_NEON
                    hpass_row_neon(srow, slot, h_);
#elif FFTURBO_HAS_AVX2
                    hpass_row_avx2(srow, slot, h_);
#else
                    hpass_row_scalar(srow, slot, h_);
#endif
                }
            }
            if (sy1 > computed_up_to) computed_up_to = sy1;

            for (int t = 0; t < vtaps; t++)
                row_ptrs_[(size_t)t] = ring_.data() + (size_t)((sy0 + t) & ring_mask_) * (size_t)row_stride_;

            uint8_t* drow = dst + (size_t)oy * (size_t)dst_stride;
            const int16_t* vw = v_.identity ? nullptr : (v_.weights.data() + (size_t)oy * (size_t)vtaps);
            if (force_scalar) {
                vpass_row_scalar(row_ptrs_.data(), vw, vtaps, drow, out_w, v_.identity);
            } else {
#if FFTURBO_HAS_NEON
                vpass_row_neon(row_ptrs_.data(), vw, vtaps, drow, out_w, v_.identity);
#elif FFTURBO_HAS_AVX2
                vpass_row_avx2(row_ptrs_.data(), vw, vtaps, drow, out_w, v_.identity);
#else
                vpass_row_scalar(row_ptrs_.data(), vw, vtaps, drow, out_w, v_.identity);
#endif
            }
        }
    }

    const AxisFilterQ14& h_filter() const { return h_; }
    const AxisFilterQ14& v_filter() const { return v_; }

private:
    AxisFilterQ14 h_, v_;
    int ring_slots_ = 1, ring_mask_ = 0, row_stride_ = 0;
    std::vector<int16_t> ring_;
    std::vector<const int16_t*> row_ptrs_;
};

// Full 8-bit I420 (YUV420P / YUVJ420P) pure-integer Q14 crop + scale + pad engine
class BicubicScalerI420 {
public:
    void configure(int src_w, int src_h, int crop_x, int crop_y, int crop_w, int crop_h,
                   int dst_w, int dst_h, int pad_x, int pad_y, int pad_w, int pad_h, bool full_range) {
        src_w_ = src_w; src_h_ = src_h;
        crop_x_ = crop_x; crop_y_ = crop_y; crop_w_ = crop_w; crop_h_ = crop_h;
        dst_w_ = dst_w; dst_h_ = dst_h;
        pad_x_ = pad_x; pad_y_ = pad_y; pad_w_ = pad_w; pad_h_ = pad_h;
        full_range_ = full_range;

        y_scaler_.configure(crop_w, crop_h, pad_w, pad_h);
        uv_scaler_.configure(std::max(1, crop_w / 2), std::max(1, crop_h / 2),
                             std::max(1, pad_w / 2), std::max(1, pad_h / 2));
    }

    void scale(const uint8_t* src_y, int ys, const uint8_t* src_u, int us, const uint8_t* src_v, int vs,
               uint8_t* dst_base, bool force_scalar = false) {
        const size_t y_bytes  = (size_t)dst_w_ * (size_t)dst_h_;
        const size_t uv_bytes = (size_t)(dst_w_ / 2) * (size_t)(dst_h_ / 2);
        const int hw = dst_w_ / 2, hh = dst_h_ / 2;

        uint8_t* dst_y = dst_base;
        uint8_t* dst_u = dst_base + y_bytes;
        uint8_t* dst_v = dst_u + uv_bytes;

        if (pad_w_ != dst_w_ || pad_h_ != dst_h_) {
            fill_pad_borders(dst_y, dst_w_, dst_h_, pad_x_, pad_y_, pad_w_, pad_h_, full_range_ ? 0 : 16);
            fill_pad_borders(dst_u, hw, hh, pad_x_ / 2, pad_y_ / 2, pad_w_ / 2, pad_h_ / 2, 128);
            fill_pad_borders(dst_v, hw, hh, pad_x_ / 2, pad_y_ / 2, pad_w_ / 2, pad_h_ / 2, 128);
        }

        y_scaler_.scale(src_y + (size_t)crop_y_ * (size_t)ys + crop_x_, ys,
                        dst_y + (size_t)pad_y_ * (size_t)dst_w_ + pad_x_, dst_w_, force_scalar);
        uv_scaler_.scale(src_u + (size_t)(crop_y_ / 2) * (size_t)us + (crop_x_ / 2), us,
                         dst_u + (size_t)(pad_y_ / 2) * (size_t)hw + (pad_x_ / 2), hw, force_scalar);
        uv_scaler_.scale(src_v + (size_t)(crop_y_ / 2) * (size_t)vs + (crop_x_ / 2), vs,
                         dst_v + (size_t)(pad_y_ / 2) * (size_t)hw + (pad_x_ / 2), hw, force_scalar);
    }

    const PlaneScalerQ14& y_scaler() const { return y_scaler_; }
    const PlaneScalerQ14& uv_scaler() const { return uv_scaler_; }

private:
    static void fill_pad_borders(uint8_t* plane, int w, int h, int px, int py, int pw, int ph, uint8_t val) {
        if (py > 0) std::memset(plane, val, (size_t)py * (size_t)w);
        if (py + ph < h) std::memset(plane + (size_t)(py + ph) * (size_t)w, val, (size_t)(h - (py + ph)) * (size_t)w);
        int right_w = w - (px + pw);
        if (px > 0 || right_w > 0) {
            for (int y = py; y < py + ph; y++) {
                uint8_t* row = plane + (size_t)y * (size_t)w;
                if (px > 0) std::memset(row, val, (size_t)px);
                if (right_w > 0) std::memset(row + px + pw, val, (size_t)right_w);
            }
        }
    }

    int src_w_ = 0, src_h_ = 0;
    int crop_x_ = 0, crop_y_ = 0, crop_w_ = 0, crop_h_ = 0;
    int dst_w_ = 0, dst_h_ = 0;
    int pad_x_ = 0, pad_y_ = 0, pad_w_ = 0, pad_h_ = 0;
    bool full_range_ = false;
    PlaneScalerQ14 y_scaler_, uv_scaler_;
};

} // namespace ffturbo::pq
