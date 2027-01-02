#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>

namespace ffturbo::pq {

struct Rat64 {
    int64_t num = 0;
    int64_t den = 1; // invariant: den > 0, gcd(|num|, den) == 1
};

inline uint64_t abs_u64(int64_t v) {
    return (v < 0) ? (uint64_t)(-(v + 1)) + 1ULL : (uint64_t)v;
}

inline Rat64 make_rat(int64_t num, int64_t den) {
    if (den == 0) return {0, 1};
    if (num == 0) return {0, 1};
    bool neg = (num < 0) ^ (den < 0);
    uint64_t un = abs_u64(num);
    uint64_t ud = abs_u64(den);
    uint64_t g = std::gcd(un, ud);
    un /= g;
    ud /= g;
    // Clamp den to INT64_MAX (unreachable for valid media rationals)
    int64_t rn = neg ? -(int64_t)un : (int64_t)un;
    int64_t rd = (int64_t)ud;
    return {rn, rd};
}

inline double to_double(Rat64 r) {
    return (r.den > 0) ? (double)r.num / (double)r.den : 0.0;
}

// Exact __int128 division helpers (require den > 0)
inline int64_t div_floor_i128(__int128 num, __int128 den) {
    __int128 q = num / den;
    __int128 r = num % den;
    if (r < 0) q -= 1;
    return (int64_t)q;
}

inline int64_t div_ceil_i128(__int128 num, __int128 den) {
    __int128 q = num / den;
    __int128 r = num % den;
    if (r > 0) q += 1;
    return (int64_t)q;
}

// Round half away from zero (matches std::llround on exact rationals)
inline int64_t div_round_i128(__int128 num, __int128 den) {
    if (num >= 0) return (int64_t)((num + den / 2) / den);
    return -(int64_t)(((-num) + den / 2) / den);
}

inline int64_t rescale_round(int64_t v, int64_t num, int64_t den) {
    if (den < 0) { num = -num; den = -den; }
    return div_round_i128((__int128)v * (__int128)num, (__int128)den);
}

inline int64_t rescale_floor(int64_t v, int64_t num, int64_t den) {
    if (den < 0) { num = -num; den = -den; }
    return div_floor_i128((__int128)v * (__int128)num, (__int128)den);
}

inline int64_t rescale_ceil(int64_t v, int64_t num, int64_t den) {
    if (den < 0) { num = -num; den = -den; }
    return div_ceil_i128((__int128)v * (__int128)num, (__int128)den);
}

// Exact microsecond <-> audio sample conversion using __int128
inline int64_t us_to_samples(int64_t us, int32_t sample_rate) {
    return div_round_i128((__int128)us * (__int128)sample_rate, (__int128)1000000);
}

// Exact GOP [k_start, k_end) partition onto global target_fps grid.
// Output frame k lies at exact rational tick: first_pts + k * (tb.den * fps.den) / (tb.num * fps.num).
// A GOP covering [g_start_pts, g_end_pts) owns every integer k such that:
//     g_start_pts <= first_pts + k * step < g_end_pts
// Since k_start uses the exact same ceil formula as the preceding GOP's k_end,
// contiguous GOPs partition Z>=0 with 0 gaps and 0 duplicates over arbitrary duration.
inline bool resample_grid_bounds(int64_t g_start_pts, int64_t g_end_pts, int64_t first_pts,
                                 Rat64 time_base, Rat64 target_fps,
                                 int64_t& k_start, int64_t& k_end) {
    if (target_fps.num <= 0 || target_fps.den <= 0 || time_base.num <= 0 || time_base.den <= 0)
        return false;
    __int128 step_num = (__int128)time_base.den * (__int128)target_fps.den;
    __int128 step_den = (__int128)time_base.num * (__int128)target_fps.num;
    __int128 d_start  = (__int128)g_start_pts - (__int128)first_pts;
    __int128 d_end    = (__int128)g_end_pts   - (__int128)first_pts;
    k_start = div_ceil_i128(d_start * step_den, step_num);
    k_end   = div_ceil_i128(d_end   * step_den, step_num);
    return true;
}

inline int64_t grid_pts(int64_t first_pts, int64_t k, Rat64 time_base, Rat64 target_fps) {
    __int128 step_num = (__int128)time_base.den * (__int128)target_fps.den;
    __int128 step_den = (__int128)time_base.num * (__int128)target_fps.num;
    return first_pts + div_round_i128((__int128)k * step_num, step_den);
}

inline int64_t frame_dur_ticks(Rat64 time_base, Rat64 target_fps) {
    __int128 step_num = (__int128)time_base.den * (__int128)target_fps.den;
    __int128 step_den = (__int128)time_base.num * (__int128)target_fps.num;
    return std::max<int64_t>(1, div_round_i128(step_num, step_den));
}

// Parse non-negative decimal string "III[.FFF]" into exact scaled integer (val * scale),
// rounding half-up on any digits beyond log10(scale). Pure integer, zero IEEE-754 drift.
inline bool parse_decimal_scaled(const std::string& s, int64_t scale, int64_t& out) {
    if (s.empty()) return false;
    size_t i = 0, n = s.size();
    bool saw_digit = false;
    __int128 whole = 0;
    constexpr __int128 kMaxWhole = (__int128)std::numeric_limits<int64_t>::max() / 1000000000LL;
    while (i < n && std::isdigit((unsigned char)s[i])) {
        saw_digit = true;
        whole = whole * 10 + (s[i] - '0');
        if (whole > kMaxWhole) return false;
        i++;
    }
    __int128 frac = 0;
    if (i < n) {
        if (s[i] != '.') return false;
        i++;
        int64_t place = scale;
        bool round_up = false;
        while (i < n && std::isdigit((unsigned char)s[i])) {
            saw_digit = true;
            int d = s[i] - '0';
            if (place >= 10) {
                place /= 10;
                frac += (__int128)d * place;
            } else if (place == 1) {
                if (d >= 5) round_up = true;
                place = 0;
            }
            i++;
        }
        if (round_up) frac += 1;
    }
    if (!saw_digit || i != n) return false;
    __int128 total = whole * (__int128)scale + frac;
    if (total < 0 || total > std::numeric_limits<int64_t>::max()) return false;
    out = (int64_t)total;
    return true;
}

// Parse timestamp SS[.frac], MM:SS[.frac], or HH:MM:SS[.frac] into exact microseconds.
inline bool parse_time_us(const std::string& s, int64_t& out_us, bool allow_end = false) {
    if (s.empty()) return false;
    if (allow_end && (s == "end" || s == "END")) { out_us = -1; return true; }
    int64_t parts[3]{};
    int count = 0;
    size_t pos = 0;
    while (pos <= s.size()) {
        if (count >= 3) return false;
        size_t colon = s.find(':', pos);
        std::string tok = (colon == std::string::npos) ? s.substr(pos) : s.substr(pos, colon - pos);
        int64_t us = 0;
        if (!parse_decimal_scaled(tok, 1000000, us)) return false;
        parts[count++] = us;
        if (colon == std::string::npos) break;
        pos = colon + 1;
    }
    __int128 total = 0;
    if (count == 1)      total = parts[0];
    else if (count == 2) total = (__int128)parts[0] * 60 + parts[1];
    else if (count == 3) total = (__int128)parts[0] * 3600 + (__int128)parts[1] * 60 + parts[2];
    else return false;
    if (total < 0 || total > std::numeric_limits<int64_t>::max()) return false;
    out_us = (int64_t)total;
    return true;
}

// Parse bitrate string like "8M", "4.5M", "4500k", "1000000" into exact bits/sec.
inline bool parse_bitrate_bps(const std::string& s, int64_t& out_bps) {
    if (s.empty()) return false;
    size_t num_end = 0;
    while (num_end < s.size() && (std::isdigit((unsigned char)s[num_end]) || s[num_end] == '.')) num_end++;
    if (num_end == 0) return false;
    std::string num_part = s.substr(0, num_end);
    std::string unit_part = s.substr(num_end);

    int64_t mult = 1;
    if (!unit_part.empty()) {
        char u = (char)std::tolower((unsigned char)unit_part[0]);
        if (u == 'k') mult = 1000LL;
        else if (u == 'm') mult = 1000000LL;
        else if (u == 'g') mult = 1000000000LL;
        else return false;
        if (unit_part.size() > 2 || (unit_part.size() == 2 && std::tolower((unsigned char)unit_part[1]) != 'b'))
            return false;
    }
    int64_t bps = 0;
    if (!parse_decimal_scaled(num_part, mult, bps) || bps <= 0) return false;
    out_bps = bps;
    return true;
}

// Parse FPS into exact Rat64:
// - Recognizes standard NTSC broadcast shorthands (23.976, 29.97, 47.952, 59.94, 119.88) as exact N*1000/1001.
// - Accepts explicit rationals ("30000/1001", "24000/1001").
// - Accepts integers and arbitrary exact decimals ("30", "60", "25.5") reduced by gcd.
inline bool parse_fps_rat(const std::string& s, Rat64& out) {
    if (s.empty()) return false;
    // Canonical NTSC broadcast frame rates
    if (s == "23.976" || s == "23.98")  { out = {24000, 1001};  return true; }
    if (s == "29.97")                   { out = {30000, 1001};  return true; }
    if (s == "47.952")                  { out = {48000, 1001};  return true; }
    if (s == "59.94")                   { out = {60000, 1001};  return true; }
    if (s == "119.88")                  { out = {120000, 1001}; return true; }

    auto slash = s.find('/');
    if (slash != std::string::npos) {
        std::string a = s.substr(0, slash), b = s.substr(slash + 1);
        int64_t num = 0, den = 0;
        if (!parse_decimal_scaled(a, 1, num) || !parse_decimal_scaled(b, 1, den)) return false;
        if (num <= 0 || den <= 0 || num > den * 240LL) return false;
        out = make_rat(num, den);
        return out.num > 0 && out.den > 0 && out.num <= 240LL * out.den;
    }

    // Parse exact decimal with up to 6 fractional digits
    int64_t scaled = 0;
    if (!parse_decimal_scaled(s, 1000000, scaled) || scaled <= 0 || scaled > 240000000LL) return false;
    out = make_rat(scaled, 1000000);
    return out.num > 0 && out.den > 0 && out.num <= 240LL * out.den;
}

// Pure-integer Q15 audio fade helpers (zero float ops on S16 / S16P)
inline int32_t fade_gain_q15(int64_t p, int64_t s0, int64_t s1, int fade_n, bool fade_in, bool fade_out) {
    int64_t num = fade_n;
    if (fade_in  && p < s0 + fade_n)  num = std::min(num, std::clamp<int64_t>(p - s0, 0, fade_n));
    if (fade_out && p >= s1 - fade_n) num = std::min(num, std::clamp<int64_t>(s1 - 1 - p, 0, fade_n));
    if (num >= fade_n) return 32768;
    if (num <= 0) return 0;
    return (int32_t)(((int64_t)num * 32768LL + (fade_n / 2)) / fade_n);
}

inline int16_t mul_q15_round(int16_t sample, int32_t g_q15) {
    int32_t prod = (int32_t)sample * g_q15;
    int32_t bias = (prod < 0) ? -16384 : 16384;
    return (int16_t)((prod + bias) / 32768);
}

inline bool fade_window_overlaps(int64_t pos0, int len, int64_t s0, int64_t s1, int fade_n, bool fade_in, bool fade_out) {
    if ((!fade_in && !fade_out) || fade_n <= 0 || len <= 0) return false;
    bool in_hit  = fade_in  && (pos0 < s0 + fade_n);
    bool out_hit = fade_out && (pos0 + len > s1 - fade_n);
    return in_hit || out_hit;
}

inline void apply_fade_s16(int16_t* samples, int ch, int off, int len,
                           int64_t pos0, int64_t s0, int64_t s1, int fade_n, bool fade_in, bool fade_out) {
    if (!fade_window_overlaps(pos0, len, s0, s1, fade_n, fade_in, fade_out)) return;
    for (int i = 0; i < len; i++) {
        int32_t g = fade_gain_q15(pos0 + i, s0, s1, fade_n, fade_in, fade_out);
        if (g >= 32768) continue;
        int16_t* s = samples + (size_t)(off + i) * ch;
        for (int c = 0; c < ch; c++) s[c] = mul_q15_round(s[c], g);
    }
}

inline void apply_fade_s16p(int16_t* const* planes, int ch, int off, int len,
                            int64_t pos0, int64_t s0, int64_t s1, int fade_n, bool fade_in, bool fade_out) {
    if (!fade_window_overlaps(pos0, len, s0, s1, fade_n, fade_in, fade_out)) return;
    for (int i = 0; i < len; i++) {
        int32_t g = fade_gain_q15(pos0 + i, s0, s1, fade_n, fade_in, fade_out);
        if (g >= 32768) continue;
        int idx = off + i;
        for (int c = 0; c < ch; c++) planes[c][idx] = mul_q15_round(planes[c][idx], g);
    }
}

inline void apply_fade_flt(float* samples, int ch, int off, int len,
                           int64_t pos0, int64_t s0, int64_t s1, int fade_n, bool fade_in, bool fade_out) {
    if (!fade_window_overlaps(pos0, len, s0, s1, fade_n, fade_in, fade_out)) return;
    const float inv_n = 1.0f / (float)fade_n;
    for (int i = 0; i < len; i++) {
        int64_t p = pos0 + i, num = fade_n;
        if (fade_in  && p < s0 + fade_n)  num = std::min(num, std::clamp<int64_t>(p - s0, 0, fade_n));
        if (fade_out && p >= s1 - fade_n) num = std::min(num, std::clamp<int64_t>(s1 - 1 - p, 0, fade_n));
        if (num >= fade_n) continue;
        const float g = (float)num * inv_n;
        float* s = samples + (size_t)(off + i) * ch;
        for (int c = 0; c < ch; c++) s[c] *= g;
    }
}

inline void apply_fade_fltp(float* const* planes, int ch, int off, int len,
                            int64_t pos0, int64_t s0, int64_t s1, int fade_n, bool fade_in, bool fade_out) {
    if (!fade_window_overlaps(pos0, len, s0, s1, fade_n, fade_in, fade_out)) return;
    const float inv_n = 1.0f / (float)fade_n;
    for (int i = 0; i < len; i++) {
        int64_t p = pos0 + i, num = fade_n;
        if (fade_in  && p < s0 + fade_n)  num = std::min(num, std::clamp<int64_t>(p - s0, 0, fade_n));
        if (fade_out && p >= s1 - fade_n) num = std::min(num, std::clamp<int64_t>(s1 - 1 - p, 0, fade_n));
        if (num >= fade_n) continue;
        const float g = (float)num * inv_n;
        int idx = off + i;
        for (int c = 0; c < ch; c++) planes[c][idx] *= g;
    }
}

// Zero-bias 2x2 box average identity: floor((ceil((a+b)/2) + ceil((c+d)/2)) / 2)
// Matches ARM64 NEON 3-op vhaddq_u8(vrhaddq_u8(a, b), vrhaddq_u8(c, d)):
// exact on 100% of non-.5 sums, 50/50 unbiased tie-breaking on exact .5 sums (0.000 DC bias).
inline uint8_t chroma_box2x_zero_bias(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    uint32_t h0 = ((uint32_t)a + (uint32_t)b + 1u) >> 1;
    uint32_t h1 = ((uint32_t)c + (uint32_t)d + 1u) >> 1;
    return (uint8_t)((h0 + h1) >> 1);
}

} // namespace ffturbo::pq
