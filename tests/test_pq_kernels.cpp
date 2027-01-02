// Portable C++20 verification & benchmark suite for ffturbo exact p/q math,
// Q15 audio fades, zero-bias 2x2 chroma averaging, and pure-integer Q14 separable bicubic scaler.
//
// Compile & run (portable, zero deps):
//   clang++ -O3 -std=c++20 -Wall -Wextra -Werror -Isrc tests/test_pq_kernels.cpp -o /tmp/test_pq && /tmp/test_pq
// Compile & run with libswscale A/B comparison (Linux / macOS with FFmpeg headers):
//   clang++ -O3 -march=native -std=c++20 -Wall -Wextra -Werror -DHAVE_SWSCALE -Isrc \
//           tests/test_pq_kernels.cpp $(pkg-config --cflags --libs libswscale libavutil) -o /tmp/test_pq && /tmp/test_pq

#include "cpu_scaler_pq.hpp"
#include "pq_math.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef HAVE_SWSCALE
extern "C" {
#include <libavutil/pixfmt.h>
#include <libswscale/swscale.h>
}
#endif

using namespace ffturbo;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...)                                                    \
    do {                                                                         \
        if (cond) {                                                              \
            g_pass++;                                                            \
        } else {                                                                 \
            fprintf(stderr, "FAIL: " msg "\n", ##__VA_ARGS__);                   \
            g_fail++;                                                            \
        }                                                                        \
    } while (0)

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// ============================================================================
// 1. Exact p/q FPS Grid Partition Test (100,000 GOPs across NTSC & integer FPS)
// ============================================================================
static void test_fps_grid_partition() {
    printf("[1] Exact p/q FPS grid partition (100,000 GOPs per mode)...\n");

    struct FpsCase {
        const char* label;
        pq::Rat64 fps;
        double legacy_fps; // what upstream std::atof produced
        pq::Rat64 tb;
        int64_t gop_ticks;
    };
    const FpsCase cases[] = {
        {"23.976 @ 90kHz (2s GOP)",    {24000, 1001}, 23.976, {1, 90000},   180180},
        {"29.97  @ 90kHz (2s GOP)",    {30000, 1001}, 29.97,  {1, 90000},   180180},
        {"59.94  @ 90kHz (2s GOP)",    {60000, 1001}, 59.94,  {1, 90000},   180180},
        {"24     @ 90kHz (2s GOP)",    {24, 1},       24.0,   {1, 90000},   180000},
        {"30     @ 90kHz (2s GOP)",    {30, 1},       30.0,   {1, 90000},   180000},
        {"60     @ 90kHz (2s GOP)",    {60, 1},       60.0,   {1, 90000},   180000},
        {"29.97  @ 1MHz  (2.002s)",    {30000, 1001}, 29.97,  {1, 1000000}, 2002000},
        {"23.976 @ 15360Hz (1s)",      {24000, 1001}, 23.976, {1, 15360},   15360},
        {"59.94  @ 48kHz (1-fr GOP)",  {60000, 1001}, 59.94,  {1, 48000},   800},
        {"24     @ 90kHz (short GOP)", {24, 1},       24.0,   {1, 90000},   1500}, // 60fps 1-frame GOP -> 24fps!
    };

    constexpr int64_t kNumGops = 100000;
    for (const auto& tc : cases) {
        const int64_t first_pts = 90000; // non-zero start PTS
        int64_t expected_next_k = 0;
        int64_t pq_gaps = 0, pq_dups = 0, pq_pts_err = 0;

        for (int64_t gi = 0; gi < kNumGops; gi++) {
            int64_t g_start = first_pts + gi * tc.gop_ticks;
            int64_t g_end   = g_start + tc.gop_ticks;
            int64_t ks = 0, ke = 0;
            bool ok = pq::resample_grid_bounds(g_start, g_end, first_pts, tc.tb, tc.fps, ks, ke);
            if (!ok) { pq_gaps++; break; }
            if (ks > expected_next_k) pq_gaps += (ks - expected_next_k);
            if (ks < expected_next_k) pq_dups += (expected_next_k - ks);
            if (ke < ks) pq_dups++;
            expected_next_k = ke;

            // Spot-check exact __int128 oracle on first & last frame of GOP
            if (ke > ks) {
                __int128 snum = (__int128)tc.tb.den * tc.fps.den;
                __int128 sden = (__int128)tc.tb.num * tc.fps.num;
                int64_t pts_s = pq::grid_pts(first_pts, ks, tc.tb, tc.fps);
                int64_t oracle_s = first_pts + (int64_t)((((__int128)ks * snum) + sden / 2) / sden);
                if (pts_s != oracle_s) pq_pts_err++;
                // Check exact partition invariant: g_start <= first_pts + k*step < g_end
                if ((__int128)ks * snum < (__int128)(g_start - first_pts) * sden) pq_pts_err++;
                if ((__int128)(ke - 1) * snum >= (__int128)(g_end - first_pts) * sden) pq_pts_err++;
            }
        }
        // Verify total emitted frames matches exact ceil(total_ticks * fps)
        __int128 tot_ticks = (__int128)kNumGops * tc.gop_ticks;
        int64_t expected_total = pq::div_ceil_i128(tot_ticks * tc.tb.num * tc.fps.num,
                                                   (__int128)tc.tb.den * tc.fps.den);

        CHECK(pq_gaps == 0 && pq_dups == 0 && pq_pts_err == 0 && expected_next_k == expected_total,
              "%s: gaps=%lld dups=%lld pts_err=%lld count=%lld vs %lld",
              tc.label, (long long)pq_gaps, (long long)pq_dups, (long long)pq_pts_err,
              (long long)expected_next_k, (long long)expected_total);
    }

    // Demonstrate concrete drift/duplication bugs in legacy double + 1e-6 logic:
    // Case A: 29.97 fps parsed as double (29.97 vs 30000/1001) over 10 hours (18,000 2.002s GOPs @ 90kHz)
    {
        const int64_t gops_10h = 18000;
        const int64_t gop_ticks = 180180; // exact 60 frames @ 30000/1001 fps in 90kHz ticks
        double legacy_step = 90000.0 / 29.97;
        int64_t legacy_frames = 0, pq_frames = 0;
        int64_t legacy_last_pts = 0, pq_last_pts = 0;
        for (int64_t gi = 0; gi < gops_10h; gi++) {
            int64_t gs = gi * gop_ticks, ge = gs + gop_ticks;
            int64_t lks = (int64_t)std::ceil(((double)gs - 1e-6) / legacy_step);
            int64_t lke = (int64_t)std::ceil(((double)ge - 1e-6) / legacy_step);
            if (lke <= lks) lke = lks + 1;
            legacy_frames += (lke - lks);
            legacy_last_pts = (int64_t)std::llround((double)(lke - 1) * legacy_step);

            int64_t pks = 0, pke = 0;
            pq::resample_grid_bounds(gs, ge, 0, {1, 90000}, {30000, 1001}, pks, pke);
            pq_frames += (pke - pks);
            pq_last_pts = pq::grid_pts(0, pke - 1, {1, 90000}, {30000, 1001});
        }
        printf("    Drift proof (10h 29.97fps @ 90kHz, exact 1,080,000 frames):\n");
        printf("      legacy double(29.97)+1e-6: %lld frames (drift = %+lld frames, last_pts diff = %+lld ticks)\n",
               (long long)legacy_frames, (long long)(legacy_frames - 1080000),
               (long long)(legacy_last_pts - pq_last_pts));
        printf("      exact p/q (30000/1001):    %lld frames (drift = 0 frames, exact)\n",
               (long long)pq_frames);
        CHECK(pq_frames == 1080000 && legacy_frames != 1080000, "10h 29.97fps drift demonstration");
    }

    // Case B: 1-frame GOP (60fps ProRes -> 24fps) where legacy `if (k_end <= k_start) k_end = k_start + 1` duplicates!
    {
        int64_t legacy_dups = 0, pq_dups = 0, pq_total = 0;
        int64_t prev_lke = 0, prev_pke = 0;
        double legacy_step = 90000.0 / 24.0;
        for (int64_t gi = 0; gi < 600; gi++) {
            int64_t gs = gi * 1500, ge = gs + 1500;
            int64_t lks = (int64_t)std::ceil(((double)gs - 1e-6) / legacy_step);
            int64_t lke = (int64_t)std::ceil(((double)ge - 1e-6) / legacy_step);
            if (lke <= lks) lke = lks + 1;
            if (lks < prev_lke) legacy_dups += (prev_lke - lks);
            prev_lke = lke;

            int64_t pks = 0, pke = 0;
            pq::resample_grid_bounds(gs, ge, 0, {1, 90000}, {24, 1}, pks, pke);
            if (pks < prev_pke) pq_dups += (prev_pke - pks);
            prev_pke = pke;
            pq_total += (pke - pks);
        }
        printf("    Short-GOP proof (10s 60fps 1-fr GOP -> 24fps, exact 240 frames):\n");
        printf("      legacy: %lld duplicate frame indices emitted | exact p/q: %lld dups, %lld frames\n",
               (long long)legacy_dups, (long long)pq_dups, (long long)pq_total);
        CHECK(pq_dups == 0 && pq_total == 240 && legacy_dups > 0, "short GOP zero-dup proof");
    }

    // Case C: IEEE-754 double step epsilon failure at large k (exact 30000/1001 @ 1000000Hz over 20h)
    {
        const int64_t tb_den = 1000000;
        const double step_d = (double)tb_den / (30000.0 / 1001.0); // 33366.666666666664... inexact in IEEE-754!
        int64_t mismatches = 0;
        for (int64_t k = 1000000; k < 2500000; k += 1000) {
            int64_t pts_d  = (int64_t)std::llround((double)k * step_d);
            int64_t pts_pq = pq::grid_pts(0, k, {1, tb_den}, {30000, 1001});
            // Check exact boundary k_start at pts_pq when step_d * k is exact integer (k % 3 == 0)
            if (k % 3 == 0) {
                int64_t exact_tick = (k / 3) * 100100LL;
                int64_t lks = (int64_t)std::ceil(((double)exact_tick - 1e-6) / step_d);
                int64_t pks = 0, pke = 0;
                pq::resample_grid_bounds(exact_tick, exact_tick + 100100, 0, {1, tb_den}, {30000, 1001}, pks, pke);
                if (lks != k) mismatches++;
                CHECK(pks == k && pts_pq == exact_tick, "exact tick boundary mismatch at k=%lld", (long long)k);
            }
            (void)pts_d;
        }
        printf("    IEEE-754 step-rounding boundary check (29.97 @ 1MHz, k in [1M..2.5M]): legacy mismatches=%lld, p/q=0\n",
               (long long)mismatches);
    }
}

// ============================================================================
// 2. Exact Timestamp, Bitrate, and FPS Parsing Tests
// ============================================================================
static void test_exact_parsing() {
    printf("[2] Exact decimal timestamp, bitrate, and NTSC FPS parsing...\n");
    int64_t us = 0;
    CHECK(pq::parse_time_us("12.345", us) && us == 12345000LL, "12.345 -> 12345000");
    CHECK(pq::parse_time_us("0:00.5", us) && us == 500000LL, "0:00.5 -> 500000");
    CHECK(pq::parse_time_us("0:03.2", us) && us == 3200000LL, "0:03.2 -> 3200000");
    CHECK(pq::parse_time_us("1:02:03.456789", us) && us == 3723456789LL, "1:02:03.456789 exact");
    CHECK(pq::parse_time_us("0.0000005", us) && us == 1LL, "half-microsecond rounds up");
    CHECK(pq::parse_time_us(".5", us) && us == 500000LL, ".5 -> 500000");
    CHECK(pq::parse_time_us("10.", us) && us == 10000000LL, "10. -> 10000000");
    CHECK(pq::parse_time_us("end", us, true) && us == -1LL, "end -> -1");
    CHECK(!pq::parse_time_us("end", us, false), "end rejected when allow_end=false");
    CHECK(!pq::parse_time_us("-1.0", us), "negative rejected");
    CHECK(!pq::parse_time_us("1:2:3:4", us), "4 fields rejected");
    CHECK(!pq::parse_time_us("", us), "empty rejected");

    // Concrete case where double * 1e6 drifts by 1 us due to binary representation:
    // "1.0000025": IEEE-754 double is 1.0000024999999998831..., * 1e6 = 1000002.49999999988 -> std::llround = 1000002,
    // whereas exact decimal half-up rounding is 1000003 us!
    int64_t exact_edge = 0;
    CHECK(pq::parse_time_us("1.0000025", exact_edge) && exact_edge == 1000003LL, "1.0000025 exact");
    volatile double parsed_d = std::strtod("1.0000025", nullptr);
    int64_t dbl_edge = (int64_t)std::llround(parsed_d * 1e6);
    printf("    Decimal edge proof (\"1.0000025\"): double*1e6=%lld us vs exact p/q=%lld us\n",
           (long long)dbl_edge, (long long)exact_edge);
    CHECK(dbl_edge != exact_edge, "double*1e6 loses half-us tie on 1.0000025");

    int64_t bps = 0;
    CHECK(pq::parse_bitrate_bps("8M", bps) && bps == 8000000LL, "8M");
    CHECK(pq::parse_bitrate_bps("4.5M", bps) && bps == 4500000LL, "4.5M");
    CHECK(pq::parse_bitrate_bps("4500k", bps) && bps == 4500000LL, "4500k");
    CHECK(pq::parse_bitrate_bps("1.5Gb", bps) && bps == 1500000000LL, "1.5Gb");
    CHECK(!pq::parse_bitrate_bps("0M", bps), "0M rejected");
    CHECK(!pq::parse_bitrate_bps("8X", bps), "8X rejected");

    pq::Rat64 fps{};
    CHECK(pq::parse_fps_rat("23.976", fps) && fps.num == 24000 && fps.den == 1001, "23.976 -> 24000/1001");
    CHECK(pq::parse_fps_rat("29.97", fps)  && fps.num == 30000 && fps.den == 1001, "29.97 -> 30000/1001");
    CHECK(pq::parse_fps_rat("59.94", fps)  && fps.num == 60000 && fps.den == 1001, "59.94 -> 60000/1001");
    CHECK(pq::parse_fps_rat("30000/1001", fps) && fps.num == 30000 && fps.den == 1001, "30000/1001");
    CHECK(pq::parse_fps_rat("30", fps)     && fps.num == 30 && fps.den == 1, "30 -> 30/1");
    CHECK(pq::parse_fps_rat("12.5", fps)   && fps.num == 25 && fps.den == 2, "12.5 -> 25/2");
    CHECK(!pq::parse_fps_rat("0", fps) && !pq::parse_fps_rat("300", fps), "bounds enforced");
}

// ============================================================================
// 3. Audio Sample Boundaries & Q15 Integer Fade Bit-Exactness Tests
// ============================================================================
static void test_audio_pq_and_q15_fade() {
    printf("[3] Exact __int128 audio sample boundaries & Q15 fade...\n");

    // 48kHz & 44.1kHz sample boundaries over 100 hours (3.6e11 us -> 3.6e11 * 48000 = 1.728e16 > 2^53!)
    const int64_t us_100h = 100LL * 3600LL * 1000000LL + 123456LL;
    int64_t s_exact = pq::us_to_samples(us_100h, 48000);
    int64_t s_oracle = (int64_t)((((__int128)us_100h * 48000) + 500000) / 1000000);
    int64_t s_double = (int64_t)std::llround((double)us_100h * 48000.0 / 1e6);
    CHECK(s_exact == s_oracle, "100h 48kHz us_to_samples exact");
    // Also test 44.1kHz at 72h + 1us where double loses LSB precision
    const int64_t us_72h = 72LL * 3600LL * 1000000LL + 500001LL;
    int64_t s44_exact = pq::us_to_samples(us_72h, 44100);
    int64_t s44_oracle = (int64_t)((((__int128)us_72h * 44100) + 500000) / 1000000);
    CHECK(s44_exact == s44_oracle, "72h 44.1kHz us_to_samples exact");
    (void)s_double;

    // Q15 fade tests: S16 interleaved and S16P planar
    const int fade_n = 144; // 3ms @ 48kHz
    const int len = 512;
    const int ch = 2;
    const int64_t s0 = 1000, s1 = 1000 + len;

    std::vector<int16_t> buf_i(len * ch);
    std::vector<int16_t> buf_ref(len * ch);
    std::vector<int16_t> p0(len), p1(len);
    for (int i = 0; i < len; i++) {
        int16_t L = (int16_t)(((i * 997) % 65535) - 32768);
        int16_t R = (int16_t)(32767 - ((i * 571) % 65535));
        buf_i[i * 2 + 0] = buf_ref[i * 2 + 0] = p0[i] = L;
        buf_i[i * 2 + 1] = buf_ref[i * 2 + 1] = p1[i] = R;
    }
    int16_t* planes[2] = { p0.data(), p1.data() };

    pq::apply_fade_s16(buf_i.data(), ch, 0, len, s0, s0, s1, fade_n, true, true);
    pq::apply_fade_s16p(planes, ch, 0, len, s0, s0, s1, fade_n, true, true);

    int max_err = 0;
    int planar_mismatch = 0;
    for (int i = 0; i < len; i++) {
        if (p0[i] != buf_i[i * 2 + 0] || p1[i] != buf_i[i * 2 + 1]) planar_mismatch++;
        int64_t p = s0 + i;
        double g = 1.0;
        if (p < s0 + fade_n)  g = std::min(g, (double)(p - s0) / (double)fade_n);
        if (p >= s1 - fade_n) g = std::min(g, (double)(s1 - 1 - p) / (double)fade_n);
        g = std::clamp(g, 0.0, 1.0);
        for (int c = 0; c < ch; c++) {
            int ref = (int)std::llround((double)buf_ref[i * ch + c] * g);
            int err = std::abs((int)buf_i[i * ch + c] - ref);
            max_err = std::max(max_err, err);
        }
    }
    // Check exact endpoints & extreme -32768/+32767 unity preservation
    CHECK(buf_i[0] == 0 && buf_i[1] == 0, "fade-in start is exact 0");
    CHECK(buf_i[(len - 1) * 2] == 0 && buf_i[(len - 1) * 2 + 1] == 0, "fade-out end is exact 0");
    CHECK(pq::mul_q15_round(-32768, 32768) == -32768 && pq::mul_q15_round(32767, 32768) == 32767, "Q15 unity exact");
    CHECK(pq::mul_q15_round(-32768, 0) == 0 && pq::mul_q15_round(32767, 0) == 0, "Q15 zero exact");
    CHECK(planar_mismatch == 0, "S16 and S16P fade are bit-identical");
    CHECK(max_err <= 1, "Q15 fade max error vs double oracle <= 1 LSB (got %d)", max_err);
    CHECK(!pq::fade_window_overlaps(s0 + fade_n, 100, s0, s1, fade_n, true, true), "O(1) non-fade early-out");
    printf("    Q15 fade S16/S16P: planar_mismatch=%d, max_err_vs_f64=%d LSB (out of 32768)\n",
           planar_mismatch, max_err);
}

// ============================================================================
// 4. Exhaustive 2x2 Chroma Rounding Parity Check (Zero-Bias 3-op NEON identity)
// ============================================================================
static void test_chroma_2x2_rounding() {
    printf("[4] Exhaustive 2x2 chroma rounding parity (all 256^2 / mod-4 classes)...\n");
    double bias_zero = 0.0, bias_vrhadd3 = 0.0, bias_add2 = 0.0;
    int non_tie_err = 0;
    int const_err = 0;
    for (int c = 0; c < 256; c++) {
        uint8_t u = (uint8_t)c;
        if (pq::chroma_box2x_zero_bias(u, u, u, u) != u) const_err++;
    }
    // Exhaustively test all 4^4 = 256 residue tuples (a,b,c,d) in [100..103]^4
    for (int a = 100; a < 104; a++)
      for (int b = 100; b < 104; b++)
        for (int c = 100; c < 104; c++)
          for (int d = 100; d < 104; d++) {
              double exact = (a + b + c + d) / 4.0;
              uint8_t z = pq::chroma_box2x_zero_bias((uint8_t)a, (uint8_t)b, (uint8_t)c, (uint8_t)d);
              uint8_t v3 = (uint8_t)((((a + b + 1) >> 1) + ((c + d + 1) >> 1) + 1) >> 1);
              uint8_t a2 = (uint8_t)((a + b + c + d + 2) >> 2);
              bias_zero += (z - exact);
              bias_vrhadd3 += (v3 - exact);
              bias_add2 += (a2 - exact);
              if (((a + b + c + d) & 3) != 2) {
                  int nearest = (int)std::llround(exact);
                  if (z != nearest) non_tie_err++;
              }
          }
    bias_zero /= 256.0;
    bias_vrhadd3 /= 256.0;
    bias_add2 /= 256.0;
    printf("    DC bias: vhadd(vrhadd,vrhadd)=%+.4f | vrhadd(vrhadd,vrhadd)=%+.4f | (+2>>2)=%+.4f | non_tie_err=%d\n",
           bias_zero, bias_vrhadd3, bias_add2, non_tie_err);
    CHECK(const_err == 0 && non_tie_err == 0 && std::abs(bias_zero) < 1e-12,
          "vhadd(vrhadd,vrhadd) is exact on all non-ties with 0.0000 DC bias");
}

// ============================================================================
// 5. Pure-Integer Q14 Separable Bicubic Accuracy, Metal-2-Pass Parity & Speed
// ============================================================================
static double cubic_ref(double d) {
    d = std::fabs(d);
    if (d < 1.0) return (1.4 * d - 2.4) * d * d + 1.0;
    if (d < 2.0) return ((3.0 - 0.6 * d) * d - 4.8) * d + 2.4;
    return 0.0;
}

// Exact double-precision 2D bicubic oracle matching upstream Metal bicubic() & SWS_BICUBIC
static void bicubic_2d_oracle_plane(const uint8_t* src, int src_stride,
                                    int crop_x, int crop_y, int crop_w, int crop_h,
                                    uint8_t* dst, int dst_stride, int out_w, int out_h) {
    const double scaleX = (double)crop_w / (double)out_w;
    const double scaleY = (double)crop_h / (double)out_h;
    const double sx = std::max(scaleX, 1.0);
    const double sy = std::max(scaleY, 1.0);
    for (int oy = 0; oy < out_h; oy++) {
        double cy = (oy + 0.5) * scaleY;
        double firstY = std::ceil(cy - 2.0 * sy - 0.5) + 0.5;
        double endY = cy + 2.0 * sy;
        for (int ox = 0; ox < out_w; ox++) {
            double cx = (ox + 0.5) * scaleX;
            double firstX = std::ceil(cx - 2.0 * sx - 0.5) + 0.5;
            double endX = cx + 2.0 * sx;
            double sum = 0.0, wsum = 0.0;
            for (double y = firstY; y < endY; y += 1.0) {
                double wy = cubic_ref((y - cy) / sy);
                int ry = std::clamp((int)std::floor(y), 0, crop_h - 1);
                const uint8_t* row = src + (size_t)(crop_y + ry) * (size_t)src_stride + crop_x;
                for (double x = firstX; x < endX; x += 1.0) {
                    double w = cubic_ref((x - cx) / sx) * wy;
                    int rx = std::clamp((int)std::floor(x), 0, crop_w - 1);
                    sum += w * (double)row[rx];
                    wsum += w;
                }
            }
            int val = (int)std::floor(std::clamp(sum / wsum + 0.5, 0.0, 255.0));
            dst[(size_t)oy * (size_t)dst_stride + ox] = (uint8_t)val;
        }
    }
}

// Simulate our 2-pass Metal R16Unorm separable pipeline (v*0.5+0.25 -> uint16 -> v*2.0-0.5)
static void metal_2pass_r16unorm_sim(const uint8_t* src, int src_stride,
                                     int crop_x, int crop_y, int crop_w, int crop_h,
                                     uint8_t* dst, int dst_stride, int out_w, int out_h) {
    const float scaleX = (float)crop_w / (float)out_w;
    const float scaleY = (float)crop_h / (float)out_h;
    const float sx = std::max(scaleX, 1.0f);
    const float sy = std::max(scaleY, 1.0f);
    std::vector<uint16_t> tmp((size_t)crop_h * (size_t)out_w);

    auto cubic_f = [](float d) {
        d = std::fabs(d);
        return d < 1.0f ? (1.4f * d - 2.4f) * d * d + 1.0f
             : d < 2.0f ? ((3.0f - 0.6f * d) * d - 4.8f) * d + 2.4f : 0.0f;
    };

    for (int ry = 0; ry < crop_h; ry++) {
        const uint8_t* row = src + (size_t)(crop_y + ry) * (size_t)src_stride;
        for (int ox = 0; ox < out_w; ox++) {
            float cx = (float)crop_x + ((float)ox + 0.5f) * scaleX;
            float firstX = std::ceil(cx - 2.0f * sx - 0.5f) + 0.5f;
            float endX = cx + 2.0f * sx;
            float sum = 0.0f, wsum = 0.0f;
            for (float x = firstX; x < endX; x += 1.0f) {
                float w = cubic_f((x - cx) / sx);
                int rx = (int)std::clamp(x, (float)crop_x, (float)(crop_x + crop_w - 1));
                sum += w * ((float)row[rx] / 255.0f);
                wsum += w;
            }
            float enc = std::clamp((sum / wsum) * 0.5f + 0.25f, 0.0f, 1.0f);
            tmp[(size_t)ry * (size_t)out_w + ox] = (uint16_t)std::llround((double)enc * 65535.0);
        }
    }
    for (int oy = 0; oy < out_h; oy++) {
        float cy = ((float)oy + 0.5f) * scaleY;
        float firstY = std::ceil(cy - 2.0f * sy - 0.5f) + 0.5f;
        float endY = cy + 2.0f * sy;
        for (int ox = 0; ox < out_w; ox++) {
            float sum = 0.0f, wsum = 0.0f;
            for (float y = firstY; y < endY; y += 1.0f) {
                float w = cubic_f((y - cy) / sy);
                int ry = (int)std::clamp(y, 0.0f, (float)(crop_h - 1));
                float dec = ((float)tmp[(size_t)ry * (size_t)out_w + ox] / 65535.0f) * 2.0f - 0.5f;
                sum += w * dec;
                wsum += w;
            }
            float v = std::clamp((sum / wsum) * 255.0f + 0.5f, 0.0f, 255.0f);
            dst[(size_t)oy * (size_t)dst_stride + ox] = (uint8_t)v;
        }
    }
}

static void fill_synthetic_i420(std::vector<uint8_t>& buf, int w, int h) {
    size_t yb = (size_t)w * (size_t)h, uvb = (size_t)(w / 2) * (size_t)(h / 2);
    buf.resize(yb + 2 * uvb);
    uint8_t* Y = buf.data();
    uint8_t* U = Y + yb;
    uint8_t* V = U + uvb;
    // Rich high-frequency edges + ramps + checkerboard zones to stress bicubic ringing
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            uint8_t val = (uint8_t)((x * 3 + y * 5) & 255);
            if (((x / 32) ^ (y / 32)) & 1) val = (uint8_t)(235 - (val >> 2));
            if (x == w / 2 || y == h / 2 || ((x - y) & 127) == 0) val = 255;
            if (((x + y) & 127) == 0) val = 0;
            Y[(size_t)y * (size_t)w + x] = val;
        }
    }
    for (int y = 0; y < h / 2; y++) {
        for (int x = 0; x < w / 2; x++) {
            U[(size_t)y * (size_t)(w / 2) + x] = (uint8_t)(64 + ((x * 7 + y * 3) & 127));
            V[(size_t)y * (size_t)(w / 2) + x] = (uint8_t)(200 - ((x * 5 + y * 11) & 127));
        }
    }
}

struct DiffStats {
    int max_err = 0;
    double mae = 0.0;
    double psnr = 99.99;
};

static DiffStats compare_buf(const uint8_t* a, const uint8_t* b, size_t n) {
    DiffStats s;
    double sum_abs = 0.0, sum_sq = 0.0;
    for (size_t i = 0; i < n; i++) {
        int d = std::abs((int)a[i] - (int)b[i]);
        if (d > s.max_err) s.max_err = d;
        sum_abs += d;
        sum_sq += (double)d * (double)d;
    }
    s.mae = sum_abs / (double)n;
    double mse = sum_sq / (double)n;
    s.psnr = (mse > 0.0) ? (10.0 * std::log10((255.0 * 255.0) / mse)) : 99.99;
    return s;
}

static void test_scaler_accuracy_and_benchmark() {
    printf("[5] Pure-integer Q14 separable bicubic accuracy, Metal R16Unorm parity & speed benchmark...\n");

    // First verify filter invariants: exact Q14 unity sum == 16384 and constant-image identity for all 0..255
    {
        pq::AxisFilterQ14 f;
        const int pairs[][2] = {{3840, 1280}, {3840, 2560}, {1216, 1080}, {2160, 1920}, {1920, 720}, {1080, 1280}, {640, 1920}};
        int bad_sum = 0, bad_bounds = 0;
        for (const auto& pr : pairs) {
            f.build(pr[0], pr[1]);
            for (int o = 0; o < pr[1]; o++) {
                if (f.start[(size_t)o] < 0 || f.start[(size_t)o] + f.stride_taps > pr[0]) bad_bounds++;
                int32_t sum = 0;
                for (int t = 0; t < f.stride_taps; t++) sum += f.weights[(size_t)o * (size_t)f.stride_taps + t];
                if (sum != 16384) bad_sum++;
            }
        }
        CHECK(bad_sum == 0 && bad_bounds == 0, "AxisFilterQ14 exact Q14 sum==16384 and in-bounds (bad_sum=%d bad_bounds=%d)", bad_sum, bad_bounds);

        // Constant image identity across all 256 byte values
        pq::PlaneScalerQ14 ps;
        ps.configure(128, 96, 84, 64);
        std::vector<uint8_t> in(128 * 96), out(84 * 64);
        int const_mismatch = 0;
        for (int v = 0; v < 256; v++) {
            std::fill(in.begin(), in.end(), (uint8_t)v);
            ps.scale(in.data(), 128, out.data(), 84);
            for (uint8_t p : out) if (p != (uint8_t)v) const_mismatch++;
        }
        CHECK(const_mismatch == 0, "Constant image exact identity for all 0..255 (mismatches=%d)", const_mismatch);
    }

    // Verify 2D double oracle vs Q14 scalar vs Q14 SIMD vs Metal 2-pass R16Unorm on representative crop+scale cases
    {
        const int W = 384, H = 216; // 1/10th of 4K for fast exact 2D oracle verification
        std::vector<uint8_t> src;
        fill_synthetic_i420(src, W, H);
        struct OracleCase { const char* name; int cx, cy, cw, ch, ow, oh; };
        const OracleCase ocases[] = {
            {"4K->720p ratio (384x216 -> 128x72)",         0,   0, 384, 216, 128,  72},
            {"4K->1440p ratio (384x216 -> 256x144)",       0,   0, 384, 216, 256, 144},
            {"4K->9:16 crop ratio (122x216 -> 108x192)", 130,   0, 122, 216, 108, 192},
            {"Upscale (384x216 -> 512x288)",               0,   0, 384, 216, 512, 288},
        };
        for (const auto& oc : ocases) {
            std::vector<uint8_t> out_oracle((size_t)oc.ow * oc.oh);
            std::vector<uint8_t> out_metal2((size_t)oc.ow * oc.oh);
            std::vector<uint8_t> out_pq_sc((size_t)oc.ow * oc.oh);
            std::vector<uint8_t> out_pq_simd((size_t)oc.ow * oc.oh);

            bicubic_2d_oracle_plane(src.data(), W, oc.cx, oc.cy, oc.cw, oc.ch, out_oracle.data(), oc.ow, oc.ow, oc.oh);
            metal_2pass_r16unorm_sim(src.data(), W, oc.cx, oc.cy, oc.cw, oc.ch, out_metal2.data(), oc.ow, oc.ow, oc.oh);

            pq::PlaneScalerQ14 ps;
            ps.configure(oc.cw, oc.ch, oc.ow, oc.oh);
            ps.scale(src.data() + (size_t)oc.cy * W + oc.cx, W, out_pq_sc.data(), oc.ow, true);
            ps.scale(src.data() + (size_t)oc.cy * W + oc.cx, W, out_pq_simd.data(), oc.ow, false);

            DiffStats simd_vs_sc = compare_buf(out_pq_simd.data(), out_pq_sc.data(), out_pq_sc.size());
            DiffStats pq_vs_ora  = compare_buf(out_pq_simd.data(), out_oracle.data(), out_oracle.size());
            DiffStats m2_vs_ora  = compare_buf(out_metal2.data(),  out_oracle.data(), out_oracle.size());
            DiffStats pq_vs_m2   = compare_buf(out_pq_simd.data(), out_metal2.data(), out_metal2.size());

            printf("    %-42s | SIMD==scalar:%d | Q14 vs f64: max=%d PSNR=%.2fdB | Metal2P vs f64: max=%d PSNR=%.2fdB | Q14 vs M2P: max=%d PSNR=%.2fdB\n",
                   oc.name, simd_vs_sc.max_err, pq_vs_ora.max_err, pq_vs_ora.psnr,
                   m2_vs_ora.max_err, m2_vs_ora.psnr, pq_vs_m2.max_err, pq_vs_m2.psnr);
            CHECK(simd_vs_sc.max_err == 0, "%s: SIMD must be bit-exact vs scalar", oc.name);
            CHECK(pq_vs_ora.max_err <= 1 && pq_vs_ora.psnr >= 55.0, "%s: Q14 vs f64 oracle <= 1 LSB", oc.name);
            CHECK(m2_vs_ora.max_err <= 1 && m2_vs_ora.psnr >= 60.0, "%s: Metal 2-pass R16Unorm vs f64 oracle <= 1 LSB", oc.name);
            CHECK(pq_vs_m2.max_err <= 1 && pq_vs_m2.psnr >= 55.0, "%s: CPU Q14 vs Metal 2-pass parity (T26 consistency)", oc.name);
        }
    }

    // Full-resolution 4K benchmarks (with optional system libswscale A/B comparison!)
    struct BenchCase {
        const char* name;
        int sw, sh, cx, cy, cw, ch, dw, dh, px, py, pw, ph;
        int iters;
    };
    const BenchCase bcases[] = {
        {"4K -> 1080x1920 (9:16 crop)",   3840, 2160, 1312, 0, 1216, 2160, 1080, 1920, 0, 0, 1080, 1920, 25},
        {"4K -> 1280x720  (720p)",        3840, 2160,    0, 0, 3840, 2160, 1280,  720, 0, 0, 1280,  720, 25},
        {"4K -> 2560x1440 (1440p T26)",   3840, 2160,    0, 0, 3840, 2160, 2560, 1440, 0, 0, 2560, 1440, 20},
        {"4K -> 854x480   (480p 18-tap)", 3840, 2160,    0, 0, 3840, 2160,  854,  480, 0, 0,  854,  480, 25},
        {"1080p -> 720x1280 (9:16 pad)",  1920, 1080,    0, 0, 1920, 1080,  720, 1280, 0, 436, 720, 406, 40},
    };

    std::vector<uint8_t> src4k, src1080;
    fill_synthetic_i420(src4k, 3840, 2160);
    fill_synthetic_i420(src1080, 1920, 1080);

    printf("    Full-resolution single-thread CPU benchmarks (%s):\n",
#if FFTURBO_HAS_NEON
           "ARM64 NEON"
#elif FFTURBO_HAS_AVX2
           "x86_64 AVX2"
#else
           "Portable Scalar"
#endif
    );

    for (const auto& bc : bcases) {
        const std::vector<uint8_t>& src = (bc.sw == 3840) ? src4k : src1080;
        const size_t sy_bytes = (size_t)bc.sw * bc.sh;
        const size_t suv_bytes = (size_t)(bc.sw / 2) * (bc.sh / 2);
        const uint8_t* sY = src.data();
        const uint8_t* sU = sY + sy_bytes;
        const uint8_t* sV = sU + suv_bytes;

        const size_t out_bytes = (size_t)bc.dw * bc.dh + 2 * (size_t)(bc.dw / 2) * (bc.dh / 2);
        std::vector<uint8_t> out_pq(out_bytes), out_sc(out_bytes);

        pq::BicubicScalerI420 scaler;
        scaler.configure(bc.sw, bc.sh, bc.cx, bc.cy, bc.cw, bc.ch, bc.dw, bc.dh, bc.px, bc.py, bc.pw, bc.ph, false);

        // Verify SIMD == scalar bit-exact on full 4K frame
        scaler.scale(sY, bc.sw, sU, bc.sw / 2, sV, bc.sw / 2, out_sc.data(), true);
        scaler.scale(sY, bc.sw, sU, bc.sw / 2, sV, bc.sw / 2, out_pq.data(), false);
        DiffStats full_simd = compare_buf(out_pq.data(), out_sc.data(), out_bytes);
        CHECK(full_simd.max_err == 0, "%s: full-res SIMD == scalar bit-exact", bc.name);

        // Warmup + timed run for PqBicubicScaler
        scaler.scale(sY, bc.sw, sU, bc.sw / 2, sV, bc.sw / 2, out_pq.data());
        double t0 = now_ms();
        for (int i = 0; i < bc.iters; i++)
            scaler.scale(sY, bc.sw, sU, bc.sw / 2, sV, bc.sw / 2, out_pq.data());
        double pq_ms = (now_ms() - t0) / bc.iters;
        double pq_fps = 1000.0 / pq_ms;

#ifdef HAVE_SWSCALE
        std::vector<uint8_t> out_sws(out_bytes);
        if (bc.pw != bc.dw || bc.ph != bc.dh) {
            std::memset(out_sws.data(), 16, (size_t)bc.dw * bc.dh);
            std::memset(out_sws.data() + (size_t)bc.dw * bc.dh, 128, 2 * (size_t)(bc.dw / 2) * (bc.dh / 2));
        }
        SwsContext* sws = sws_getContext(bc.cw, bc.ch, AV_PIX_FMT_YUV420P,
                                         bc.pw, bc.ph, AV_PIX_FMT_YUV420P,
                                         SWS_BICUBIC, nullptr, nullptr, nullptr);
        const uint8_t* srcData[4] = {
            sY + (size_t)bc.cy * bc.sw + bc.cx,
            sU + (size_t)(bc.cy / 2) * (bc.sw / 2) + (bc.cx / 2),
            sV + (size_t)(bc.cy / 2) * (bc.sw / 2) + (bc.cx / 2),
            nullptr
        };
        int srcStride[4] = { bc.sw, bc.sw / 2, bc.sw / 2, 0 };
        const int hw = bc.dw / 2;
        const size_t dy_bytes = (size_t)bc.dw * bc.dh;
        const size_t duv_bytes = (size_t)hw * (bc.dh / 2);
        uint8_t* dstData[4] = {
            out_sws.data() + (size_t)bc.py * bc.dw + bc.px,
            out_sws.data() + dy_bytes + (size_t)(bc.py / 2) * hw + (bc.px / 2),
            out_sws.data() + dy_bytes + duv_bytes + (size_t)(bc.py / 2) * hw + (bc.px / 2),
            nullptr
        };
        int dstStride[4] = { bc.dw, hw, hw, 0 };

        sws_scale(sws, srcData, srcStride, 0, bc.ch, dstData, dstStride);
        double ts0 = now_ms();
        for (int i = 0; i < bc.iters; i++)
            sws_scale(sws, srcData, srcStride, 0, bc.ch, dstData, dstStride);
        double sws_ms = (now_ms() - ts0) / bc.iters;
        double sws_fps = 1000.0 / sws_ms;
        sws_freeContext(sws);

        DiffStats y_diff  = compare_buf(out_pq.data(), out_sws.data(), dy_bytes);
        DiffStats uv_diff = compare_buf(out_pq.data() + dy_bytes, out_sws.data() + dy_bytes, 2 * duv_bytes);
        printf("      %-30s | Q14: %5.2f ms (%6.1f fps) | swscale: %5.2f ms (%6.1f fps) | %.2fx | Y vs sws: max=%d MAE=%.3f PSNR=%.2fdB | UV PSNR=%.2fdB\n",
               bc.name, pq_ms, pq_fps, sws_ms, sws_fps, sws_ms / pq_ms,
               y_diff.max_err, y_diff.mae, y_diff.psnr, uv_diff.psnr);
        CHECK(y_diff.psnr >= 45.0 && uv_diff.psnr >= 45.0, "%s: high PSNR vs libswscale SWS_BICUBIC", bc.name);
#else
        printf("      %-30s | Q14: %5.2f ms (%6.1f fps) | SIMD==scalar: 0 diff\n",
               bc.name, pq_ms, pq_fps);
#endif
    }
}

int main() {
    test_fps_grid_partition();
    test_exact_parsing();
    test_audio_pq_and_q15_fade();
    test_chroma_2x2_rounding();
    test_scaler_accuracy_and_benchmark();

    printf("\n=== test_pq_kernels: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
