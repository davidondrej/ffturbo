#pragma once

#include "pq_math.hpp"

extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/rational.h>
}

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace ffturbo {

inline constexpr const char* FFTURBO_VERSION = "0.2.0";

inline double now_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

enum class FitMode    { Contain, Crop, Pad };
enum class OutCodec   { H264, HEVC };
enum class EngineMode { Turbo, X264, VT };
enum class AudioMode  { Copy, AAC, None };
enum class GopAction  { Drop, Copy, Reencode };

struct TimeRange { int64_t start_us = 0, end_us = -1; }; // end_us < 0 means end-of-file

struct KeepRange {
    int64_t start_us = 0, end_us = 0;   // relative to video start (first_pts)
    int64_t out_offset_us = 0;          // cumulative output timeline offset
};

struct Config {
    std::string in_path, out_path, scale_spec, preset = "ultrafast";
    FitMode fit = FitMode::Contain;
    OutCodec codec = OutCodec::H264;
    EngineMode mode = EngineMode::Turbo;
    AudioMode audio = AudioMode::Copy;
    int crf = 21;
    bool crf_set = false, codec_set = false, mode_set = false, preset_set = false, audio_set = false;
    int64_t bitrate_bps = 0;
    pq::Rat64 target_fps{0, 1};
    int64_t trim_start_us = 0, trim_end_us = -1;
    std::vector<TimeRange> cuts;
    bool fast_cut = false;
    int dec_workers = 0, dec_threads = 0, enc_workers = 0, vt_encoders = -1;
    bool overwrite = false, quiet = false, stats = false, show_help = false;
    bool probe = false, dry_run = false, json = false, show_version = false;

    bool has_target_fps() const { return target_fps.num > 0; }
    bool has_edits() const { return trim_start_us > 0 || trim_end_us >= 0 || !cuts.empty(); }
    bool wants_reencode() const {
        return !scale_spec.empty() || crf_set || bitrate_bps > 0 || has_target_fps() || codec_set || mode_set || preset_set;
    }
};

struct VideoInfo {
    int width = 0, height = 0;
    AVCodecID codec_id = AV_CODEC_ID_NONE;
    AVRational time_base{1, 30000}, fps{30, 1};
    int64_t frame_dur_ticks = 1000, first_pts = 0, duration_us = 0;
    int color_primaries = AVCOL_PRI_UNSPECIFIED, color_trc = AVCOL_TRC_UNSPECIFIED;
    int color_space = AVCOL_SPC_UNSPECIFIED, color_range = AVCOL_RANGE_MPEG;
    int bit_depth = 8, rotation_deg = 0;
    int64_t bitrate_bps = 0, total_frames = 0;
    bool smart_cut_ready = false;
    size_t max_gop_frames = 60;
    bool has_display_matrix = false;
    uint8_t display_matrix[36]{};
};

struct Geometry {
    int src_w = 0, src_h = 0, dst_w = 0, dst_h = 0;
    int crop_x = 0, crop_y = 0, crop_w = 0, crop_h = 0;
    int pad_x = 0, pad_y = 0, pad_w = 0, pad_h = 0;
    bool passthrough = false, exact_2x = false, explicit_aspect = false;

    size_t y_bytes()     const { return (size_t)dst_w * (size_t)dst_h; }
    size_t uv_bytes()    const { return (size_t)(dst_w / 2) * (size_t)(dst_h / 2); }
    size_t frame_bytes() const { return y_bytes() + uv_bytes() * 2; }
};

struct Gop {
    size_t index = 0, start_idx = 0, end_idx = 0, frame_offset = 0;
    int64_t start_pts = 0, end_pts = 0;
    int64_t start_us = 0, end_us = 0;
    GopAction action = GopAction::Reencode;
    int copy_seg = -1;
    bool closed_gop = true;
    int64_t shown = 0; // frames a player would show
};

struct Timeline {
    std::vector<KeepRange> keep;
    bool active = false;
    bool smart_passthrough = false;
    bool stream_copy_only = false;
    int x264_sps_id = 0;
    std::vector<size_t> decode_gops; // GOP indices needing decode + re-encode

    // Returns kept segment index (>= 0) and output microsecond timestamp, or -1 if dropped
    int map_us(int64_t rel_us, int64_t& out_us) const {
        if (!active) { out_us = rel_us; return 0; }
        for (size_t i = 0; i < keep.size(); i++) {
            if (rel_us >= keep[i].start_us && rel_us < keep[i].end_us) {
                out_us = keep[i].out_offset_us + (rel_us - keep[i].start_us);
                return (int)i;
            }
        }
        return -1;
    }
};

struct ScaledFrame {
    void* mtl_buf = nullptr;
    void* nv12_pb = nullptr;
    uint8_t* base = nullptr;
    int64_t pts = 0;
    bool passthrough_pb = false;
    bool force_key = false;
};

struct ScaledGop {
    size_t gop_index = 0, frame_offset = 0;
    bool is_nv12 = false;
    std::shared_ptr<std::vector<uint8_t>> heap_arena;
    std::vector<ScaledFrame> frames;
};

struct EncodedPacket { std::vector<uint8_t> data; int64_t pts = 0, dts = 0, duration = 0; int flags = 0; };
struct EncodedGop    { std::vector<EncodedPacket> pkts; std::vector<uint8_t> extradata; bool from_vt = false; bool copied = false; };
struct EncodedAudio  { int in_stream = -1; AVRational time_base{1, 48000}; AVCodecParameters* par = nullptr; std::vector<EncodedPacket> pkts; ~EncodedAudio() { if (par) avcodec_parameters_free(&par); } };
struct AvccParts     { uint8_t profile = 0x64, compat = 0x00, level = 0x28; std::vector<std::vector<uint8_t>> sps, pps; };

struct DemuxedMedia {
    AVFormatContext* in_fmt = nullptr;
    int vidx = -1;
    std::vector<int> aidxs;
    std::vector<AVPacket*> vpkts, apkts;
    std::vector<Gop> gops;
    VideoInfo vinfo;
    ~DemuxedMedia();
};

class MetalScaler;

struct Pipeline {
    const Config& cfg;
    const DemuxedMedia& media;
    const Geometry& geom;
    const Timeline& tl;
    MetalScaler& metal;

    std::atomic<int> hw_gops_decoded{0}, cpu_gops_decoded{0}, vt_gops_encoded{0}, x264_gops_encoded{0};
    std::atomic<int64_t> frames_due{0}; // video frames the output must contain: starts as source frames, decoders adjust for cuts and --fps

    std::mutex q_mtx, hdr_mtx, arena_mtx;
    std::condition_variable q_cv;
    // Guarded by q_mtx, changed through update()
    std::deque<ScaledGop> cpu_eq, vt_eq;
    size_t decode_next = 0;
    int64_t live_gops = 0, max_live_gops = 1; // claimed by a decoder, not yet encoded
    bool decode_done = false;

    std::vector<EncodedGop> encoded_gops;
    AvccParts shared_x264_parts;
    std::vector<std::shared_ptr<std::vector<uint8_t>>> free_arenas;

    double t_proc0 = 0;
    std::atomic<double> t_hw_end{0}, t_dec_end{0};

    Pipeline(const Config& c, const DemuxedMedia& m, const Geometry& g, const Timeline& t, MetalScaler& ms)
        : cfg(c), media(m), geom(g), tl(t), metal(ms), encoded_gops(m.gops.size()) {
        // Hold enough decoded GOPs to keep every worker busy, within 1/4 of RAM
        int64_t gop_bytes = (int64_t)m.vinfo.max_gop_frames * std::max(g.src_w * g.src_h, g.dst_w * g.dst_h) * 3 / 2;
        int64_t ram = (int64_t)sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGESIZE);
        max_live_gops = std::clamp<int64_t>(ram / 4 / gop_bytes, 1, c.dec_workers + c.enc_workers + c.vt_encoders + 6);
    }

    // Changes queue state under the lock, so a worker about to sleep can never miss the wake-up
    template <typename Fn> void update(Fn change) {
        { std::lock_guard<std::mutex> lk(q_mtx); change(); }
        q_cv.notify_all();
    }
    // Decoders: next index into tl.decode_gops once memory allows, or false when all are taken
    bool claim_gop(size_t& wi) {
        std::unique_lock<std::mutex> lk(q_mtx);
        q_cv.wait(lk, [&]() { return live_gops < max_live_gops; });
        if (decode_next >= tl.decode_gops.size()) return false;
        wi = decode_next++; live_gops++;
        return true;
    }
    // Encoders: next decoded GOP, or false once decoding is done and q is empty
    bool pop_gop(std::deque<ScaledGop>& q, ScaledGop& sg) {
        std::unique_lock<std::mutex> lk(q_mtx);
        q_cv.wait(lk, [&]() { return !q.empty() || decode_done; });
        if (q.empty()) return false;
        sg = std::move(q.front()); q.pop_front();
        return true;
    }

    std::shared_ptr<std::vector<uint8_t>> acquire_arena(size_t n_frames) {
        size_t need = n_frames * geom.frame_bytes();
        std::lock_guard<std::mutex> lk(arena_mtx);
        if (!free_arenas.empty()) {
            auto a = std::move(free_arenas.back()); free_arenas.pop_back();
            if (a->size() < need) a->resize(need);
            return a;
        }
        return std::make_shared<std::vector<uint8_t>>(std::max(need, (size_t)64 * geom.frame_bytes()));
    }
    void release_arena(std::shared_ptr<std::vector<uint8_t>>&& a) {
        if (!a) return;
        std::lock_guard<std::mutex> lk(arena_mtx);
        free_arenas.push_back(std::move(a));
    }
};

bool parse_cli(int argc, char** argv, Config& cfg, std::string& err);
void print_usage(FILE* out);
[[noreturn]] void die(const Config& cfg, const std::string& msg, bool hint = false);
std::string json_escape(const std::string& s);
void print_probe(const Config& cfg, const DemuxedMedia& m, int64_t file_bytes);
void print_dry_run(const Config& cfg, const DemuxedMedia& m, const Geometry& g, const Timeline& tl, bool dual_sps, bool out_exists);
void print_result(const Config& cfg, const DemuxedMedia& m, const Geometry& g, const Timeline& tl,
                  const Pipeline& p, bool dual_sps, int64_t in_bytes, int64_t out_bytes,
                  int64_t total_vframes, double t_startup, double t_proc, double t_vt_end, double t_mux, double t_total);
bool resolve_geometry(const Config& cfg, const VideoInfo& vi, Geometry& g, std::string& err);
bool build_timeline(Config& cfg, DemuxedMedia& m, Timeline& tl, std::string& err);
void auto_tune(Config& cfg, const VideoInfo& vi, const Geometry& g, const Timeline& tl);

bool demux_input(const Config& cfg, DemuxedMedia& m, std::string& err, bool metadata_only = false);
void populate_copied_gops(const DemuxedMedia& m, const Timeline& tl, std::vector<EncodedGop>& encoded_gops);
std::vector<std::unique_ptr<EncodedAudio>> transcode_audio_tracks(const Config& cfg, const DemuxedMedia& m, const Timeline& tl);
bool mux_output(const Config& cfg, const DemuxedMedia& m, const Geometry& g, const Timeline& tl,
                const std::vector<EncodedGop>& encoded_gops, const AvccParts& x264_parts,
                const std::vector<std::unique_ptr<EncodedAudio>>& encoded_audio,
                int64_t& total_vframes, std::string& err);

void run_hw_decoder(Pipeline& p);
void run_cpu_decoder(Pipeline& p);
void run_vt_encoder(Pipeline& p);
void run_x264_encoder(Pipeline& p, int sps_id);
AvccParts parse_avcc(const std::vector<uint8_t>& d);
std::vector<uint8_t> build_avcc_box(const AvccParts& a, const AvccParts& b);
int pick_unused_h264_sps_id(const uint8_t* avcc_data, size_t avcc_size);

} // namespace ffturbo
