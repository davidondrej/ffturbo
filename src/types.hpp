#pragma once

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
#include <vector>

namespace ffturbo {

inline double now_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

enum class FitMode    { Contain, Crop, Pad };
enum class OutCodec   { H264, HEVC };
enum class EngineMode { Turbo, X264, VT };
enum class AudioMode  { Copy, AAC, None };

struct Config {
    std::string in_path, out_path, scale_spec, preset = "ultrafast";
    FitMode fit = FitMode::Contain;
    OutCodec codec = OutCodec::H264;
    EngineMode mode = EngineMode::Turbo;
    AudioMode audio = AudioMode::Copy;
    int crf = 21;
    bool crf_set = false;
    int64_t bitrate_bps = 0;
    double target_fps = 0.0;
    int dec_workers = 0, dec_threads = 0, enc_workers = 0, vt_encoders = -1;
    bool overwrite = false, quiet = false, stats = false, show_help = false;
};

struct VideoInfo {
    int width = 0, height = 0;
    AVCodecID codec_id = AV_CODEC_ID_NONE;
    AVRational time_base{1, 30000}, fps{30, 1};
    int64_t frame_dur_ticks = 1000, first_pts = 0;
    int color_primaries = AVCOL_PRI_UNSPECIFIED, color_trc = AVCOL_TRC_UNSPECIFIED;
    int color_space = AVCOL_SPC_UNSPECIFIED, color_range = AVCOL_RANGE_MPEG;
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

struct Gop { size_t index = 0, start_idx = 0, end_idx = 0, frame_offset = 0; int64_t start_pts = 0, end_pts = 0; };

struct ScaledFrame {
    void* mtl_buf = nullptr;
    void* nv12_pb = nullptr;
    uint8_t* base = nullptr;
    int64_t pts = 0;
    bool passthrough_pb = false;
};

struct ScaledGop {
    size_t gop_index = 0, frame_offset = 0;
    bool is_nv12 = false;
    std::shared_ptr<std::vector<uint8_t>> heap_arena;
    std::vector<ScaledFrame> frames;
};

struct EncodedPacket { std::vector<uint8_t> data; int64_t pts = 0, dts = 0, duration = 0; int flags = 0; };
struct EncodedGop    { std::vector<EncodedPacket> pkts; std::vector<uint8_t> extradata; bool from_vt = false; };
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
    MetalScaler& metal;

    std::atomic<size_t> decode_next{0};
    std::atomic<int> hw_gops_decoded{0}, cpu_gops_decoded{0}, vt_gops_encoded{0}, x264_gops_encoded{0};
    std::atomic<int> inflight_metal{0}, active_decoders{0};
    std::atomic<bool> hw_dec_finished{false}, all_decode_done{false};

    std::mutex q_mtx, hdr_mtx, arena_mtx;
    std::condition_variable q_cv;
    std::deque<ScaledGop> cpu_eq, vt_eq;
    std::vector<EncodedGop> encoded_gops;
    AvccParts shared_x264_parts;
    std::vector<std::shared_ptr<std::vector<uint8_t>>> free_arenas;

    double t_proc0 = 0;
    std::atomic<double> t_hw_end{0}, t_dec_end{0};

    Pipeline(const Config& c, const DemuxedMedia& m, const Geometry& g, MetalScaler& ms)
        : cfg(c), media(m), geom(g), metal(ms), encoded_gops(m.gops.size()) {}

    size_t max_queue_gops() const {
        size_t gop_bytes = std::max<size_t>(1, std::min<size_t>(media.vinfo.max_gop_frames, 90) * geom.frame_bytes());
        return std::clamp<size_t>((1024ULL << 20) / gop_bytes, 6, 32);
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
bool resolve_geometry(const Config& cfg, const VideoInfo& vi, Geometry& g, std::string& err);
void auto_tune(Config& cfg, const VideoInfo& vi, const Geometry& g);

bool demux_input(const Config& cfg, DemuxedMedia& m, std::string& err);
bool mux_output(const Config& cfg, const DemuxedMedia& m, const Geometry& g,
                const std::vector<EncodedGop>& encoded_gops, const AvccParts& x264_parts,
                int64_t& total_vframes, std::string& err);

void run_hw_decoder(Pipeline& p);
void run_cpu_decoder(Pipeline& p);
void run_vt_encoder(Pipeline& p);
void run_x264_encoder(Pipeline& p, bool dual_sps);
AvccParts parse_avcc(const std::vector<uint8_t>& d);
std::vector<uint8_t> build_avcc_box(const AvccParts& a, const AvccParts& b);

} // namespace ffturbo
