#include "types.hpp"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sys/sysctl.h>
#include <unistd.h>

namespace ffturbo {

static int even_clamp(int v) { return std::max(2, (v + 1) & ~1); }

static bool parse_bitrate(const std::string& s, int64_t& out) {
    char* end = nullptr;
    double val = std::strtod(s.c_str(), &end);
    if (s.empty() || end == s.c_str() || val <= 0) return false;
    double mult = 1.0;
    if (*end) {
        char u = (char)std::tolower((unsigned char)*end);
        mult = (u == 'k') ? 1e3 : (u == 'm') ? 1e6 : (u == 'g') ? 1e9 : 0.0;
        if (mult == 0.0 || (end[1] && std::tolower((unsigned char)end[1]) != 'b')) return false;
    }
    out = (int64_t)std::llround(val * mult);
    return out > 0;
}

static bool parse_time_sec(const std::string& s, double& out, bool allow_end = false) {
    if (s.empty()) return false;
    if (allow_end && (s == "end" || s == "END")) { out = -1.0; return true; }
    double parts[3]{}; int n = 0;
    size_t pos = 0;
    while (pos <= s.size() && n < 3) {
        size_t c = s.find(':', pos);
        std::string tok = (c == std::string::npos) ? s.substr(pos) : s.substr(pos, c - pos);
        char* end = nullptr;
        double v = std::strtod(tok.c_str(), &end);
        if (tok.empty() || end != tok.c_str() + tok.size() || v < 0.0) return false;
        parts[n++] = v;
        if (c == std::string::npos) break;
        pos = c + 1;
    }
    if (n == 1) out = parts[0];
    else if (n == 2) out = parts[0] * 60.0 + parts[1];
    else if (n == 3) out = parts[0] * 3600.0 + parts[1] * 60.0 + parts[2];
    else return false;
    return true;
}

static bool parse_range(const std::string& s, TimeRange& r, bool allow_end = true) {
    size_t dash = s.find('-');
    if (dash == std::string::npos) return false;
    if (!parse_time_sec(s.substr(0, dash), r.start_s, false)) return false;
    if (!parse_time_sec(s.substr(dash + 1), r.end_s, allow_end)) return false;
    return r.end_s < 0.0 || r.end_s > r.start_s;
}

void print_usage(FILE* out) {
    fprintf(out,
        "ffturbo — Apple Silicon video engine\n\n"
        "Usage: ffturbo <input> [options]\n"
        "       ffturbo probe <input> [--json]\n\n"
        "Options:\n"
        "  -o, --output <path>        Output MP4 path (default: <input>.ffturbo.mp4)\n"
        "  --scale <spec>             4k, 1440p, 1080p, 720p, 480p, WxH, W:-2, -2:H\n"
        "  --fit <mode>               Aspect fit for WxH: contain (default), crop, pad\n"
        "  --trim <start-end>         Keep only [start, end) (e.g. 0:02.5-5:20, 2-end)\n"
        "  --start <t> / --end <t>    Trim start or end timestamp (SS.ms, MM:SS, HH:MM:SS)\n"
        "  --cut <a-b,c-d>            Remove middle range(s) (repeatable)\n"
        "  --fast-cut                 Keyframe-aligned instant lossless stream copy\n"
        "  --crf <0-51>               Quality factor (default: 21 h264, 23 hevc)\n"
        "  --bitrate <rate>           Target bitrate (e.g. 8M, 4500k; overrides --crf)\n"
        "  --codec <h264|hevc>        Output codec (default: h264)\n"
        "  --mode <turbo|vt|x264>     Engine: turbo (4-pool), vt (HW), x264 (CPU)\n"
        "  --preset <name>            x264 preset: ultrafast, superfast, veryfast, fast, medium\n"
        "  --fps <rate>               Target frame rate (e.g. 30, 60, 23.976)\n"
        "  --audio <copy|aac|none>    Audio handling (default: copy, or aac when cutting)\n"
        "  --dry-run                  Print resolved execution plan without encoding\n"
        "  --json                     Emit machine-readable JSON output\n"
        "  -y, --overwrite            Overwrite existing output file\n"
        "  --stats | -q | -V | -h     Pool timing | quiet | version | help\n"
        "  --dec-workers/--dec-threads/--enc-workers/--vt-encoders <n>\n");
}

// The only error exit. Safe from any thread: the first caller wins
void die(const Config& cfg, const std::string& msg, bool hint) {
    static std::mutex once; once.lock();
    if (cfg.json) printf("{\"ok\":false,\"error\":\"%s\"}\n", json_escape(msg).c_str());
    else fprintf(stderr, "Error: %s%s\n", msg.c_str(), hint ? "\nRun `ffturbo --help` for usage." : "");
    fflush(stdout);
    _exit(1);
}

bool parse_cli(int argc, char** argv, Config& cfg, std::string& err) {
    if (argc < 2) { cfg.show_help = true; return true; }
    for (int i = 1; i < argc; i++) if (std::string(argv[i]) == "--json") cfg.json = true;
    auto get_val = [&](int& i, const std::string& a, std::string& v) {
        auto eq = a.find('=');
        if (eq != std::string::npos) { v = a.substr(eq + 1); return true; }
        if (i + 1 >= argc) { err = "Missing value for " + a; return false; }
        v = argv[++i];
        return true;
    };

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i], k = a.substr(0, a.find('=')), v;
        if (a == "-h" || a == "--help") { cfg.show_help = true; continue; }
        if (a == "-V" || a == "--version") { cfg.show_version = true; continue; }
        if (a == "-y" || a == "--overwrite") { cfg.overwrite = true; continue; }
        if (a == "-q" || a == "--quiet") { cfg.quiet = true; continue; }
        if (a == "--stats") { cfg.stats = true; continue; }
        if (a == "--fast-cut") { cfg.fast_cut = true; continue; }
        if (a == "--dry-run") { cfg.dry_run = true; continue; }
        if (a == "--json") { cfg.json = true; continue; }
        if (!cfg.probe && cfg.in_path.empty() && a == "probe" && access(a.c_str(), F_OK) != 0) { cfg.probe = true; continue; }

        if (k == "-o" || k == "--output") { if (!get_val(i, a, cfg.out_path)) return false; }
        else if (k == "--scale" || k == "-s") { if (!get_val(i, a, cfg.scale_spec)) return false; }
        else if (k == "--trim") {
            TimeRange r;
            if (!get_val(i, a, v) || !parse_range(v, r, true)) { err = "Invalid --trim: " + v; return false; }
            cfg.trim_start_s = r.start_s; cfg.trim_end_s = r.end_s;
        } else if (k == "--start" || k == "-ss") {
            if (!get_val(i, a, v) || !parse_time_sec(v, cfg.trim_start_s, false)) { err = "Invalid --start: " + v; return false; }
        } else if (k == "--end" || k == "-to") {
            if (!get_val(i, a, v) || !parse_time_sec(v, cfg.trim_end_s, true)) { err = "Invalid --end: " + v; return false; }
        } else if (k == "--cut") {
            if (!get_val(i, a, v)) return false;
            size_t pos = 0;
            while (pos <= v.size()) {
                size_t comma = v.find(',', pos);
                std::string seg = (comma == std::string::npos) ? v.substr(pos) : v.substr(pos, comma - pos);
                TimeRange r;
                if (!parse_range(seg, r, true)) { err = "Invalid --cut range: " + seg; return false; }
                cfg.cuts.push_back(r);
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        } else if (k == "--fit") {
            if (!get_val(i, a, v)) return false;
            if (v == "contain") cfg.fit = FitMode::Contain;
            else if (v == "crop") cfg.fit = FitMode::Crop;
            else if (v == "pad") cfg.fit = FitMode::Pad;
            else { err = "Invalid --fit: " + v; return false; }
        } else if (k == "--crf") {
            if (!get_val(i, a, v)) return false;
            cfg.crf = std::atoi(v.c_str()); cfg.crf_set = true;
            if (cfg.crf < 0 || cfg.crf > 51) { err = "--crf must be 0..51"; return false; }
        } else if (k == "--bitrate" || k == "-b") {
            if (!get_val(i, a, v) || !parse_bitrate(v, cfg.bitrate_bps)) { err = "Invalid --bitrate: " + v; return false; }
        } else if (k == "--codec" || k == "-c") {
            if (!get_val(i, a, v)) return false;
            cfg.codec_set = true;
            if (v == "h264" || v == "avc") cfg.codec = OutCodec::H264;
            else if (v == "hevc" || v == "h265") cfg.codec = OutCodec::HEVC;
            else { err = "Invalid --codec: " + v; return false; }
        } else if (k == "--mode") {
            if (!get_val(i, a, v)) return false;
            cfg.mode_set = true;
            if (v == "turbo") cfg.mode = EngineMode::Turbo;
            else if (v == "vt") cfg.mode = EngineMode::VT;
            else if (v == "x264") cfg.mode = EngineMode::X264;
            else { err = "Invalid --mode: " + v; return false; }
        } else if (k == "--preset") {
            if (!get_val(i, a, v)) return false;
            if (v != "ultrafast" && v != "superfast" && v != "veryfast" && v != "fast" && v != "medium") { err = "Invalid --preset: " + v; return false; }
            cfg.preset = v; cfg.preset_set = true;
        } else if (k == "--fps") {
            if (!get_val(i, a, v)) return false;
            cfg.target_fps = std::atof(v.c_str());
            if (cfg.target_fps <= 0.0 || cfg.target_fps > 240.0) { err = "Invalid --fps: " + v; return false; }
        } else if (k == "--audio") {
            if (!get_val(i, a, v)) return false;
            cfg.audio_set = true;
            if (v == "copy") cfg.audio = AudioMode::Copy;
            else if (v == "aac") cfg.audio = AudioMode::AAC;
            else if (v == "none") cfg.audio = AudioMode::None;
            else { err = "Invalid --audio: " + v; return false; }
        } else if (k == "--dec-workers") { if (!get_val(i, a, v)) return false; cfg.dec_workers = std::max(0, std::atoi(v.c_str())); }
        else if (k == "--dec-threads") { if (!get_val(i, a, v)) return false; cfg.dec_threads = std::max(0, std::atoi(v.c_str())); }
        else if (k == "--enc-workers") { if (!get_val(i, a, v)) return false; cfg.enc_workers = std::max(0, std::atoi(v.c_str())); }
        else if (k == "--vt-encoders") { if (!get_val(i, a, v)) return false; cfg.vt_encoders = std::max(0, std::atoi(v.c_str())); }
        else if (!a.empty() && a[0] == '-') { err = "Unknown option: " + a; return false; }
        else if (cfg.in_path.empty()) cfg.in_path = a;
        else if (cfg.out_path.empty()) cfg.out_path = a;
        else { err = "Unexpected argument: " + a; return false; }
    }

    if (cfg.show_help || cfg.show_version) return true;
    if (cfg.in_path.empty()) { err = "Missing input file"; return false; }
    if (cfg.probe) return true;
    if (cfg.fast_cut && cfg.wants_reencode()) { err = "--fast-cut cannot be combined with re-encoding options (--scale, --crf, --bitrate, --fps, --codec)"; return false; }
    if (cfg.codec == OutCodec::HEVC) {
        if (cfg.mode == EngineMode::X264) { err = "--codec hevc requires VideoToolbox (incompatible with --mode x264)"; return false; }
        cfg.mode = EngineMode::VT;
        if (!cfg.crf_set) cfg.crf = 23;
    }
    if (cfg.has_edits() && !cfg.fast_cut && !cfg.audio_set) cfg.audio = AudioMode::AAC;
    if (cfg.out_path.empty()) {
        size_t sl = cfg.in_path.find_last_of('/'), dot = cfg.in_path.find_last_of('.');
        std::string stem = (dot != std::string::npos && (sl == std::string::npos || dot > sl)) ? cfg.in_path.substr(0, dot) : cfg.in_path;
        std::string tag = cfg.scale_spec.empty() ? (cfg.has_edits() ? "cut" : "ffturbo") : cfg.scale_spec;
        for (char& c : tag) if (c == ':' || c == '/') c = 'x';
        cfg.out_path = stem + "." + tag + ".mp4";
    }
    return true;
}

bool resolve_geometry(const Config& cfg, const VideoInfo& vi, Geometry& g, std::string& err) {
    g.src_w = vi.width; g.src_h = vi.height;
    g.crop_w = g.src_w; g.crop_h = g.src_h;

    if (cfg.scale_spec.empty()) {
        g.dst_w = even_clamp(g.src_w); g.dst_h = even_clamp(g.src_h);
    } else {
        std::string s = cfg.scale_spec;
        for (char& c : s) c = (char)std::tolower((unsigned char)c);
        int req_w = 0, req_h = 0, short_edge = 0;

        if (s == "4k") short_edge = 2160;
        else if (s.size() > 1 && s.back() == 'p' && std::isdigit((unsigned char)s[0])) short_edge = std::atoi(s.c_str());
        else {
            size_t sep = s.find_first_of("x:");
            if (sep == std::string::npos) { err = "Invalid --scale: " + cfg.scale_spec; return false; }
            req_w = std::atoi(s.substr(0, sep).c_str());
            req_h = std::atoi(s.substr(sep + 1).c_str());
            if (req_w <= 0 && req_h <= 0) { err = "Invalid --scale: " + cfg.scale_spec; return false; }
        }

        if (short_edge > 0) {
            double sc = (double)short_edge / std::min(g.src_w, g.src_h);
            g.dst_w = even_clamp((int)std::llround(g.src_w * sc));
            g.dst_h = even_clamp((int)std::llround(g.src_h * sc));
        } else if (req_w > 0 && req_h <= 0) {
            g.dst_w = even_clamp(req_w);
            g.dst_h = even_clamp((int)std::llround((double)g.src_h * g.dst_w / g.src_w));
        } else if (req_h > 0 && req_w <= 0) {
            g.dst_h = even_clamp(req_h);
            g.dst_w = even_clamp((int)std::llround((double)g.src_w * g.dst_h / g.src_h));
        } else {
            g.explicit_aspect = true;
            int bw = even_clamp(req_w), bh = even_clamp(req_h);
            double sc = std::min((double)bw / g.src_w, (double)bh / g.src_h);
            if (cfg.fit == FitMode::Contain) {
                g.dst_w = even_clamp((int)std::llround(g.src_w * sc));
                g.dst_h = even_clamp((int)std::llround(g.src_h * sc));
            } else if (cfg.fit == FitMode::Crop) {
                g.dst_w = bw; g.dst_h = bh;
                double sar = (double)g.src_w / g.src_h, dar = (double)bw / bh;
                if (sar > dar) { g.crop_w = std::clamp(even_clamp((int)std::llround(g.src_h * dar)), 2, g.src_w); g.crop_x = ((g.src_w - g.crop_w) / 2) & ~1; }
                else           { g.crop_h = std::clamp(even_clamp((int)std::llround(g.src_w / dar)), 2, g.src_h); g.crop_y = ((g.src_h - g.crop_h) / 2) & ~1; }
            } else {
                g.dst_w = bw; g.dst_h = bh;
                g.pad_w = std::min(bw, even_clamp((int)std::llround(g.src_w * sc)));
                g.pad_h = std::min(bh, even_clamp((int)std::llround(g.src_h * sc)));
                g.pad_x = ((bw - g.pad_w) / 2) & ~1; g.pad_y = ((bh - g.pad_h) / 2) & ~1;
            }
        }
    }

    if (g.pad_w == 0) { g.pad_w = g.dst_w; g.pad_h = g.dst_h; }
    bool clean = (g.crop_x == 0 && g.crop_y == 0 && g.crop_w == g.src_w && g.crop_h == g.src_h &&
                  g.pad_x == 0 && g.pad_y == 0 && g.pad_w == g.dst_w && g.pad_h == g.dst_h);
    g.passthrough = clean && (g.src_w == g.dst_w) && (g.src_h == g.dst_h);
    g.exact_2x    = clean && (g.src_w == g.dst_w * 2) && (g.src_h == g.dst_h * 2);
    return true;
}

bool build_timeline(Config& cfg, DemuxedMedia& m, Timeline& tl, std::string& err) {
    if (!cfg.has_edits() && !cfg.fast_cut) {
        tl.decode_gops.resize(m.gops.size());
        for (size_t i = 0; i < m.gops.size(); i++) tl.decode_gops[i] = i;
        return true;
    }

    tl.active = true;
    int64_t dur_us = m.vinfo.duration_us;
    int64_t t0 = std::clamp<int64_t>((int64_t)std::llround(cfg.trim_start_s * 1e6), 0, dur_us);
    int64_t t1 = (cfg.trim_end_s < 0.0) ? dur_us : std::clamp<int64_t>((int64_t)std::llround(cfg.trim_end_s * 1e6), 0, dur_us);
    if (t1 <= t0) { err = "Trim range is empty"; return false; }

    // --fast-cut copies whole GOPs: trims snap outward, but a cut off the keyframes would leave footage in
    const int64_t tol = cfg.fast_cut ? av_rescale_q(m.vinfo.frame_dur_ticks, m.vinfo.time_base, {1, 1000000}) / 2 : 0;
    std::vector<KeepRange> keep{{t0, t1, 0}};
    for (const auto& c : cfg.cuts) {
        int64_t cs = std::clamp<int64_t>((int64_t)std::llround(c.start_s * 1e6), 0, dur_us);
        int64_t ce = (c.end_s < 0.0) ? dur_us : std::clamp<int64_t>((int64_t)std::llround(c.end_s * 1e6), 0, dur_us);
        if (ce <= cs) continue;
        if (cfg.fast_cut) {
            int64_t lo = 0, hi = dur_us;
            for (const auto& g : m.gops) {
                if (g.start_us <= cs + tol) lo = g.start_us;
                else if (g.start_us >= ce - tol) { hi = g.start_us; break; }
            }
            if (cs - lo > tol || hi - ce > tol) {
                err = "--fast-cut only cuts on keyframes. Use --cut " + std::to_string(lo / 1e6) + "-" + std::to_string(hi / 1e6) + ", or drop --fast-cut for an exact cut";
                return false;
            }
        }
        std::vector<KeepRange> next;
        for (const auto& k : keep) {
            if (ce <= k.start_us || cs >= k.end_us) { next.push_back(k); continue; }
            if (cs > k.start_us) next.push_back({k.start_us, cs, 0});
            if (ce < k.end_us)   next.push_back({ce, k.end_us, 0});
        }
        keep.swap(next);
    }
    if (keep.empty()) { err = "All video was cut out"; return false; }

    // For --fast-cut, snap each keep range to GOP boundaries so 100% of kept GOPs stream-copy
    if (cfg.fast_cut) {
        std::vector<KeepRange> snapped;
        for (const auto& k : keep) {
            int64_t s = -1, e = -1;
            for (const auto& g : m.gops) {
                if (g.end_us <= k.start_us + tol || g.start_us >= k.end_us - tol) continue;
                if (s < 0) s = g.start_us;
                e = g.end_us;
            }
            if (s < 0) continue;
            if (!snapped.empty() && s <= snapped.back().end_us) snapped.back().end_us = std::max(snapped.back().end_us, e);
            else snapped.push_back({s, e, 0});
        }
        if (snapped.empty()) { err = "No keyframes inside keep range"; return false; }
        keep.swap(snapped);
    }

    int64_t offset = 0;
    for (auto& k : keep) { k.out_offset_us = offset; offset += (k.end_us - k.start_us); }
    tl.keep = std::move(keep);

    AVCodecParameters* vpar = m.in_fmt->streams[m.vidx]->codecpar;
    bool is_avc1 = m.vinfo.smart_cut_ready;
    tl.smart_passthrough = cfg.fast_cut || (!cfg.wants_reencode() && is_avc1);
    if (tl.smart_passthrough && is_avc1) {
        tl.x264_sps_id = pick_unused_h264_sps_id(vpar->extradata, (size_t)vpar->extradata_size);
    }

    size_t n_copy = 0, n_reenc = 0;
    for (auto& g : m.gops) {
        bool overlaps = false;
        int full_seg = -1;
        for (size_t si = 0; si < tl.keep.size(); si++) {
            const auto& k = tl.keep[si];
            if (g.end_us <= k.start_us + tol || g.start_us >= k.end_us - tol) continue;
            overlaps = true;
            if (g.start_us >= k.start_us - 500 && g.end_us <= k.end_us + 500) full_seg = (int)si;
        }
        if (!overlaps) { g.action = GopAction::Drop; continue; }

        if (tl.smart_passthrough && full_seg >= 0 && (cfg.fast_cut || g.closed_gop)) {
            g.action = GopAction::Copy;
            g.copy_seg = full_seg;
            n_copy++;
        } else {
            g.action = GopAction::Reencode;
            tl.decode_gops.push_back(g.index);
            n_reenc++;
        }
    }
    if (n_copy == 0 && n_reenc == 0) { err = "No video frames remain after cuts"; return false; }
    tl.stream_copy_only = (n_reenc == 0);
    return true;
}

void auto_tune(Config& cfg, const VideoInfo& vi, const Geometry& g, const Timeline& tl) {
    if (tl.stream_copy_only) { cfg.dec_workers = 0; cfg.enc_workers = 0; cfg.vt_encoders = 0; return; }
    auto sysint = [](const char* k, int fb) { int v = fb; size_t n = sizeof(v); return (sysctlbyname(k, &v, &n, nullptr, 0) == 0 && v > 0) ? v : fb; };
    int p_cores = sysint("hw.perflevel0.physicalcpu", sysint("hw.ncpu", 8));
    char brand[128]{}; size_t bn = sizeof(brand);
    sysctlbyname("machdep.cpu.brand_string", brand, &bn, nullptr, 0);
    std::string chip(brand);
    bool dual_media = (chip.find("Max") != std::string::npos || chip.find("Ultra") != std::string::npos || p_cores >= 10);

    // Smart H.264 passthrough only re-encodes boundary GOPs via x264 with a non-colliding SPS ID
    if (tl.smart_passthrough) {
        cfg.vt_encoders = 0;
        if (cfg.dec_threads <= 0) cfg.dec_threads = 2;
        int need = (int)tl.decode_gops.size();
        if (cfg.dec_workers <= 0) cfg.dec_workers = std::clamp(need, 1, std::max(2, (p_cores - 2) / 2));
        if (cfg.enc_workers <= 0) cfg.enc_workers = std::clamp(need, 1, std::max(2, (p_cores * 2) / 3));
        return;
    }

    if (cfg.dec_threads <= 0) cfg.dec_threads = 2;
    if (cfg.dec_workers <= 0) cfg.dec_workers = std::clamp((p_cores - 2) / 2, 2, 6);
    if (cfg.mode == EngineMode::VT) {
        cfg.enc_workers = 0;
        if (cfg.vt_encoders < 0) cfg.vt_encoders = dual_media ? 2 : 1;
        if (vi.width * vi.height <= 1920 * 1080 && g.passthrough) cfg.dec_workers = std::min(cfg.dec_workers, 2);
    } else if (cfg.mode == EngineMode::X264) {
        cfg.vt_encoders = 0;
        if (cfg.enc_workers <= 0) cfg.enc_workers = std::clamp((p_cores * 2) / 3, 2, 12);
    } else {
        if (cfg.vt_encoders < 0) cfg.vt_encoders = std::max(g.dst_w, g.dst_h) > 4096 ? 0 : (dual_media ? 2 : 1); // hardware H.264 stops at 4096 px
        if (cfg.enc_workers <= 0) cfg.enc_workers = std::clamp((p_cores * 2) / 3, 2, 12);
    }
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\b') out += "\\b";
        else if (c == '\f') out += "\\f";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) { char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf; }
        else out.push_back((char)c);
    }
    return out;
}

static const char* fit_name(FitMode f) { return f == FitMode::Crop ? "crop" : (f == FitMode::Pad ? "pad" : "contain"); }
static const char* audio_name(AudioMode a) { return a == AudioMode::AAC ? "aac" : (a == AudioMode::None ? "none" : "copy"); }
static const char* mode_name(const Config& cfg, const Timeline& tl, bool dual_sps) {
    if (tl.stream_copy_only) return "stream-copy";
    if (tl.smart_passthrough) return "smart-cut";
    return dual_sps ? "4-pool" : (cfg.vt_encoders > 0 ? "vt" : "x264");
}
static const char* scale_path_name(const Geometry& g) { return g.passthrough ? "passthrough" : (g.exact_2x ? "2x-fast" : "general"); }

void print_probe(const Config& cfg, const DemuxedMedia& m, int64_t file_bytes) {
    const auto& vi = m.vinfo;
    const char* vcodec = avcodec_get_name(vi.codec_id);
    const char* fmt = (m.in_fmt && m.in_fmt->iformat && m.in_fmt->iformat->name) ? m.in_fmt->iformat->name : "unknown";
    double fps = av_q2d(vi.fps), dur = vi.duration_us / 1e6;

    if (cfg.json) {
        printf("{\"ok\":true,\"file\":\"%s\",\"size_bytes\":%lld,\"format\":\"%s\",\"duration_sec\":%.3f,"
               "\"video\":{\"codec\":\"%s\",\"width\":%d,\"height\":%d,\"fps\":%.3f,\"frames\":%lld,"
               "\"gops\":%zu,\"max_gop_frames\":%zu,\"bit_depth\":%d,\"rotation\":%d,"
               "\"bitrate_bps\":%lld,\"smart_cut_ready\":%s},\"audio\":[",
               json_escape(cfg.in_path).c_str(), (long long)file_bytes, json_escape(fmt).c_str(), dur,
               json_escape(vcodec).c_str(), vi.width, vi.height, fps, (long long)vi.total_frames,
               m.gops.size(), vi.max_gop_frames, vi.bit_depth, vi.rotation_deg,
               (long long)vi.bitrate_bps, vi.smart_cut_ready ? "true" : "false");
        for (size_t i = 0; i < m.aidxs.size(); i++) {
            auto* par = m.in_fmt->streams[m.aidxs[i]]->codecpar;
            printf("%s{\"index\":%d,\"codec\":\"%s\",\"sample_rate\":%d,\"channels\":%d,\"bitrate_bps\":%lld}",
                   i ? "," : "", m.aidxs[i], json_escape(avcodec_get_name(par->codec_id)).c_str(),
                   par->sample_rate, par->ch_layout.nb_channels, (long long)par->bit_rate);
        }
        printf("]}\n");
        return;
    }

    printf("ffturbo probe: %s (%.1f MB, %.2fs, %s)\n", cfg.in_path.c_str(), file_bytes / 1e6, dur, fmt);
    printf("  Video: %s %dx%d @ %.3f fps | %d-bit | %lld frames | %zu GOPs (max %zu)%s%s\n",
           vcodec, vi.width, vi.height, fps, vi.bit_depth, (long long)vi.total_frames, m.gops.size(), vi.max_gop_frames,
           vi.rotation_deg ? (" | rot " + std::to_string(vi.rotation_deg) + "deg").c_str() : "",
           vi.smart_cut_ready ? " | smart-cut ready" : "");
    for (size_t i = 0; i < m.aidxs.size(); i++) {
        auto* par = m.in_fmt->streams[m.aidxs[i]]->codecpar;
        printf("  Audio #%zu (stream %d): %s %d Hz %dch (%.0f kbps)\n",
               i, m.aidxs[i], avcodec_get_name(par->codec_id), par->sample_rate, par->ch_layout.nb_channels, par->bit_rate / 1e3);
    }
    if (m.aidxs.empty()) printf("  Audio: none\n");
}

void print_dry_run(const Config& cfg, const DemuxedMedia& m, const Geometry& g, const Timeline& tl, bool dual_sps, bool out_exists) {
    size_t copied = 0, dropped = 0;
    for (const auto& gp : m.gops) {
        if (gp.action == GopAction::Copy) copied++;
        else if (gp.action == GopAction::Drop) dropped++;
    }
    const char* src_codec = avcodec_get_name(m.vinfo.codec_id);
    const char* dst_codec = tl.stream_copy_only ? "copy" : (cfg.codec == OutCodec::HEVC ? "hevc" : "h264");
    const char* mode_s = mode_name(cfg, tl, dual_sps);
    const char* path_s = scale_path_name(g);
    double src_fps = av_q2d(m.vinfo.fps), dst_fps = (cfg.target_fps > 0.0) ? cfg.target_fps : src_fps;
    double src_dur = m.vinfo.duration_us / 1e6;
    int hw_dec = tl.stream_copy_only ? 0 : 1;

    if (cfg.json) {
        printf("{\"ok\":true,\"dry_run\":true,\"input\":\"%s\",\"output\":\"%s\",\"output_exists\":%s,"
               "\"src\":{\"codec\":\"%s\",\"width\":%d,\"height\":%d,\"fps\":%.3f,\"duration_sec\":%.3f},"
               "\"dst\":{\"codec\":\"%s\",\"width\":%d,\"height\":%d,\"fps\":%.3f,\"fit\":\"%s\","
               "\"crop\":[%d,%d,%d,%d],\"pad\":[%d,%d,%d,%d]},"
               "\"engine\":{\"mode\":\"%s\",\"scale_path\":\"%s\",\"hw_dec\":%d,\"cpu_dec\":%d,\"vt_enc\":%d,\"x264_enc\":%d},"
               "\"audio\":{\"mode\":\"%s\",\"tracks\":%zu},"
               "\"gops\":{\"total\":%zu,\"copy\":%zu,\"reencode\":%zu,\"drop\":%zu},\"keep_ranges\":[",
               json_escape(cfg.in_path).c_str(), json_escape(cfg.out_path).c_str(), out_exists ? "true" : "false",
               json_escape(src_codec).c_str(), g.src_w, g.src_h, src_fps, src_dur,
               dst_codec, g.dst_w, g.dst_h, dst_fps, fit_name(cfg.fit),
               g.crop_x, g.crop_y, g.crop_w, g.crop_h, g.pad_x, g.pad_y, g.pad_w, g.pad_h,
               mode_s, path_s, hw_dec, cfg.dec_workers, cfg.vt_encoders, cfg.enc_workers,
               audio_name(cfg.audio), m.aidxs.size(), m.gops.size(), copied, tl.decode_gops.size(), dropped);
        if (tl.active) {
            for (size_t i = 0; i < tl.keep.size(); i++) {
                printf("%s{\"start_sec\":%.3f,\"end_sec\":%.3f,\"out_offset_sec\":%.3f}",
                       i ? "," : "", tl.keep[i].start_us / 1e6, tl.keep[i].end_us / 1e6, tl.keep[i].out_offset_us / 1e6);
            }
        } else {
            printf("{\"start_sec\":0.000,\"end_sec\":%.3f,\"out_offset_sec\":0.000}", src_dur);
        }
        printf("]}\n");
        return;
    }

    printf("ffturbo dry-run: %dx%d (%s) -> %dx%d (%s, %s, %s)\n",
           g.src_w, g.src_h, src_codec, g.dst_w, g.dst_h, dst_codec, mode_s, path_s);
    printf("  Output: %s%s | Audio: %s (%zu track%s)\n",
           cfg.out_path.c_str(), out_exists ? " [exists; pass -y]" : "",
           audio_name(cfg.audio), m.aidxs.size(), m.aidxs.size() == 1 ? "" : "s");
    printf("  GOPs (%zu): Copy %zu | Reencode %zu | Drop %zu | Workers: HW %d + CPU %d -> VT %d + x264 %d\n",
           m.gops.size(), copied, tl.decode_gops.size(), dropped, hw_dec, cfg.dec_workers, cfg.vt_encoders, cfg.enc_workers);
}

void print_result(const Config& cfg, const DemuxedMedia& m, const Geometry& g, const Timeline& tl,
                  const Pipeline& p, bool dual_sps, int64_t in_bytes, int64_t out_bytes,
                  int64_t total_vframes, double t_startup, double t_proc, double t_vt_end, double t_mux, double t_total) {
    size_t copied = 0, dropped = 0;
    for (const auto& gp : m.gops) {
        if (gp.action == GopAction::Copy) copied++;
        else if (gp.action == GopAction::Drop) dropped++;
    }
    const char* codec_s = tl.stream_copy_only ? "copy" : (cfg.codec == OutCodec::HEVC ? "hevc" : "h264");
    const char* mode_s = mode_name(cfg, tl, dual_sps);
    const char* path_s = scale_path_name(g);
    double fps = total_vframes / std::max(0.001, t_total);
    double out_dur = tl.active ? (tl.keep.back().out_offset_us + (tl.keep.back().end_us - tl.keep.back().start_us)) / 1e6
                               : m.vinfo.duration_us / 1e6;
    double speed_x = out_dur / std::max(0.001, t_total);
    double ratio = (in_bytes > 0) ? (double)out_bytes / (double)in_bytes : 0.0;

    if (cfg.json) {
        printf("{\"ok\":true,\"input\":\"%s\",\"output\":\"%s\",\"in_bytes\":%lld,\"out_bytes\":%lld,"
               "\"compression_ratio\":%.3f,\"frames\":%lld,\"duration_sec\":%.3f,\"elapsed_sec\":%.3f,"
               "\"fps\":%.1f,\"speed_x\":%.2f,\"src\":{\"width\":%d,\"height\":%d},\"dst\":{\"width\":%d,\"height\":%d},"
               "\"codec\":\"%s\",\"mode\":\"%s\",\"scale_path\":\"%s\",\"audio_mode\":\"%s\",\"audio_tracks\":%zu,"
               "\"gops\":{\"total\":%zu,\"copy\":%zu,\"reencode\":%zu,\"drop\":%zu,"
               "\"hw_dec\":%d,\"cpu_dec\":%d,\"vt_enc\":%d,\"x264_enc\":%d},"
               "\"timings_sec\":{\"startup\":%.3f,\"engine\":%.3f,\"mux\":%.3f,\"total\":%.3f}}\n",
               json_escape(cfg.in_path).c_str(), json_escape(cfg.out_path).c_str(),
               (long long)in_bytes, (long long)out_bytes, ratio, (long long)total_vframes, out_dur, t_total,
               fps, speed_x, g.src_w, g.src_h, g.dst_w, g.dst_h, codec_s, mode_s, path_s, audio_name(cfg.audio),
               m.aidxs.size(), m.gops.size(), copied, tl.decode_gops.size(), dropped,
               p.hw_gops_decoded.load(), p.cpu_gops_decoded.load(), p.vt_gops_encoded.load(), p.x264_gops_encoded.load(),
               t_startup, t_proc, t_mux, t_total);
        return;
    }

    if (cfg.quiet) return;
    printf("ffturbo: %dx%d -> %dx%d (%s, %s, %s)\n", g.src_w, g.src_h, g.dst_w, g.dst_h, codec_s, mode_s, path_s);
    printf("  Done in %.2fs (%.0f fps, %lld frames) | %.1f MB -> %.1f MB -> %s\n",
           t_total, fps, (long long)total_vframes, in_bytes / 1e6, out_bytes / 1e6, cfg.out_path.c_str());
    if (cfg.stats) {
        printf("  Startup: %.3fs | Engine: %.3fs (hw=%.2fs, dec=%.2fs, vt=%.2fs) | Mux: %.3fs\n",
               t_startup, t_proc, p.t_hw_end.load(), p.t_dec_end.load(), t_vt_end, t_mux);
        printf("  GOPs (%zu): Copy %zu | Reencode %zu [HW %d + CPU %d -> VT %d + x264 %d] | Drop %zu\n",
               m.gops.size(), copied, tl.decode_gops.size(),
               p.hw_gops_decoded.load(), p.cpu_gops_decoded.load(),
               p.vt_gops_encoded.load(), p.x264_gops_encoded.load(), dropped);
    }
}

} // namespace ffturbo
