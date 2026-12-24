#include "scaler.hpp"
#include "types.hpp"

#include <cstdio>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

using namespace ffturbo;

static int64_t file_size_bytes(const std::string& p) {
    struct stat st{};
    return (stat(p.c_str(), &st) == 0) ? (int64_t)st.st_size : 0;
}

int main(int argc, char** argv) {
    av_log_set_level(AV_LOG_ERROR);

    Config cfg;
    std::string err;
    if (!parse_cli(argc, argv, cfg, err)) die(cfg, err, true);
    if (cfg.show_help) { print_usage(stdout); return 0; }
    if (cfg.show_version) {
        if (cfg.json) printf("{\"ok\":true,\"version\":\"%s\",\"arch\":\"arm64\",\"os\":\"macos\"}\n", FFTURBO_VERSION);
        else printf("ffturbo %s (arm64 macOS)\n", FFTURBO_VERSION);
        return 0;
    }

    if (cfg.probe) {
        DemuxedMedia media;
        if (!demux_input(cfg, media, err, true)) die(cfg, err);
        print_probe(cfg, media, file_size_bytes(cfg.in_path));
        return 0;
    }

    bool out_exists = (access(cfg.out_path.c_str(), F_OK) == 0);
    if (!cfg.dry_run && !cfg.overwrite && out_exists) die(cfg, "output file exists: " + cfg.out_path + " (pass -y to overwrite)");

    double t_total0 = now_sec();
    bool metadata_only = cfg.dry_run;

    // Parallel startup: Metal shader cache (skipped for --fast-cut / --dry-run) + input demux
    MetalScaler metal;
    bool metal_ok = true;
    std::thread metal_th;
    if (!cfg.fast_cut && !metadata_only) metal_th = std::thread([&]() { metal_ok = metal.init(); });

    DemuxedMedia media;
    bool demux_ok = demux_input(cfg, media, err, metadata_only);
    if (metal_th.joinable()) metal_th.join();
    if (!demux_ok) die(cfg, err);
    if (!metal_ok) die(cfg, "Metal initialization failed");

    Geometry geom;
    Timeline tl;
    if (!resolve_geometry(cfg, media.vinfo, geom, err) || !build_timeline(cfg, media, tl, err)) die(cfg, err);
    auto_tune(cfg, media.vinfo, geom, tl);

    bool dual_sps = (!tl.smart_passthrough && cfg.codec == OutCodec::H264 && cfg.vt_encoders > 0 && cfg.enc_workers > 0);
    if (cfg.dry_run) {
        print_dry_run(cfg, media, geom, tl, dual_sps, out_exists);
        return 0;
    }

    if (!tl.stream_copy_only) metal.configure(geom, media.vinfo.color_range == AVCOL_RANGE_JPEG);
    double t_startup = now_sec() - t_total0;

    int x264_sps_id = tl.smart_passthrough ? tl.x264_sps_id : (dual_sps ? 1 : 0);
    Pipeline pipe(cfg, media, geom, tl, metal);
    populate_copied_gops(media, tl, pipe.encoded_gops);
    for (const auto& eg : pipe.encoded_gops) pipe.frames_due += (int64_t)eg.pkts.size();
    for (size_t gi : tl.decode_gops) pipe.frames_due += media.gops[gi].shown;

    // Transcode audio tracks in parallel WITH video encoding
    std::vector<std::unique_ptr<EncodedAudio>> encoded_audio;
    std::thread audio_th([&]() { encoded_audio = transcode_audio_tracks(cfg, media, tl); });

    double t_vt_end = 0, t_proc = 0;
    if (!tl.stream_copy_only) {
        pipe.t_proc0 = now_sec();

        std::thread hw_dec_th([&]() { run_hw_decoder(pipe); });
        std::vector<std::thread> dec_ths, vt_ths, x264_ths;
        for (int i = 0; i < cfg.dec_workers; i++) dec_ths.emplace_back([&]() { run_cpu_decoder(pipe); });
        for (int i = 0; i < cfg.vt_encoders; i++) vt_ths.emplace_back([&]() { run_vt_encoder(pipe); });
        for (int i = 0; i < cfg.enc_workers; i++) x264_ths.emplace_back([&]() { run_x264_encoder(pipe, x264_sps_id); });

        hw_dec_th.join();
        pipe.t_hw_end = now_sec() - pipe.t_proc0;
        for (auto& t : dec_ths) t.join();
        pipe.t_dec_end = now_sec() - pipe.t_proc0;
        pipe.update([&]() { pipe.decode_done = true; });
        for (auto& t : vt_ths) t.join();
        t_vt_end = now_sec() - pipe.t_proc0;
        for (auto& t : x264_ths) t.join();
        t_proc = now_sec() - pipe.t_proc0;
    }
    audio_th.join();

    double t_mux0 = now_sec();
    int64_t total_vframes = 0;
    if (!mux_output(cfg, media, geom, tl, pipe.encoded_gops, pipe.shared_x264_parts, encoded_audio, total_vframes, err)) die(cfg, err);
    if (int64_t lost = pipe.frames_due - total_vframes; lost > 0) die(cfg, std::to_string(lost) + " frames are missing from " + cfg.out_path);
    double t_mux = now_sec() - t_mux0;
    double t_total = now_sec() - t_total0;

    print_result(cfg, media, geom, tl, pipe, dual_sps, file_size_bytes(cfg.in_path), file_size_bytes(cfg.out_path),
                 total_vframes, t_startup, t_proc, t_vt_end, t_mux, t_total);
    return 0;
}
