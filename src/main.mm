#import <Foundation/Foundation.h>

#include "scaler.hpp"
#include "types.hpp"

#include <cstdio>
#include <thread>
#include <unistd.h>

using namespace ffturbo;

int main(int argc, char** argv) {
    av_log_set_level(AV_LOG_ERROR);

    Config cfg;
    std::string err;
    if (!parse_cli(argc, argv, cfg, err)) {
        fprintf(stderr, "Error: %s\nRun `ffturbo --help` for usage.\n", err.c_str());
        return 1;
    }
    if (cfg.show_help) { print_usage(stdout); return 0; }
    if (!cfg.overwrite && access(cfg.out_path.c_str(), F_OK) == 0) {
        fprintf(stderr, "Error: output file exists: %s (pass -y to overwrite)\n", cfg.out_path.c_str());
        return 1;
    }

    double t_total0 = now_sec();

    // Parallel startup: Metal shader cache (skipped for --fast-cut) + input demux
    MetalScaler metal;
    bool metal_ok = true;
    std::thread metal_th;
    if (!cfg.fast_cut) metal_th = std::thread([&]() { metal_ok = metal.init(); });

    DemuxedMedia media;
    bool demux_ok = demux_input(cfg, media, err);
    if (metal_th.joinable()) metal_th.join();
    if (!demux_ok) { fprintf(stderr, "Error: %s\n", err.c_str()); return 1; }
    if (!metal_ok) { fprintf(stderr, "Error: Metal initialization failed\n"); return 1; }

    Geometry geom;
    Timeline tl;
    if (!resolve_geometry(cfg, media.vinfo, geom, err) || !build_timeline(cfg, media, tl, err)) {
        fprintf(stderr, "Error: %s\n", err.c_str());
        return 1;
    }
    auto_tune(cfg, media.vinfo, geom, tl);
    if (!tl.stream_copy_only) metal.configure(geom, media.vinfo.color_range == AVCOL_RANGE_JPEG);
    double t_startup = now_sec() - t_total0;

    bool dual_sps = (!tl.smart_passthrough && cfg.codec == OutCodec::H264 && cfg.vt_encoders > 0 && cfg.enc_workers > 0);
    int x264_sps_id = tl.smart_passthrough ? tl.x264_sps_id : (dual_sps ? 1 : 0);

    Pipeline pipe(cfg, media, geom, tl, metal);
    populate_copied_gops(media, tl, pipe.encoded_gops);

    // Transcode audio tracks in parallel WITH video encoding
    std::vector<std::unique_ptr<EncodedAudio>> encoded_audio;
    std::thread audio_th([&]() { encoded_audio = transcode_audio_tracks(cfg, media, tl); });

    double t_vt_end = 0, t_proc = 0;
    if (!tl.stream_copy_only) {
        pipe.active_decoders.store(1 + cfg.dec_workers);
        pipe.t_proc0 = now_sec();

        std::thread hw_dec_th([&]() { run_hw_decoder(pipe); });
        std::vector<std::thread> dec_ths, vt_ths, x264_ths;
        for (int i = 0; i < cfg.dec_workers; i++) dec_ths.emplace_back([&]() { run_cpu_decoder(pipe); });
        for (int i = 0; i < cfg.vt_encoders; i++) vt_ths.emplace_back([&]() { run_vt_encoder(pipe); });
        for (int i = 0; i < cfg.enc_workers; i++) x264_ths.emplace_back([&]() { run_x264_encoder(pipe, x264_sps_id); });

        hw_dec_th.join();
        for (auto& t : dec_ths) t.join();
        for (auto& t : vt_ths) t.join();
        t_vt_end = now_sec() - pipe.t_proc0;
        for (auto& t : x264_ths) t.join();
        t_proc = now_sec() - pipe.t_proc0;
    }
    audio_th.join();

    double t_mux0 = now_sec();
    int64_t total_vframes = 0;
    if (!mux_output(cfg, media, geom, tl, pipe.encoded_gops, pipe.shared_x264_parts, encoded_audio, total_vframes, err)) {
        fprintf(stderr, "Error: %s\n", err.c_str());
        return 1;
    }
    double t_mux = now_sec() - t_mux0;
    double t_total = now_sec() - t_total0;

    if (!cfg.quiet) {
        NSNumber* outSize = [[[NSFileManager defaultManager]
            attributesOfItemAtPath:[NSString stringWithUTF8String:cfg.out_path.c_str()] error:nil] objectForKey:NSFileSize];
        NSNumber* inSize = [[[NSFileManager defaultManager]
            attributesOfItemAtPath:[NSString stringWithUTF8String:cfg.in_path.c_str()] error:nil] objectForKey:NSFileSize];

        size_t copied = 0, dropped = 0;
        for (const auto& g : media.gops) {
            if (g.action == GopAction::Copy) copied++;
            else if (g.action == GopAction::Drop) dropped++;
        }

        const char* codec_s = tl.stream_copy_only ? "copy" : (cfg.codec == OutCodec::HEVC ? "hevc" : "h264");
        const char* mode_s = tl.stream_copy_only ? "stream-copy"
                             : (tl.smart_passthrough ? "smart-cut"
                             : (dual_sps ? "4-pool" : (cfg.vt_encoders > 0 ? "vt" : "x264")));
        const char* path_s = geom.passthrough ? "passthrough" : (geom.exact_2x ? "2x-fast" : "general");
        double in_mb = [inSize doubleValue] / 1e6, out_mb = [outSize doubleValue] / 1e6;

        printf("ffturbo: %dx%d -> %dx%d (%s, %s, %s)\n",
               geom.src_w, geom.src_h, geom.dst_w, geom.dst_h, codec_s, mode_s, path_s);
        printf("  Done in %.2fs (%.0f fps, %lld frames) | %.1f MB -> %.1f MB -> %s\n",
               t_total, total_vframes / std::max(0.001, t_total), total_vframes, in_mb, out_mb, cfg.out_path.c_str());
        if (cfg.stats) {
            printf("  Startup: %.3fs | Engine: %.3fs (hw=%.2fs, dec=%.2fs, vt=%.2fs) | Mux: %.3fs\n",
                   t_startup, t_proc, pipe.t_hw_end.load(), pipe.t_dec_end.load(), t_vt_end, t_mux);
            printf("  GOPs (%zu): Copy %zu | Reencode %zu [HW %d + CPU %d -> VT %d + x264 %d] | Drop %zu\n",
                   media.gops.size(), copied, tl.decode_gops.size(),
                   pipe.hw_gops_decoded.load(), pipe.cpu_gops_decoded.load(),
                   pipe.vt_gops_encoded.load(), pipe.x264_gops_encoded.load(), dropped);
        }
    }
    return 0;
}
