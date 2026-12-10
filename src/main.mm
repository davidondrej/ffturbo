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

    // Parallel startup: Metal shader cache + input demux
    MetalScaler metal;
    bool metal_ok = false;
    std::thread metal_th([&]() { metal_ok = metal.init(); });

    DemuxedMedia media;
    bool demux_ok = demux_input(cfg, media, err);
    metal_th.join();
    if (!demux_ok) { fprintf(stderr, "Error: %s\n", err.c_str()); return 1; }
    if (!metal_ok) { fprintf(stderr, "Error: Metal initialization failed\n"); return 1; }

    Geometry geom;
    if (!resolve_geometry(cfg, media.vinfo, geom, err)) {
        fprintf(stderr, "Error: %s\n", err.c_str());
        return 1;
    }
    auto_tune(cfg, media.vinfo, geom);
    metal.configure(geom, media.vinfo.color_range == AVCOL_RANGE_JPEG);
    double t_startup = now_sec() - t_total0;

    bool dual_sps = (cfg.codec == OutCodec::H264 && cfg.vt_encoders > 0 && cfg.enc_workers > 0);
    Pipeline pipe(cfg, media, geom, metal);
    pipe.active_decoders.store(1 + cfg.dec_workers);
    pipe.t_proc0 = now_sec();

    std::thread hw_dec_th([&]() { run_hw_decoder(pipe); });

    std::vector<std::thread> dec_ths;
    dec_ths.reserve(cfg.dec_workers);
    for (int i = 0; i < cfg.dec_workers; i++) dec_ths.emplace_back([&]() { run_cpu_decoder(pipe); });

    std::vector<std::thread> vt_ths;
    vt_ths.reserve(cfg.vt_encoders);
    for (int i = 0; i < cfg.vt_encoders; i++) vt_ths.emplace_back([&]() { run_vt_encoder(pipe); });

    std::vector<std::thread> x264_ths;
    x264_ths.reserve(cfg.enc_workers);
    for (int i = 0; i < cfg.enc_workers; i++) x264_ths.emplace_back([&]() { run_x264_encoder(pipe, dual_sps); });

    hw_dec_th.join();
    for (auto& t : dec_ths) t.join();
    for (auto& t : vt_ths) t.join();
    double t_vt_end = now_sec() - pipe.t_proc0;
    for (auto& t : x264_ths) t.join();
    double t_proc = now_sec() - pipe.t_proc0;

    double t_mux0 = now_sec();
    int64_t total_vframes = 0;
    if (!mux_output(cfg, media, geom, pipe.encoded_gops, pipe.shared_x264_parts, total_vframes, err)) {
        fprintf(stderr, "Error: %s\n", err.c_str());
        return 1;
    }
    double t_mux = now_sec() - t_mux0;
    double t_total = now_sec() - t_total0;

    if (!cfg.quiet) {
        NSNumber* outSize = [[[NSFileManager defaultManager]
            attributesOfItemAtPath:[NSString stringWithUTF8String:cfg.out_path.c_str()] error:nil]
            objectForKey:NSFileSize];
        NSNumber* inSize = [[[NSFileManager defaultManager]
            attributesOfItemAtPath:[NSString stringWithUTF8String:cfg.in_path.c_str()] error:nil]
            objectForKey:NSFileSize];

        const char* codec_s = (cfg.codec == OutCodec::HEVC) ? "hevc" : "h264";
        const char* mode_s = dual_sps ? "4-pool" : (cfg.vt_encoders > 0 ? "vt" : "x264");
        const char* path_s = geom.passthrough ? "passthrough" : (geom.exact_2x ? "2x-fast" : "general");
        double in_mb = [inSize doubleValue] / 1e6, out_mb = [outSize doubleValue] / 1e6;

        printf("ffturbo: %dx%d -> %dx%d (%s, %s, %s)\n",
               geom.src_w, geom.src_h, geom.dst_w, geom.dst_h, codec_s, mode_s, path_s);
        printf("  Done in %.2fs (%.0f fps, %lld frames) | %.1f MB -> %.1f MB -> %s\n",
               t_total, total_vframes / std::max(0.001, t_total), total_vframes, in_mb, out_mb, cfg.out_path.c_str());
        if (cfg.stats) {
            printf("  Startup: %.3fs | Engine: %.3fs (hw=%.2fs, dec=%.2fs, vt=%.2fs, %.0f fps) | Mux: %.3fs\n",
                   t_startup, t_proc, pipe.t_hw_end.load(), pipe.t_dec_end.load(), t_vt_end,
                   total_vframes / std::max(0.001, t_proc), t_mux);
            printf("  GOPs (%zu): Decode [HW %d + CPU %d] | Encode [VT %d + x264 %d] | Workers [dec %dx%d, x264 %d, vt %d]\n",
                   media.gops.size(), pipe.hw_gops_decoded.load(), pipe.cpu_gops_decoded.load(),
                   pipe.vt_gops_encoded.load(), pipe.x264_gops_encoded.load(),
                   cfg.dec_workers, cfg.dec_threads, cfg.enc_workers, cfg.vt_encoders);
        }
    }
    return 0;
}
