#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#include <pthread/qos.h>

#include "scaler.hpp"

#include <algorithm>
#include <cmath>
#include <thread>

namespace ffturbo {

static CMVideoFormatDescriptionRef make_vt_fmt(const AVCodecParameters* par) {
    CMVideoCodecType ctype = 0;
    CFStringRef atomKey = nullptr;
    if (par->codec_id == AV_CODEC_ID_HEVC && par->extradata_size >= 23 && par->extradata[0] == 1) {
        ctype = kCMVideoCodecType_HEVC; atomKey = CFSTR("hvcC");
    } else if (par->codec_id == AV_CODEC_ID_H264 && par->extradata_size >= 7 && par->extradata[0] == 1) {
        ctype = kCMVideoCodecType_H264; atomKey = CFSTR("avcC");
    } else if (par->codec_id == AV_CODEC_ID_AV1 && par->extradata_size >= 4) {
        ctype = kCMVideoCodecType_AV1; atomKey = CFSTR("av1C");
    } else if (par->codec_id == AV_CODEC_ID_PRORES && par->codec_tag != 0) {
        uint32_t t = par->codec_tag;
        ctype = ((t & 0xFF) << 24) | (((t >> 8) & 0xFF) << 16) | (((t >> 16) & 0xFF) << 8) | ((t >> 24) & 0xFF);
    } else {
        return nullptr;
    }

    CFDictionaryRef exts = nullptr;
    if (atomKey) {
        CFDataRef box = CFDataCreate(kCFAllocatorDefault, par->extradata, par->extradata_size);
        CFStringRef keys[1] = { atomKey }; CFTypeRef vals[1] = { box };
        CFDictionaryRef atoms = CFDictionaryCreate(kCFAllocatorDefault, (const void**)keys, (const void**)vals, 1,
                                                   &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        CFStringRef extKeys[1] = { kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms };
        CFTypeRef extVals[1] = { atoms };
        exts = CFDictionaryCreate(kCFAllocatorDefault, (const void**)extKeys, (const void**)extVals, 1,
                                  &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        CFRelease(atoms); CFRelease(box);
    }
    CMVideoFormatDescriptionRef fmt = nullptr;
    OSStatus st = CMVideoFormatDescriptionCreate(kCFAllocatorDefault, ctype, par->width, par->height, exts, &fmt);
    if (exts) CFRelease(exts);
    return (st == noErr) ? fmt : nullptr;
}

// Resample sorted (pts, T) frames onto global target_fps grid for a single GOP
template <typename T, typename RetainFn, typename ReleaseFn>
static void resample_gop_fps(std::vector<std::pair<int64_t, T>>& frames,
                             const Gop& g, const VideoInfo& vi, double target_fps,
                             RetainFn retain_fn, ReleaseFn release_fn) {
    if (target_fps <= 0.0 || frames.empty()) return;
    double step = (double)vi.time_base.den / ((double)vi.time_base.num * target_fps);
    if (step <= 0.0) return;

    int64_t k_start = (int64_t)std::ceil(((double)g.start_pts - (double)vi.first_pts - 1e-6) / step);
    int64_t k_end   = (int64_t)std::ceil(((double)g.end_pts   - (double)vi.first_pts - 1e-6) / step);
    if (k_end <= k_start) k_end = k_start + 1;

    std::vector<std::pair<int64_t, T>> out;
    out.reserve((size_t)(k_end - k_start));
    size_t src_i = 0;
    for (int64_t k = k_start; k < k_end; k++) {
        int64_t t_pts = vi.first_pts + (int64_t)std::llround((double)k * step);
        while (src_i + 1 < frames.size() &&
               std::llabs(frames[src_i + 1].first - t_pts) <= std::llabs(frames[src_i].first - t_pts)) {
            src_i++;
        }
        retain_fn(frames[src_i].second);
        out.emplace_back(t_pts, frames[src_i].second);
    }
    for (auto& pr : frames) release_fn(pr.second);
    frames.swap(out);
}

// Filter frames to kept timeline segments, remap PTS to compacted output timeline, and mark cut seams
template <typename T, typename ReleaseFn>
static void filter_remap_gop(std::vector<std::pair<int64_t, T>>& frames, std::vector<bool>& force_keys,
                             const Timeline& tl, const VideoInfo& vi, ReleaseFn release_fn) {
    force_keys.assign(frames.size(), false);
    if (!tl.active) return;
    std::vector<std::pair<int64_t, T>> kept;
    std::vector<bool> fk;
    kept.reserve(frames.size()); fk.reserve(frames.size());
    int prev_seg = -1;
    for (auto& pr : frames) {
        int64_t rel_us = av_rescale_q(pr.first - vi.first_pts, vi.time_base, {1, 1000000});
        int64_t out_us = 0;
        int seg = tl.map_us(rel_us, out_us);
        if (seg < 0) { release_fn(pr.second); continue; }
        int64_t new_pts = av_rescale_q(out_us, {1, 1000000}, vi.time_base);
        kept.emplace_back(new_pts, pr.second);
        fk.push_back(prev_seg >= 0 && seg != prev_seg);
        prev_seg = seg;
    }
    frames.swap(kept);
    force_keys.swap(fk);
}

void run_hw_decoder(Pipeline& p) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const AVCodecParameters* vpar = p.media.in_fmt->streams[p.media.vidx]->codecpar;
    CMVideoFormatDescriptionRef fmt = make_vt_fmt(vpar);

    auto finish = [&]() {
        p.t_hw_end.store(now_sec() - p.t_proc0);
        p.hw_dec_finished.store(true);
        if (p.active_decoders.fetch_sub(1) == 1) {
            p.all_decode_done.store(true);
            p.t_dec_end.store(now_sec() - p.t_proc0);
        }
        p.q_cv.notify_all();
    };
    if (!fmt) { finish(); return; }

    struct Bucket {
        std::mutex mtx;
        size_t expected = 0, gop_index = 0, frame_offset = 0;
        bool route_to_vt = false;
        std::vector<std::pair<int64_t, CVPixelBufferRef>> frames;
    };
    std::vector<Bucket> buckets(p.media.gops.size());

    struct CbCtx {
        Pipeline* p;
        std::vector<Bucket>* buckets;
        std::atomic<int>* inflight_hw;
    };
    std::atomic<int> inflight_hw{0};
    CbCtx cbCtx{&p, &buckets, &inflight_hw};

    VTDecompressionOutputCallbackRecord cb;
    cb.decompressionOutputCallback = [](void* refcon, void* srcRef, OSStatus st, VTDecodeInfoFlags,
                                        CVImageBufferRef img, CMTime pts, CMTime) {
        auto* c = (CbCtx*)refcon;
        size_t gi = (uintptr_t)srcRef;
        auto& b = (*c->buckets)[gi];
        bool ready = false, to_vt = false;
        size_t foff = 0;
        std::vector<std::pair<int64_t, CVPixelBufferRef>> completed;
        {
            std::lock_guard<std::mutex> lk(b.mtx);
            if (st != noErr || !img) {
                if (b.expected > 0) b.expected--;
            } else {
                CVPixelBufferRetain(img);
                b.frames.emplace_back(pts.value, img);
            }
            if (b.frames.size() >= b.expected) {
                ready = !b.frames.empty();
                completed.swap(b.frames);
                to_vt = b.route_to_vt;
                foff = b.frame_offset;
                if (!ready) { c->inflight_hw->fetch_sub(1, std::memory_order_relaxed); c->p->q_cv.notify_all(); }
            }
        }
        if (ready) {
            std::sort(completed.begin(), completed.end(), [](const auto& a, const auto& d) { return a.first < d.first; });
            if (c->p->cfg.target_fps > 0.0) {
                resample_gop_fps(completed, c->p->media.gops[gi], c->p->media.vinfo, c->p->cfg.target_fps,
                                 [](CVPixelBufferRef pb) { CVPixelBufferRetain(pb); },
                                 [](CVPixelBufferRef pb) { CVPixelBufferRelease(pb); });
            }
            std::vector<bool> fkeys;
            filter_remap_gop(completed, fkeys, c->p->tl, c->p->media.vinfo,
                             [](CVPixelBufferRef pb) { CVPixelBufferRelease(pb); });
            if (completed.empty()) {
                c->inflight_hw->fetch_sub(1, std::memory_order_relaxed);
                c->p->q_cv.notify_all();
                return;
            }
            c->p->inflight_metal.fetch_add(1, std::memory_order_relaxed);
            auto fkPtr = std::make_shared<std::vector<bool>>(std::move(fkeys));
            c->p->metal.scale_nv12_gop_async(gi, foff, std::move(completed), to_vt, [c, to_vt, fkPtr](ScaledGop&& sg) {
                for (size_t k = 0; k < sg.frames.size() && k < fkPtr->size(); k++) sg.frames[k].force_key = (*fkPtr)[k];
                {
                    std::lock_guard<std::mutex> lk(c->p->q_mtx);
                    if (to_vt) c->p->vt_eq.push_back(std::move(sg));
                    else c->p->cpu_eq.push_back(std::move(sg));
                }
                c->p->hw_gops_decoded.fetch_add(1, std::memory_order_relaxed);
                c->p->inflight_metal.fetch_sub(1, std::memory_order_relaxed);
                c->inflight_hw->fetch_sub(1, std::memory_order_relaxed);
                c->p->q_cv.notify_all();
            });
        }
    };
    cb.decompressionOutputRefCon = &cbCtx;

    OSType pixFmt = (p.media.vinfo.color_range == AVCOL_RANGE_JPEG)
                    ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                    : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
    NSDictionary* dstAttrs = @{
        (id)kCVPixelBufferPixelFormatTypeKey: @(pixFmt),
        (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
        (id)kCVPixelBufferMetalCompatibilityKey: @YES
    };
    NSDictionary* decSpec = @{
        (id)kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: @YES,
        (id)kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder: @YES
    };

    VTDecompressionSessionRef sess = nullptr;
    OSStatus st = VTDecompressionSessionCreate(kCFAllocatorDefault, fmt, (__bridge CFDictionaryRef)decSpec,
                                               (__bridge CFDictionaryRef)dstAttrs, &cb, &sess);
    if (st != noErr || !sess) { CFRelease(fmt); finish(); return; }

    VTSessionSetProperty(sess, kVTDecompressionPropertyKey_RealTime, kCFBooleanFalse);
    VTSessionSetProperty(sess, kVTDecompressionPropertyKey_MaximizePowerEfficiency, kCFBooleanFalse);

    int32_t tb_den = p.media.vinfo.time_base.den;
    bool vt_only = (p.cfg.enc_workers == 0);
    size_t n_work = p.tl.decode_gops.size(), max_q = p.max_queue_gops();

    while (true) {
        {
            std::unique_lock<std::mutex> lk(p.q_mtx);
            p.q_cv.wait(lk, [&]() {
                size_t inf = (size_t)inflight_hw.load(std::memory_order_relaxed);
                return inf < 4 && (vt_only ? (p.vt_eq.size() + inf) < max_q : (p.cpu_eq.size() + p.vt_eq.size() + inf) < max_q);
            });
        }
        size_t wi = p.decode_next.fetch_add(1);
        if (wi >= n_work) break;
        size_t gi = p.tl.decode_gops[wi];
        inflight_hw.fetch_add(1, std::memory_order_relaxed);
        const auto& g = p.media.gops[gi];
        auto& b = buckets[gi];
        b.expected = g.end_idx - g.start_idx;
        b.gop_index = gi;
        b.frame_offset = g.frame_offset;
        {
            std::lock_guard<std::mutex> lk(p.q_mtx);
            bool before_tail = (wi + 8 < n_work);
            b.route_to_vt = vt_only || (p.cfg.vt_encoders > 0 && before_tail &&
                                        (p.vt_eq.size() < 4 || p.vt_eq.size() * 2 < p.cpu_eq.size()));
        }
        b.frames.reserve(b.expected);

        for (size_t i = g.start_idx; i < g.end_idx; i++) {
            AVPacket* pkt = p.media.vpkts[i];
            CMBlockBufferRef bb = nullptr;
            CMBlockBufferCreateWithMemoryBlock(kCFAllocatorDefault, pkt->data, pkt->size,
                                               kCFAllocatorNull, nullptr, 0, pkt->size, 0, &bb);
            int64_t pts = (pkt->pts != AV_NOPTS_VALUE) ? pkt->pts : pkt->dts;
            int64_t dts = (pkt->dts != AV_NOPTS_VALUE) ? pkt->dts : pts;
            CMSampleTimingInfo timing = {
                CMTimeMake(pkt->duration > 0 ? pkt->duration : p.media.vinfo.frame_dur_ticks, tb_den),
                CMTimeMake(pts, tb_den), CMTimeMake(dts, tb_den)
            };
            size_t sz = (size_t)pkt->size;
            CMSampleBufferRef sb = nullptr;
            CMSampleBufferCreateReady(kCFAllocatorDefault, bb, fmt, 1, 1, &timing, 1, &sz, &sb);
            VTDecodeInfoFlags fl = 0;
            VTDecompressionSessionDecodeFrame(sess, sb, kVTDecodeFrame_EnableAsynchronousDecompression, (void*)(uintptr_t)gi, &fl);
            CFRelease(sb); CFRelease(bb);
        }
    }

    VTDecompressionSessionWaitForAsynchronousFrames(sess);
    VTDecompressionSessionInvalidate(sess);
    CFRelease(sess);
    CFRelease(fmt);
    // Clean up any partial buckets if the stream ended with dropped frames
    for (auto& b : buckets) {
        std::lock_guard<std::mutex> lk(b.mtx);
        for (auto& pr : b.frames) CVPixelBufferRelease(pr.second);
        b.frames.clear();
    }
    while (p.inflight_metal.load() > 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    finish();
}

void run_cpu_decoder(Pipeline& p) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const AVCodecParameters* vpar = p.media.in_fmt->streams[p.media.vidx]->codecpar;
    const AVCodec* dec = avcodec_find_decoder(vpar->codec_id);
    if (!dec) {
        if (p.active_decoders.fetch_sub(1) == 1) { p.all_decode_done.store(true); p.t_dec_end.store(now_sec() - p.t_proc0); }
        p.q_cv.notify_all();
        return;
    }

    AVCodecContext* dctx = avcodec_alloc_context3(dec);
    avcodec_parameters_to_context(dctx, vpar);
    dctx->thread_count = p.cfg.dec_threads;
    dctx->thread_type = (p.cfg.dec_threads > 1) ? (FF_THREAD_FRAME | FF_THREAD_SLICE) : 0;
    avcodec_open2(dctx, dec, nullptr);

    AVFrame* frame = av_frame_alloc();
    CpuScaler scaler(p.geom, p.media.vinfo.color_range == AVCOL_RANGE_JPEG);
    bool vt_only = (p.cfg.enc_workers == 0);
    size_t frame_bytes = p.geom.frame_bytes(), max_q = p.max_queue_gops();

    while (true) {
        {
            std::unique_lock<std::mutex> lk(p.q_mtx);
            p.q_cv.wait(lk, [&]() { return (vt_only ? p.vt_eq.size() < max_q : p.cpu_eq.size() < max_q); });
        }
        size_t wi = p.decode_next.fetch_add(1);
        if (wi >= p.tl.decode_gops.size()) break;
        size_t gi = p.tl.decode_gops[wi];

        const auto& g = p.media.gops[gi];
        avcodec_flush_buffers(dctx);
        size_t nF = g.end_idx - g.start_idx;
        auto arena = p.acquire_arena(nF);

        std::vector<std::pair<int64_t, size_t>> order;
        order.reserve(nF);
        size_t slot = 0;
        auto drain = [&]() {
            while (avcodec_receive_frame(dctx, frame) == 0) {
                if ((slot + 1) * frame_bytes > arena->size()) arena->resize((slot + 8) * frame_bytes);
                uint8_t* dst = arena->data() + slot * frame_bytes;
                scaler.scale_to_i420(frame, dst);
                int64_t fpts = (frame->pts != AV_NOPTS_VALUE) ? frame->pts : frame->best_effort_timestamp;
                order.emplace_back(fpts, slot);
                slot++;
            }
        };
        for (size_t i = g.start_idx; i < g.end_idx; i++) { avcodec_send_packet(dctx, p.media.vpkts[i]); drain(); }
        avcodec_send_packet(dctx, nullptr);
        drain();

        std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        if (p.cfg.target_fps > 0.0) {
            resample_gop_fps(order, g, p.media.vinfo, p.cfg.target_fps, [](size_t) {}, [](size_t) {});
        }
        std::vector<bool> fkeys;
        filter_remap_gop(order, fkeys, p.tl, p.media.vinfo, [](size_t) {});
        if (order.empty()) { p.release_arena(std::move(arena)); continue; }

        ScaledGop sg;
        sg.gop_index = gi;
        sg.frame_offset = g.frame_offset;
        sg.frames.resize(order.size());

        if (vt_only) {
            // Pack scaled I420 directly into pooled NV12 CVPixelBuffers for VT encoders
            sg.is_nv12 = true;
            for (size_t i = 0; i < order.size(); i++) {
                const uint8_t* src_i420 = arena->data() + order[i].second * frame_bytes;
                sg.frames[i].pts = order[i].first;
                sg.frames[i].force_key = fkeys[i];
                sg.frames[i].nv12_pb = p.metal.pack_i420_to_nv12(src_i420);
            }
            p.release_arena(std::move(arena));
            {
                std::lock_guard<std::mutex> lk(p.q_mtx);
                p.vt_eq.push_back(std::move(sg));
            }
        } else {
            sg.heap_arena = std::move(arena);
            for (size_t i = 0; i < order.size(); i++) {
                sg.frames[i].pts = order[i].first;
                sg.frames[i].force_key = fkeys[i];
                sg.frames[i].base = sg.heap_arena->data() + order[i].second * frame_bytes;
            }
            {
                std::lock_guard<std::mutex> lk(p.q_mtx);
                p.cpu_eq.push_back(std::move(sg));
            }
        }
        p.cpu_gops_decoded.fetch_add(1, std::memory_order_relaxed);
        p.q_cv.notify_one();
    }

    av_frame_free(&frame);
    avcodec_free_context(&dctx);
    if (p.active_decoders.fetch_sub(1) == 1) {
        p.all_decode_done.store(true);
        p.t_dec_end.store(now_sec() - p.t_proc0);
    }
    p.q_cv.notify_all();
}

} // namespace ffturbo
