#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#include <pthread/qos.h>

extern "C" {
#include <x264.h>
}

#include "scaler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ffturbo {

AvccParts parse_avcc(const std::vector<uint8_t>& d) {
    AvccParts p;
    if (d.size() < 7 || d[0] != 1) return p;
    p.profile = d[1]; p.compat = d[2]; p.level = d[3];
    size_t pos = 5;
    int nsps = d[pos++] & 0x1F;
    for (int i = 0; i < nsps && pos + 2 <= d.size(); i++) {
        uint16_t len = (uint16_t)((d[pos] << 8) | d[pos + 1]); pos += 2;
        if (pos + len <= d.size()) p.sps.emplace_back(d.begin() + pos, d.begin() + pos + len);
        pos += len;
    }
    if (pos < d.size()) {
        int npps = d[pos++];
        for (int i = 0; i < npps && pos + 2 <= d.size(); i++) {
            uint16_t len = (uint16_t)((d[pos] << 8) | d[pos + 1]); pos += 2;
            if (pos + len <= d.size()) p.pps.emplace_back(d.begin() + pos, d.begin() + pos + len);
            pos += len;
        }
    }
    return p;
}

std::vector<uint8_t> build_avcc_box(const AvccParts& a, const AvccParts& b) {
    std::vector<std::vector<uint8_t>> allSps, allPps;
    for (const auto& s : a.sps) allSps.push_back(s);
    for (const auto& s : b.sps) allSps.push_back(s);
    for (const auto& pp : a.pps) allPps.push_back(pp);
    for (const auto& pp : b.pps) allPps.push_back(pp);
    if (allSps.empty()) return {};

    uint8_t prof = (!a.sps.empty() && !b.sps.empty()) ? std::max(a.profile, b.profile) : (!a.sps.empty() ? a.profile : b.profile);
    uint8_t comp = (!a.sps.empty() && !b.sps.empty()) ? (a.compat & b.compat)         : (!a.sps.empty() ? a.compat  : b.compat);
    uint8_t lvl  = (!a.sps.empty() && !b.sps.empty()) ? std::max(a.level, b.level)    : (!a.sps.empty() ? a.level   : b.level);

    std::vector<uint8_t> out;
    out.push_back(1); out.push_back(prof); out.push_back(comp); out.push_back(lvl); out.push_back(0xFF);
    out.push_back((uint8_t)(0xE0 | (allSps.size() & 0x1F)));
    for (const auto& s : allSps) { out.push_back((s.size() >> 8) & 0xFF); out.push_back(s.size() & 0xFF); out.insert(out.end(), s.begin(), s.end()); }
    out.push_back((uint8_t)allPps.size());
    for (const auto& pp : allPps) { out.push_back((pp.size() >> 8) & 0xFF); out.push_back(pp.size() & 0xFF); out.insert(out.end(), pp.begin(), pp.end()); }
    if (prof == 100 || prof == 110 || prof == 122 || prof == 144) {
        out.push_back(0xFD); out.push_back(0xF8); out.push_back(0xF8); out.push_back(0x00);
    }
    return out;
}

int pick_unused_h264_sps_id(const uint8_t* avcc_data, size_t avcc_size) {
    AvccParts parts = parse_avcc(std::vector<uint8_t>(avcc_data, avcc_data + avcc_size));
    uint32_t used = 0;
    for (const auto& sps : parts.sps) {
        if (sps.size() <= 4) continue;
        // Read unsigned Exp-Golomb ue(v) seq_parameter_set_id at bit 0 of byte 4
        size_t bit = 32, total = sps.size() * 8;
        auto get_bit = [&]() -> int { int v = (sps[bit >> 3] >> (7 - (bit & 7))) & 1; bit++; return v; };
        int zeros = 0;
        while (bit < total && get_bit() == 0 && zeros < 16) zeros++;
        uint32_t id = 0;
        for (int i = 0; i < zeros && bit < total; i++) id = (id << 1) | (uint32_t)get_bit();
        id = ((1u << zeros) - 1u) + id;
        if (id < 32) used |= (1u << id);
    }
    for (int id = 1; id < 32; id++) if (!(used & (1u << id))) return id;
    return 1;
}

static float crf_to_vt_quality(int crf, bool hevc) {
    float q = hevc ? (0.62f + (23 - crf) * 0.024f) : (0.66f + (21 - crf) * 0.025f);
    return std::clamp(q, 0.15f, 0.95f);
}

static void extract_vt_sample(CMSampleBufferRef sb, EncodedGop& eg, int64_t real_pts, int64_t frame_dur, bool is_hevc) {
    bool isKey = true;
    CFArrayRef atts = CMSampleBufferGetSampleAttachmentsArray(sb, false);
    if (atts && CFArrayGetCount(atts) > 0) {
        CFDictionaryRef d = (CFDictionaryRef)CFArrayGetValueAtIndex(atts, 0);
        if (CFDictionaryContainsKey(d, kCMSampleAttachmentKey_NotSync)) isKey = false;
    }
    if (isKey && eg.extradata.empty()) {
        CMFormatDescriptionRef fd = CMSampleBufferGetFormatDescription(sb);
        CFDictionaryRef atoms = (CFDictionaryRef)CMFormatDescriptionGetExtension(fd, kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms);
        if (atoms) {
            CFDataRef box = (CFDataRef)CFDictionaryGetValue(atoms, is_hevc ? CFSTR("hvcC") : CFSTR("avcC"));
            if (box) { const uint8_t* p = CFDataGetBytePtr(box); eg.extradata.assign(p, p + CFDataGetLength(box)); }
        }
    }
    EncodedPacket ep;
    CMBlockBufferRef bb = CMSampleBufferGetDataBuffer(sb);
    size_t totalLen = 0; char* dataPtr = nullptr;
    if (bb && CMBlockBufferGetDataPointer(bb, 0, nullptr, &totalLen, &dataPtr) == noErr) {
        ep.data.assign((uint8_t*)dataPtr, (uint8_t*)dataPtr + totalLen);
    } else if (bb) {
        size_t len = CMBlockBufferGetDataLength(bb);
        ep.data.resize(len);
        CMBlockBufferCopyDataBytes(bb, 0, len, ep.data.data());
    }
    ep.pts = real_pts;
    ep.dts = real_pts;
    ep.duration = frame_dur;
    ep.flags = isKey ? AV_PKT_FLAG_KEY : 0;
    eg.pkts.push_back(std::move(ep));
}

static void set_vt_color(VTCompressionSessionRef sess, const VideoInfo& vi) {
    CFStringRef pri = kCVImageBufferColorPrimaries_ITU_R_709_2;
    if (vi.color_primaries == AVCOL_PRI_SMPTE170M) pri = kCVImageBufferColorPrimaries_SMPTE_C;
    else if (vi.color_primaries == AVCOL_PRI_BT2020) pri = kCVImageBufferColorPrimaries_ITU_R_2020;

    CFStringRef trc = kCVImageBufferTransferFunction_ITU_R_709_2;
    if (vi.color_trc == AVCOL_TRC_SMPTE2084) trc = kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ;
    else if (vi.color_trc == AVCOL_TRC_ARIB_STD_B67) trc = kCVImageBufferTransferFunction_ITU_R_2100_HLG;

    CFStringRef mat = kCVImageBufferYCbCrMatrix_ITU_R_709_2;
    if (vi.color_space == AVCOL_SPC_SMPTE170M || vi.color_space == AVCOL_SPC_BT470BG) mat = kCVImageBufferYCbCrMatrix_ITU_R_601_4;
    else if (vi.color_space == AVCOL_SPC_BT2020_NCL) mat = kCVImageBufferYCbCrMatrix_ITU_R_2020;

    VTSessionSetProperty(sess, kVTCompressionPropertyKey_ColorPrimaries, pri);
    VTSessionSetProperty(sess, kVTCompressionPropertyKey_TransferFunction, trc);
    VTSessionSetProperty(sess, kVTCompressionPropertyKey_YCbCrMatrix, mat);
}

void run_vt_encoder(Pipeline& p) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    bool is_hevc = (p.cfg.codec == OutCodec::HEVC);
    bool vt_only = (p.cfg.enc_workers == 0);
    int32_t tb_den = p.media.vinfo.time_base.den;
    int64_t frame_dur = (p.cfg.target_fps > 0.0)
                        ? std::max<int64_t>(1, (int64_t)std::llround((double)tb_den / p.cfg.target_fps))
                        : p.media.vinfo.frame_dur_ticks;

    NSDictionary* encSpec = @{
        (id)kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder: @YES,
        (id)kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: @YES
    };
    struct VtFrameRef { size_t gi; int64_t real_pts; void* pb; bool pass; };
    std::mutex inf_mtx;
    std::condition_variable inf_cv;
    int inflight = 0;
    struct VtCbCtx { Pipeline* p; int64_t frameDur; bool isHevc; std::mutex* mtx; std::condition_variable* cv; int* inflight; }
        vctx{&p, frame_dur, is_hevc, &inf_mtx, &inf_cv, &inflight};

    VTCompressionSessionRef esess = nullptr;
    VTCompressionSessionCreate(
        kCFAllocatorDefault, p.geom.dst_w, p.geom.dst_h,
        is_hevc ? kCMVideoCodecType_HEVC : kCMVideoCodecType_H264,
        (__bridge CFDictionaryRef)encSpec, nullptr, kCFAllocatorDefault,
        [](void* refcon, void* srcRef, OSStatus st, VTEncodeInfoFlags, CMSampleBufferRef sb) {
            auto* vc = (VtCbCtx*)refcon;
            auto* fr = (VtFrameRef*)srcRef;
            if (st == noErr && sb && fr) {
                auto& eg = vc->p->encoded_gops[fr->gi];
                eg.from_vt = true;
                extract_vt_sample(sb, eg, fr->real_pts, vc->frameDur, vc->isHevc);
            }
            if (fr) {
                if (fr->pass) vc->p->metal.release_passthrough(fr->pb);
                else vc->p->metal.release_nv12(fr->pb);
                delete fr;
            }
            {
                std::lock_guard<std::mutex> lk(*vc->mtx);
                (*vc->inflight)--;
            }
            vc->cv->notify_one();
        }, &vctx, &esess);
    if (!esess) return;

    VTSessionSetProperty(esess, kVTCompressionPropertyKey_RealTime, kCFBooleanFalse);
    VTSessionSetProperty(esess, kVTCompressionPropertyKey_MaximizePowerEfficiency, kCFBooleanFalse);
    VTSessionSetProperty(esess, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse);
    VTSessionSetProperty(esess, kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality, kCFBooleanTrue);
    VTSessionSetProperty(esess, kVTCompressionPropertyKey_ProfileLevel,
                         is_hevc ? kVTProfileLevel_HEVC_Main_AutoLevel : kVTProfileLevel_H264_High_AutoLevel);
    set_vt_color(esess, p.media.vinfo);

    if (p.cfg.bitrate_bps > 0) {
        int br = (int)std::min<int64_t>(p.cfg.bitrate_bps, INT32_MAX);
        CFNumberRef brn = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &br);
        VTSessionSetProperty(esess, kVTCompressionPropertyKey_AverageBitRate, brn);
        CFRelease(brn);
        NSArray* limits = @[@((int64_t)(p.cfg.bitrate_bps * 1.5 / 8)), @(1.0)];
        VTSessionSetProperty(esess, kVTCompressionPropertyKey_DataRateLimits, (__bridge CFArrayRef)limits);
    } else {
        float qual = crf_to_vt_quality(p.cfg.crf, is_hevc);
        CFNumberRef qn = CFNumberCreate(kCFAllocatorDefault, kCFNumberFloatType, &qual);
        VTSessionSetProperty(esess, kVTCompressionPropertyKey_Quality, qn);
        CFRelease(qn);
    }

    int kf = std::max<int>(120, (int)p.media.vinfo.max_gop_frames * 2);
    CFNumberRef kfn = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &kf);
    VTSessionSetProperty(esess, kVTCompressionPropertyKey_MaxKeyFrameInterval, kfn);
    CFRelease(kfn);

    VTCompressionSessionPrepareToEncodeFrames(esess);
    NSDictionary* forceKey = @{ (id)kVTEncodeFrameOptionKey_ForceKeyFrame: @YES };
    int64_t vt_seq = 0;

    while (true) {
        ScaledGop sg;
        {
            std::unique_lock<std::mutex> lk(p.q_mtx);
            auto done_pred = [&]() { return !p.vt_eq.empty() || (vt_only ? p.all_decode_done.load() : p.hw_dec_finished.load()); };
            p.q_cv.wait(lk, done_pred);
            if (p.vt_eq.empty()) {
                if (vt_only ? p.all_decode_done.load() : p.hw_dec_finished.load()) break;
                continue;
            }
            sg = std::move(p.vt_eq.front());
            p.vt_eq.pop_front();
        }
        p.q_cv.notify_all();

        p.encoded_gops[sg.gop_index].pkts.reserve(sg.frames.size());
        for (size_t i = 0; i < sg.frames.size(); i++) {
            {
                std::unique_lock<std::mutex> lk(inf_mtx);
                inf_cv.wait(lk, [&]() { return inflight < 96; });
                inflight++;
            }
            CMTime pts = CMTimeMake((vt_seq++) * frame_dur, tb_den);
            CMTime dur = CMTimeMake(frame_dur, tb_den);
            auto* fr = new VtFrameRef{sg.gop_index, sg.frames[i].pts, sg.frames[i].nv12_pb, sg.frames[i].passthrough_pb};
            OSStatus est = VTCompressionSessionEncodeFrame(
                esess, (CVPixelBufferRef)sg.frames[i].nv12_pb, pts, dur,
                (i == 0 || sg.frames[i].force_key) ? (__bridge CFDictionaryRef)forceKey : nullptr, fr, nullptr);
            if (est != noErr) {
                if (fr->pass) p.metal.release_passthrough(fr->pb); else p.metal.release_nv12(fr->pb);
                delete fr;
                std::lock_guard<std::mutex> lk(inf_mtx);
                inflight--;
            }
        }
        p.vt_gops_encoded.fetch_add(1, std::memory_order_relaxed);
    }

    VTCompressionSessionCompleteFrames(esess, kCMTimeInvalid);
    VTCompressionSessionInvalidate(esess);
    CFRelease(esess);
}

// Persistent zero-flush direct C <x264.h> worker
struct DirectX264Worker {
    x264_t* enc = nullptr;
    AvccParts headerParts;
    int64_t seq = 0;
    struct GopMeta { int64_t base_seq = 0, frame_dur = 1; std::vector<int64_t> pts; };
    struct FrameTag { size_t gop_index = 0; size_t meta_idx = 0; int64_t real_pts = 0; };
    std::vector<GopMeta> gop_metas;
    std::vector<FrameTag> tags;

    bool init(const Config& cfg, const Geometry& g, const VideoInfo& vi, int sps_id) {
        x264_param_t param;
        x264_param_default_preset(&param, cfg.preset.c_str(), nullptr);
        AVRational fps = (cfg.target_fps > 0.0) ? av_d2q(cfg.target_fps, 100000) : vi.fps;
        if (fps.num <= 0 || fps.den <= 0) fps = {30, 1};

        param.i_csp = X264_CSP_I420;
        param.i_width = g.dst_w;
        param.i_height = g.dst_h;
        param.i_fps_num = (uint32_t)fps.num;
        param.i_fps_den = (uint32_t)fps.den;
        param.i_timebase_num = (uint32_t)fps.den;
        param.i_timebase_den = (uint32_t)fps.num;
        param.i_threads = 1;
        param.i_lookahead_threads = 1;
        param.b_sliced_threads = 0;
        param.i_keyint_max = std::max<int>(250, (int)vi.max_gop_frames + 10);
        param.i_keyint_min = 1;
        param.i_scenecut_threshold = 0;
        param.b_open_gop = 0;
        param.i_bframe = 2;
        param.i_bframe_adaptive = 0;
        param.b_annexb = 0;
        param.b_repeat_headers = 0;
        param.i_log_level = X264_LOG_NONE;

        if (cfg.bitrate_bps > 0) {
            int kbps = std::max(50, (int)(cfg.bitrate_bps / 1000));
            param.rc.i_rc_method = X264_RC_ABR;
            param.rc.i_bitrate = kbps;
            param.rc.i_vbv_max_bitrate = (int)(kbps * 1.5);
            param.rc.i_vbv_buffer_size = kbps * 2;
        } else {
            param.rc.i_rc_method = X264_RC_CRF;
            param.rc.f_rf_constant = (float)cfg.crf;
        }

        param.vui.i_colorprim = (vi.color_primaries != AVCOL_PRI_UNSPECIFIED) ? vi.color_primaries : 1;
        param.vui.i_transfer  = (vi.color_trc != AVCOL_TRC_UNSPECIFIED) ? vi.color_trc : 1;
        param.vui.i_colmatrix = (vi.color_space != AVCOL_SPC_UNSPECIFIED) ? vi.color_space : 1;
        param.vui.b_fullrange = (vi.color_range == AVCOL_RANGE_JPEG) ? 1 : 0;
        param.i_sps_id = sps_id;

        if (cfg.preset == "ultrafast") {
            // Proven high-throughput quality tuning: CABAC + Deblock + AQ + MB-Tree + B2
            param.b_cabac = 1;
            param.b_deblocking_filter = 1;
            param.rc.b_mb_tree = 1;
            param.rc.i_lookahead = 10;
            param.rc.i_aq_mode = 1;
        } else {
            param.rc.i_lookahead = std::min(param.rc.i_lookahead, 16);
        }

        x264_param_apply_profile(&param, "high");
        enc = x264_encoder_open(&param);
        if (!enc) return false;

        x264_nal_t* nals = nullptr; int nnal = 0;
        x264_encoder_headers(enc, &nals, &nnal);
        for (int i = 0; i < nnal; i++) {
            if (nals[i].i_payload <= 4) continue;
            const uint8_t* body = nals[i].p_payload + 4;
            size_t len = (size_t)(nals[i].i_payload - 4);
            if (nals[i].i_type == NAL_SPS && len >= 4) {
                headerParts.profile = body[1]; headerParts.compat = body[2]; headerParts.level = body[3];
                headerParts.sps.emplace_back(body, body + len);
            } else if (nals[i].i_type == NAL_PPS) {
                headerParts.pps.emplace_back(body, body + len);
            }
        }
        tags.reserve(4096);
        return true;
    }

    void emit_nals(x264_nal_t* nals, int nnal, const x264_picture_t& pic_out,
                   std::vector<EncodedGop>& encoded_gops) {
        if (nnal <= 0 || pic_out.i_pts < 0 || (size_t)pic_out.i_pts >= tags.size()) return;
        const FrameTag& tag = tags[(size_t)pic_out.i_pts];
        const GopMeta& gm = gop_metas[tag.meta_idx];

        EncodedPacket ep;
        size_t tot = 0;
        for (int k = 0; k < nnal; k++) {
            if (nals[k].i_type == NAL_SPS || nals[k].i_type == NAL_PPS || nals[k].i_type == NAL_SEI) continue;
            tot += (size_t)nals[k].i_payload;
        }
        ep.data.reserve(tot);
        for (int k = 0; k < nnal; k++) {
            if (nals[k].i_type == NAL_SPS || nals[k].i_type == NAL_PPS || nals[k].i_type == NAL_SEI) continue;
            ep.data.insert(ep.data.end(), nals[k].p_payload, nals[k].p_payload + nals[k].i_payload);
        }
        ep.pts = tag.real_pts;
        int64_t rel = pic_out.i_dts - gm.base_seq;
        if (rel >= 0 && (size_t)rel < gm.pts.size()) ep.dts = gm.pts[(size_t)rel];
        else if (rel < 0) ep.dts = gm.pts.front() + rel * gm.frame_dur;
        else ep.dts = gm.pts.back() + (rel - (int64_t)gm.pts.size() + 1) * gm.frame_dur;

        ep.duration = gm.frame_dur;
        ep.flags = pic_out.b_keyframe ? AV_PKT_FLAG_KEY : 0;
        encoded_gops[tag.gop_index].pkts.push_back(std::move(ep));
    }

    void feed_gop(const ScaledGop& sg, const Geometry& g, int64_t default_dur,
                  std::vector<EncodedGop>& encoded_gops) {
        if (sg.frames.empty()) return;
        size_t meta_idx = gop_metas.size();
        GopMeta gm;
        gm.base_seq = seq;
        gm.pts.reserve(sg.frames.size());
        for (const auto& sf : sg.frames) gm.pts.push_back(sf.pts);
        gm.frame_dur = (gm.pts.size() > 1 && gm.pts.back() > gm.pts.front())
                       ? std::max<int64_t>(1, (gm.pts.back() - gm.pts.front()) / (int64_t)(gm.pts.size() - 1))
                       : default_dur;
        gop_metas.push_back(std::move(gm));

        encoded_gops[sg.gop_index].pkts.reserve(sg.frames.size());
        size_t y_bytes = g.y_bytes(), uv_bytes = g.uv_bytes();

        x264_picture_t pic_in, pic_out;
        x264_picture_init(&pic_in);
        pic_in.img.i_csp = X264_CSP_I420;
        pic_in.img.i_plane = 3;
        pic_in.img.i_stride[0] = g.dst_w;
        pic_in.img.i_stride[1] = g.dst_w / 2;
        pic_in.img.i_stride[2] = g.dst_w / 2;

        for (size_t i = 0; i < sg.frames.size(); i++) {
            int64_t s = seq++;
            tags.push_back({sg.gop_index, meta_idx, sg.frames[i].pts});
            pic_in.img.plane[0] = sg.frames[i].base;
            pic_in.img.plane[1] = sg.frames[i].base + y_bytes;
            pic_in.img.plane[2] = sg.frames[i].base + y_bytes + uv_bytes;
            pic_in.i_pts = s;
            pic_in.i_type = (i == 0 || sg.frames[i].force_key) ? X264_TYPE_IDR : X264_TYPE_AUTO;

            x264_nal_t* nals = nullptr; int nnal = 0;
            int sz = x264_encoder_encode(enc, &nals, &nnal, &pic_in, &pic_out);
            if (sz > 0) emit_nals(nals, nnal, pic_out, encoded_gops);
        }
    }

    void flush_all(std::vector<EncodedGop>& encoded_gops) {
        if (!enc) return;
        x264_picture_t pic_out;
        while (x264_encoder_delayed_frames(enc) > 0) {
            x264_nal_t* nals = nullptr; int nnal = 0;
            int sz = x264_encoder_encode(enc, &nals, &nnal, nullptr, &pic_out);
            if (sz > 0) emit_nals(nals, nnal, pic_out, encoded_gops);
            else if (sz < 0) break;
        }
    }

    ~DirectX264Worker() { if (enc) x264_encoder_close(enc); }
};

void run_x264_encoder(Pipeline& p, int sps_id) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    DirectX264Worker x264;
    if (!x264.init(p.cfg, p.geom, p.media.vinfo, sps_id)) return;
    {
        std::lock_guard<std::mutex> lk(p.hdr_mtx);
        if (p.shared_x264_parts.sps.empty()) p.shared_x264_parts = x264.headerParts;
    }

    int64_t def_dur = (p.cfg.target_fps > 0.0)
                      ? std::max<int64_t>(1, (int64_t)std::llround((double)p.media.vinfo.time_base.den / p.cfg.target_fps))
                      : p.media.vinfo.frame_dur_ticks;

    while (true) {
        ScaledGop sg;
        {
            std::unique_lock<std::mutex> lk(p.q_mtx);
            p.q_cv.wait(lk, [&]() { return !p.cpu_eq.empty() || p.all_decode_done.load(); });
            if (p.cpu_eq.empty()) { if (p.all_decode_done.load()) break; continue; }
            sg = std::move(p.cpu_eq.front());
            p.cpu_eq.pop_front();
        }
        p.q_cv.notify_all();

        x264.feed_gop(sg, p.geom, def_dur, p.encoded_gops);
        if (sg.heap_arena) p.release_arena(std::move(sg.heap_arena));
        else for (auto& sf : sg.frames) p.metal.release_i420(sf.mtl_buf);
        p.x264_gops_encoded.fetch_add(1, std::memory_order_relaxed);
    }
    x264.flush_all(p.encoded_gops);
}

} // namespace ffturbo
