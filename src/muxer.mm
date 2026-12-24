#include "types.hpp"

extern "C" {
#include <libavutil/audio_fifo.h>
#include <libavutil/channel_layout.h>
#include <libavutil/display.h>
#include <libavutil/mathematics.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswresample/swresample.h>
}

#include <cmath>
#include <cstring>
#include <thread>

namespace ffturbo {

DemuxedMedia::~DemuxedMedia() {
    for (auto* p : vpkts) av_packet_free(&p);
    for (auto* p : apkts) av_packet_free(&p);
    if (in_fmt) avformat_close_input(&in_fmt);
}

bool demux_input(const Config& cfg, DemuxedMedia& m, std::string& err, bool metadata_only) {
    if (avformat_open_input(&m.in_fmt, cfg.in_path.c_str(), nullptr, nullptr) < 0) { err = "Failed to open input: " + cfg.in_path; return false; }
    if (avformat_find_stream_info(m.in_fmt, nullptr) < 0) { err = "Failed to probe stream info"; return false; }

    for (unsigned i = 0; i < m.in_fmt->nb_streams; i++) {
        auto* par = m.in_fmt->streams[i]->codecpar;
        if (par->codec_type == AVMEDIA_TYPE_VIDEO && m.vidx < 0 && !(m.in_fmt->streams[i]->disposition & AV_DISPOSITION_ATTACHED_PIC)) m.vidx = (int)i;
        else if (par->codec_type == AVMEDIA_TYPE_AUDIO && (cfg.probe || cfg.audio != AudioMode::None)) m.aidxs.push_back((int)i);
    }
    if (m.vidx < 0) { err = "No video stream found"; return false; }

    AVStream* vs = m.in_fmt->streams[m.vidx];
    AVCodecParameters* vpar = vs->codecpar;
    m.vinfo.width = vpar->width; m.vinfo.height = vpar->height; m.vinfo.codec_id = vpar->codec_id;
    AVRational orig_tb = vs->time_base;
    bool rescale_tb = (orig_tb.num > 1);
    m.vinfo.time_base = rescale_tb ? AVRational{1, orig_tb.den} : orig_tb;
    m.vinfo.fps = (vs->avg_frame_rate.num > 0 && vs->avg_frame_rate.den > 0) ? vs->avg_frame_rate
                  : ((vs->r_frame_rate.num > 0 && vs->r_frame_rate.den > 0) ? vs->r_frame_rate : AVRational{30, 1});
    m.vinfo.color_primaries = vpar->color_primaries; m.vinfo.color_trc = vpar->color_trc;
    m.vinfo.color_space = vpar->color_space; m.vinfo.color_range = vpar->color_range;
    const AVPixFmtDescriptor* pdesc = av_pix_fmt_desc_get((AVPixelFormat)vpar->format);
    m.vinfo.bit_depth = (pdesc && pdesc->nb_components > 0) ? pdesc->comp[0].depth : 8;
    m.vinfo.bitrate_bps = (vpar->bit_rate > 0) ? vpar->bit_rate : std::max<int64_t>(0, m.in_fmt->bit_rate);
    m.vinfo.smart_cut_ready = (vpar->codec_id == AV_CODEC_ID_H264 && vpar->extradata_size >= 7 && vpar->extradata[0] == 1 &&
                               (vpar->format == AV_PIX_FMT_YUV420P || vpar->format == AV_PIX_FMT_YUVJ420P));

    if (const AVPacketSideData* sd = av_packet_side_data_get(vpar->coded_side_data, vpar->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX)) {
        if (sd->size >= 36) {
            memcpy(m.vinfo.display_matrix, sd->data, 36);
            m.vinfo.has_display_matrix = true;
            double rot = av_display_rotation_get((const int32_t*)m.vinfo.display_matrix);
            if (std::isfinite(rot)) { int r = (int)std::llround(rot); m.vinfo.rotation_deg = (r == 0) ? 0 : r; }
        }
    }

    // Each GOP becomes a work unit that opens with a keyframe, so merge short ones (ProRes: 1 frame) up to ~1s unless they may be copied
    bool may_copy = cfg.probe || cfg.fast_cut || (cfg.has_edits() && !cfg.wants_reencode() && m.vinfo.smart_cut_ready);
    size_t min_gop = may_copy ? 1 : (size_t)std::max(1.0, av_q2d(m.vinfo.fps));
    size_t vcount = 0;
    int64_t first_dur = 0, key_pts = AV_NOPTS_VALUE;
    AVPacket* pkt = av_packet_alloc();
    while (av_read_frame(m.in_fmt, pkt) >= 0) {
        if (pkt->stream_index == m.vidx) {
            if (rescale_tb) av_packet_rescale_ts(pkt, orig_tb, m.vinfo.time_base);
            if (vcount == 0 && pkt->duration > 0) first_dur = pkt->duration;
            if ((pkt->flags & AV_PKT_FLAG_KEY) && vcount > 0 && vcount - m.gops.back().start_idx >= min_gop) {
                m.gops.back().end_idx = vcount;
                m.gops.push_back({m.gops.size(), vcount, 0, vcount, INT64_MAX, INT64_MIN, 0, 0, GopAction::Reencode, -1, true});
                key_pts = AV_NOPTS_VALUE;
            } else if (vcount == 0) {
                m.gops.push_back({0, 0, 0, 0, INT64_MAX, INT64_MIN, 0, 0, GopAction::Reencode, -1, true});
            }
            auto& g = m.gops.back();
            int64_t pts = (pkt->pts != AV_NOPTS_VALUE) ? pkt->pts : pkt->dts;
            if (g.start_idx == vcount) key_pts = pts;
            if (pts != AV_NOPTS_VALUE) {
                g.start_pts = std::min(g.start_pts, pts);
                g.end_pts   = std::max(g.end_pts, pts);
                if (key_pts != AV_NOPTS_VALUE && pts < key_pts) g.closed_gop = false;
            }
            // Not shown: frames hidden by an edit list, and open-GOP frames whose references precede the file
            g.shown += !(pkt->flags & AV_PKT_FLAG_DISCARD) && !(g.index == 0 && pts < key_pts);
            if (!metadata_only) m.vpkts.push_back(av_packet_clone(pkt));
            vcount++;
        } else if (!metadata_only) {
            for (int ai : m.aidxs) if (pkt->stream_index == ai) { m.apkts.push_back(av_packet_clone(pkt)); break; }
        }
        av_packet_unref(pkt);
    }
    av_packet_free(&pkt);
    if (vcount == 0) { err = "No video frames found"; return false; }
    m.gops.back().end_idx = vcount;
    m.vinfo.total_frames = (int64_t)vcount;

    int64_t est = (first_dur > 0) ? first_dur : av_rescale_q(1, av_inv_q(m.vinfo.fps), m.vinfo.time_base);
    m.vinfo.frame_dur_ticks = std::max<int64_t>(1, est);
    m.vinfo.max_gop_frames = 0;

    int64_t min_first = INT64_MAX;
    for (auto& g : m.gops) {
        size_t len = g.end_idx - g.start_idx;
        m.vinfo.max_gop_frames = std::max(m.vinfo.max_gop_frames, len);
        g.start_pts = (g.start_pts == INT64_MAX) ? (int64_t)g.frame_offset * m.vinfo.frame_dur_ticks : g.start_pts;
        g.end_pts   = (g.end_pts == INT64_MIN)   ? g.start_pts + (int64_t)len * m.vinfo.frame_dur_ticks : g.end_pts + m.vinfo.frame_dur_ticks;
        min_first = std::min(min_first, g.start_pts);
    }
    m.vinfo.first_pts = (min_first == INT64_MAX) ? 0 : min_first;

    int64_t max_end_us = 0;
    for (auto& g : m.gops) {
        g.start_us = av_rescale_q(g.start_pts - m.vinfo.first_pts, m.vinfo.time_base, {1, 1000000});
        g.end_us   = av_rescale_q(g.end_pts   - m.vinfo.first_pts, m.vinfo.time_base, {1, 1000000});
        max_end_us = std::max(max_end_us, g.end_us);
    }
    m.vinfo.duration_us = max_end_us;
    return true;
}

void populate_copied_gops(const DemuxedMedia& m, const Timeline& tl, std::vector<EncodedGop>& encoded_gops) {
    for (const auto& g : m.gops) {
        if (g.action != GopAction::Copy || g.copy_seg < 0) continue;
        const KeepRange& kr = tl.keep[(size_t)g.copy_seg];
        int64_t shift_ticks = av_rescale_q(kr.out_offset_us - kr.start_us, {1, 1000000}, m.vinfo.time_base);
        auto& eg = encoded_gops[g.index];
        eg.copied = true;
        eg.pkts.reserve(g.end_idx - g.start_idx);
        for (size_t i = g.start_idx; i < g.end_idx; i++) {
            AVPacket* vp = m.vpkts[i];
            EncodedPacket ep;
            ep.data.assign(vp->data, vp->data + vp->size);
            int64_t pts = (vp->pts != AV_NOPTS_VALUE) ? vp->pts : vp->dts;
            int64_t dts = (vp->dts != AV_NOPTS_VALUE) ? vp->dts : pts;
            ep.pts = (pts - m.vinfo.first_pts) + shift_ticks;
            ep.dts = (dts - m.vinfo.first_pts) + shift_ticks;
            ep.duration = (vp->duration > 0) ? vp->duration : m.vinfo.frame_dur_ticks;
            ep.flags = (vp->flags & AV_PKT_FLAG_KEY) ? AV_PKT_FLAG_KEY : 0;
            eg.pkts.push_back(std::move(ep));
        }
    }
}

static AVCodecContext* open_aac_encoder(const AVCodecParameters* par) {
    const AVCodec* enc = avcodec_find_encoder_by_name("aac_at");
    if (!enc) enc = avcodec_find_encoder(AV_CODEC_ID_AAC);
    if (!enc) return nullptr;
    AVCodecContext* ctx = avcodec_alloc_context3(enc);
    ctx->sample_rate = par->sample_rate > 0 ? par->sample_rate : 48000;
    av_channel_layout_copy(&ctx->ch_layout, &par->ch_layout);
    if (ctx->ch_layout.nb_channels <= 0) av_channel_layout_default(&ctx->ch_layout, 2);
    const enum AVSampleFormat* fmts = nullptr; int n = 0;
    ctx->sample_fmt = (avcodec_get_supported_config(ctx, enc, AV_CODEC_CONFIG_SAMPLE_FORMAT, 0, (const void**)&fmts, &n) >= 0 && fmts && n > 0)
                      ? fmts[0] : AV_SAMPLE_FMT_FLTP;
    ctx->bit_rate = 192000;
    ctx->time_base = {1, ctx->sample_rate};
    ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    if (avcodec_open2(ctx, enc, nullptr) < 0) { avcodec_free_context(&ctx); return nullptr; }
    return ctx;
}

static void apply_audio_fade(uint8_t** data, AVSampleFormat fmt, int ch, int off, int len,
                             int64_t pos0, int64_t s0, int64_t s1, int fade_n, bool fade_in, bool fade_out) {
    if ((!fade_in && !fade_out) || fade_n <= 0) return;
    bool planar = av_sample_fmt_is_planar(fmt);
    for (int i = 0; i < len; i++) {
        int64_t p = pos0 + i;
        float g = 1.0f;
        if (fade_in  && p < s0 + fade_n) g = std::min(g, (float)(p - s0) / (float)fade_n);
        if (fade_out && p >= s1 - fade_n) g = std::min(g, (float)(s1 - 1 - p) / (float)fade_n);
        if (g >= 0.9999f) continue;
        g = std::clamp(g, 0.0f, 1.0f);
        int idx = off + i;
        if (fmt == AV_SAMPLE_FMT_S16) {
            int16_t* s = (int16_t*)data[0] + idx * ch;
            for (int c = 0; c < ch; c++) s[c] = (int16_t)std::lrint(s[c] * g);
        } else if (fmt == AV_SAMPLE_FMT_FLTP) {
            for (int c = 0; c < ch; c++) ((float*)data[c])[idx] *= g;
        } else if (fmt == AV_SAMPLE_FMT_FLT) {
            float* s = (float*)data[0] + idx * ch;
            for (int c = 0; c < ch; c++) s[c] *= g;
        } else if (planar && fmt == AV_SAMPLE_FMT_S16P) {
            for (int c = 0; c < ch; c++) ((int16_t*)data[c])[idx] = (int16_t)std::lrint(((int16_t*)data[c])[idx] * g);
        }
    }
}

static std::unique_ptr<EncodedAudio> transcode_one_audio(const DemuxedMedia& m, const Timeline& tl, int in_idx) {
    AVStream* inS = m.in_fmt->streams[in_idx];
    const AVCodec* dec = avcodec_find_decoder(inS->codecpar->codec_id);
    if (!dec) return nullptr;
    AVCodecContext* dctx = avcodec_alloc_context3(dec);
    avcodec_parameters_to_context(dctx, inS->codecpar);
    AVCodecContext* ectx = (avcodec_open2(dctx, dec, nullptr) == 0) ? open_aac_encoder(inS->codecpar) : nullptr;
    if (!ectx) { avcodec_free_context(&dctx); return nullptr; }

    auto res = std::make_unique<EncodedAudio>();
    res->in_stream = in_idx;
    res->time_base = ectx->time_base;
    res->par = avcodec_parameters_alloc();
    avcodec_parameters_from_context(res->par, ectx);

    SwrContext* swr = nullptr;
    swr_alloc_set_opts2(&swr, &ectx->ch_layout, ectx->sample_fmt, ectx->sample_rate,
                        &dctx->ch_layout, dctx->sample_fmt, dctx->sample_rate, 0, nullptr);
    swr_init(swr);

    int ch = ectx->ch_layout.nb_channels;
    bool planar = av_sample_fmt_is_planar(ectx->sample_fmt);
    int bps = av_get_bytes_per_sample(ectx->sample_fmt) * (planar ? 1 : ch);
    int planes = planar ? ch : 1;
    int fade_n = std::max(1, (ectx->sample_rate * 3) / 1000);

    struct SampRange { int64_t s0, s1; bool fade_in, fade_out; };
    std::vector<SampRange> sranges;
    if (tl.active) {
        for (size_t i = 0; i < tl.keep.size(); i++) {
            int64_t s0 = (int64_t)std::llround((double)tl.keep[i].start_us * ectx->sample_rate / 1e6);
            int64_t s1 = (int64_t)std::llround((double)tl.keep[i].end_us   * ectx->sample_rate / 1e6);
            sranges.push_back({s0, s1, i > 0, i + 1 < tl.keep.size()});
        }
    }

    int64_t vfirst_us = av_rescale_q(m.vinfo.first_pts, m.vinfo.time_base, {1, 1000000});
    int64_t in_sample_pos = 0, next_pts = 0;
    bool pos_init = false;

    AVAudioFifo* fifo = av_audio_fifo_alloc(ectx->sample_fmt, ch, 4096);
    AVFrame *df = av_frame_alloc(), *ef = av_frame_alloc();
    AVPacket* op = av_packet_alloc();
    int fsize = ectx->frame_size > 0 ? ectx->frame_size : 1024;
    uint8_t** scratch = nullptr; int scratch_cap = 0, scratch_ls = 0;

    auto drain_enc = [&]() {
        while (avcodec_receive_packet(ectx, op) == 0) {
            EncodedPacket ep;
            ep.data.assign(op->data, op->data + op->size);
            ep.pts = op->pts; ep.dts = op->dts; ep.duration = op->duration; ep.flags = op->flags;
            res->pkts.push_back(std::move(ep));
            av_packet_unref(op);
        }
    };
    auto flush_fifo = [&](bool flush_all) {
        while (av_audio_fifo_size(fifo) >= fsize || (flush_all && av_audio_fifo_size(fifo) > 0)) {
            int n = std::min(fsize, av_audio_fifo_size(fifo));
            av_frame_unref(ef);
            ef->nb_samples = n; ef->format = ectx->sample_fmt; ef->sample_rate = ectx->sample_rate;
            av_channel_layout_copy(&ef->ch_layout, &ectx->ch_layout);
            av_frame_get_buffer(ef, 0);
            av_audio_fifo_read(fifo, (void**)ef->data, n);
            ef->pts = next_pts; next_pts += n;
            avcodec_send_frame(ectx, ef);
            drain_enc();
        }
    };
    auto drain_dec = [&]() {
        while (avcodec_receive_frame(dctx, df) == 0) {
            if (!pos_init) {
                pos_init = true;
                if (df->pts != AV_NOPTS_VALUE) {
                    int64_t df_us = av_rescale_q(df->pts, inS->time_base, {1, 1000000}) - vfirst_us;
                    in_sample_pos = (int64_t)std::llround((double)df_us * ectx->sample_rate / 1e6);
                }
            }
            int out_n = swr_get_out_samples(swr, df->nb_samples);
            if (out_n > scratch_cap) {
                if (scratch) { av_freep(&scratch[0]); av_freep(&scratch); }
                scratch_cap = std::max(out_n, 4096);
                av_samples_alloc_array_and_samples(&scratch, &scratch_ls, ch, scratch_cap, ectx->sample_fmt, 0);
            }
            int got = swr_convert(swr, scratch, scratch_cap, (const uint8_t**)df->extended_data, df->nb_samples);
            if (got > 0) {
                if (!tl.active) {
                    av_audio_fifo_write(fifo, (void**)scratch, got);
                } else {
                    int64_t b0 = in_sample_pos, b1 = in_sample_pos + got;
                    for (const auto& sr : sranges) {
                        int64_t o0 = std::max(b0, sr.s0), o1 = std::min(b1, sr.s1);
                        if (o1 <= o0) continue;
                        int off = (int)(o0 - b0), len = (int)(o1 - o0);
                        apply_audio_fade(scratch, ectx->sample_fmt, ch, off, len, o0, sr.s0, sr.s1, fade_n, sr.fade_in, sr.fade_out);
                        std::vector<void*> ptrs((size_t)planes);
                        for (int p = 0; p < planes; p++) ptrs[(size_t)p] = scratch[p] + (size_t)off * bps;
                        av_audio_fifo_write(fifo, ptrs.data(), len);
                    }
                }
                in_sample_pos += got;
            }
            flush_fifo(false);
        }
    };

    for (AVPacket* ap : m.apkts) if (ap->stream_index == in_idx) { avcodec_send_packet(dctx, ap); drain_dec(); }
    avcodec_send_packet(dctx, nullptr); drain_dec();
    flush_fifo(true);
    avcodec_send_frame(ectx, nullptr); drain_enc();

    if (scratch) { av_freep(&scratch[0]); av_freep(&scratch); }
    av_packet_free(&op); av_frame_free(&df); av_frame_free(&ef);
    av_audio_fifo_free(fifo); swr_free(&swr);
    avcodec_free_context(&dctx); avcodec_free_context(&ectx);
    return res;
}

std::vector<std::unique_ptr<EncodedAudio>> transcode_audio_tracks(const Config& cfg, const DemuxedMedia& m, const Timeline& tl) {
    const AVOutputFormat* mp4_fmt = av_guess_format("mp4", nullptr, nullptr);
    std::vector<int> need;
    for (int ai : m.aidxs) {
        bool copy_ok = (cfg.audio == AudioMode::Copy) && mp4_fmt &&
                       (avformat_query_codec(mp4_fmt, m.in_fmt->streams[ai]->codecpar->codec_id, FF_COMPLIANCE_NORMAL) == 1);
        if (!copy_ok) need.push_back(ai);
    }
    std::vector<std::unique_ptr<EncodedAudio>> out(need.size());
    std::vector<std::thread> ths;
    ths.reserve(need.size());
    for (size_t i = 0; i < need.size(); i++) {
        ths.emplace_back([&, i]() { out[i] = transcode_one_audio(m, tl, need[i]); });
    }
    for (auto& t : ths) t.join();
    return out;
}

bool mux_output(const Config& cfg, const DemuxedMedia& m, const Geometry& g, const Timeline& tl,
                const std::vector<EncodedGop>& encoded_gops, const AvccParts& x264_parts,
                const std::vector<std::unique_ptr<EncodedAudio>>& encoded_audio,
                int64_t& total_vframes, std::string& err) {
    AVFormatContext* outFmt = nullptr;
    if (avformat_alloc_output_context2(&outFmt, nullptr, "mp4", cfg.out_path.c_str()) < 0 || !outFmt) {
        err = "Failed to allocate MP4 output context"; return false;
    }

    AVStream* inV = m.in_fmt->streams[m.vidx];
    AVStream* outV = avformat_new_stream(outFmt, nullptr);
    outV->time_base = m.vinfo.time_base;
    AVRational out_fps = (cfg.target_fps > 0) ? av_d2q(cfg.target_fps, 100000) : m.vinfo.fps;
    outV->avg_frame_rate = outV->r_frame_rate = out_fps;

    if (tl.stream_copy_only) {
        avcodec_parameters_copy(outV->codecpar, inV->codecpar);
        if (outV->codecpar->codec_id == AV_CODEC_ID_HEVC) outV->codecpar->codec_tag = MKTAG('h','v','c','1');
        else if (outV->codecpar->codec_id == AV_CODEC_ID_H264) outV->codecpar->codec_tag = MKTAG('a','v','c','1');
        else outV->codecpar->codec_tag = 0;
    } else {
        auto* cp = outV->codecpar;
        cp->codec_type = AVMEDIA_TYPE_VIDEO;
        cp->codec_id   = (cfg.codec == OutCodec::HEVC) ? AV_CODEC_ID_HEVC : AV_CODEC_ID_H264;
        cp->codec_tag  = (cfg.codec == OutCodec::HEVC) ? MKTAG('h','v','c','1') : MKTAG('a','v','c','1');
        cp->width = g.dst_w; cp->height = g.dst_h; cp->format = AV_PIX_FMT_YUV420P;
        cp->color_primaries = (AVColorPrimaries)m.vinfo.color_primaries;
        cp->color_trc       = (AVColorTransferCharacteristic)m.vinfo.color_trc;
        cp->color_space     = (AVColorSpace)m.vinfo.color_space;
        cp->color_range     = (AVColorRange)m.vinfo.color_range;

        if (m.vinfo.has_display_matrix && !g.explicit_aspect) {
            if (AVPacketSideData* sd = av_packet_side_data_new(&cp->coded_side_data, &cp->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX, 36, 0))
                memcpy(sd->data, m.vinfo.display_matrix, 36);
        }

        std::vector<uint8_t> extradata;
        if (cfg.codec == OutCodec::HEVC) {
            for (const auto& eg : encoded_gops) if (!eg.extradata.empty()) { extradata = eg.extradata; break; }
        } else {
            AvccParts primary_parts;
            if (tl.smart_passthrough && inV->codecpar->extradata_size >= 7) {
                primary_parts = parse_avcc(std::vector<uint8_t>(inV->codecpar->extradata, inV->codecpar->extradata + inV->codecpar->extradata_size));
            } else {
                for (const auto& eg : encoded_gops) if (eg.from_vt && !eg.extradata.empty()) { primary_parts = parse_avcc(eg.extradata); break; }
            }
            extradata = build_avcc_box(primary_parts, x264_parts);
        }
        if (!extradata.empty()) {
            cp->extradata = (uint8_t*)av_mallocz(extradata.size() + AV_INPUT_BUFFER_PADDING_SIZE);
            memcpy(cp->extradata, extradata.data(), extradata.size());
            cp->extradata_size = (int)extradata.size();
        }
    }

    std::vector<int> in_to_out(m.in_fmt->nb_streams, -1);
    std::vector<const EncodedAudio*> enc_audio_map(m.in_fmt->nb_streams, nullptr);
    for (const auto& ea : encoded_audio) if (ea && ea->in_stream >= 0) enc_audio_map[(size_t)ea->in_stream] = ea.get();
    in_to_out[m.vidx] = outV->index;

    for (int ai : m.aidxs) {
        AVStream *inA = m.in_fmt->streams[ai], *outA = avformat_new_stream(outFmt, nullptr);
        if (enc_audio_map[(size_t)ai]) {
            avcodec_parameters_copy(outA->codecpar, enc_audio_map[(size_t)ai]->par);
            outA->time_base = enc_audio_map[(size_t)ai]->time_base;
        } else {
            avcodec_parameters_copy(outA->codecpar, inA->codecpar);
            outA->codecpar->codec_tag = 0; outA->time_base = inA->time_base;
        }
        in_to_out[ai] = outA->index;
    }

    if (avio_open(&outFmt->pb, cfg.out_path.c_str(), AVIO_FLAG_WRITE) < 0) {
        avformat_free_context(outFmt); err = "Failed to open output: " + cfg.out_path; return false;
    }

    int64_t total_pkts = (int64_t)m.apkts.size();
    for (const auto& eg : encoded_gops) total_pkts += (int64_t)eg.pkts.size();
    AVDictionary* muxOpts = nullptr;
    av_dict_set(&muxOpts, "movflags", "+faststart", 0);
    av_dict_set_int(&muxOpts, "reserved_moov_size", std::clamp<int64_t>(total_pkts * 64, 512 * 1024, 16 * 1024 * 1024), 0);
    int hdrErr = avformat_write_header(outFmt, &muxOpts);
    av_dict_free(&muxOpts);
    if (hdrErr < 0) { avio_closep(&outFmt->pb); avformat_free_context(outFmt); err = "write_header failed"; return false; }

    AVPacket* outPkt = av_packet_alloc();
    total_vframes = 0;
    int64_t last_vdts = INT64_MIN;
    for (const auto& eg : encoded_gops) {
        for (const auto& ep : eg.pkts) {
            av_new_packet(outPkt, (int)ep.data.size());
            memcpy(outPkt->data, ep.data.data(), ep.data.size());
            outPkt->stream_index = outV->index;
            int64_t dts = (last_vdts != INT64_MIN && ep.dts <= last_vdts) ? last_vdts + 1 : ep.dts;
            last_vdts = dts;
            outPkt->pts = av_rescale_q(std::max(ep.pts, dts), m.vinfo.time_base, outV->time_base);
            outPkt->dts = av_rescale_q(dts, m.vinfo.time_base, outV->time_base);
            outPkt->duration = av_rescale_q(ep.duration, m.vinfo.time_base, outV->time_base);
            outPkt->flags = ep.flags;
            av_interleaved_write_frame(outFmt, outPkt);
            av_packet_unref(outPkt);
            total_vframes++;
        }
    }

    int64_t vfirst_us = av_rescale_q(m.vinfo.first_pts, m.vinfo.time_base, {1, 1000000});
    std::vector<int64_t> last_adts(m.in_fmt->nb_streams, INT64_MIN);
    for (AVPacket* ap : m.apkts) {
        int ai = ap->stream_index;
        if (enc_audio_map[(size_t)ai] || in_to_out[ai] < 0) continue;
        AVStream *inS = m.in_fmt->streams[ai], *outS = outFmt->streams[in_to_out[ai]];
        av_packet_ref(outPkt, ap);
        outPkt->stream_index = in_to_out[ai];
        if (tl.active) {
            int64_t pts = (ap->pts != AV_NOPTS_VALUE) ? ap->pts : ap->dts;
            int64_t rel_us = av_rescale_q(pts, inS->time_base, {1, 1000000}) - vfirst_us;
            int64_t out_us = 0;
            if (tl.map_us(rel_us, out_us) < 0) { av_packet_unref(outPkt); continue; }
            int64_t t = av_rescale_q(out_us, {1, 1000000}, outS->time_base);
            if (last_adts[ai] != INT64_MIN && t <= last_adts[ai]) t = last_adts[ai] + 1;
            last_adts[ai] = t;
            outPkt->pts = outPkt->dts = t;
            outPkt->duration = av_rescale_q(ap->duration, inS->time_base, outS->time_base);
        } else {
            av_packet_rescale_ts(outPkt, inS->time_base, outS->time_base);
        }
        outPkt->pos = -1;
        av_interleaved_write_frame(outFmt, outPkt);
        av_packet_unref(outPkt);
    }
    for (const auto& ea : encoded_audio) {
        if (!ea || in_to_out[(size_t)ea->in_stream] < 0) continue;
        AVStream* outS = outFmt->streams[in_to_out[(size_t)ea->in_stream]];
        for (const auto& ep : ea->pkts) {
            av_new_packet(outPkt, (int)ep.data.size());
            memcpy(outPkt->data, ep.data.data(), ep.data.size());
            outPkt->stream_index = outS->index;
            outPkt->pts = av_rescale_q(ep.pts, ea->time_base, outS->time_base);
            outPkt->dts = av_rescale_q(ep.dts, ea->time_base, outS->time_base);
            outPkt->duration = av_rescale_q(ep.duration, ea->time_base, outS->time_base);
            outPkt->flags = ep.flags;
            av_interleaved_write_frame(outFmt, outPkt);
            av_packet_unref(outPkt);
        }
    }

    av_packet_free(&outPkt);
    int trailer = av_write_trailer(outFmt), closed = avio_closep(&outFmt->pb); // closing reports any earlier write error
    avformat_free_context(outFmt);
    if (trailer >= 0 && closed >= 0) return true;
    err = "Failed to write " + cfg.out_path + " (disk full?)";
    return false;
}

} // namespace ffturbo
