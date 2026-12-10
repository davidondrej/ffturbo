#include "types.hpp"

extern "C" {
#include <libavutil/audio_fifo.h>
#include <libavutil/channel_layout.h>
#include <libavutil/mathematics.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
}

#include <cstring>

namespace ffturbo {

DemuxedMedia::~DemuxedMedia() {
    for (auto* p : vpkts) av_packet_free(&p);
    for (auto* p : apkts) av_packet_free(&p);
    if (in_fmt) avformat_close_input(&in_fmt);
}

bool demux_input(const Config& cfg, DemuxedMedia& m, std::string& err) {
    if (avformat_open_input(&m.in_fmt, cfg.in_path.c_str(), nullptr, nullptr) < 0) { err = "Failed to open input: " + cfg.in_path; return false; }
    if (avformat_find_stream_info(m.in_fmt, nullptr) < 0) { err = "Failed to probe stream info"; return false; }

    for (unsigned i = 0; i < m.in_fmt->nb_streams; i++) {
        auto* par = m.in_fmt->streams[i]->codecpar;
        if (par->codec_type == AVMEDIA_TYPE_VIDEO && m.vidx < 0 && !(m.in_fmt->streams[i]->disposition & AV_DISPOSITION_ATTACHED_PIC)) m.vidx = (int)i;
        else if (par->codec_type == AVMEDIA_TYPE_AUDIO && cfg.audio != AudioMode::None) m.aidxs.push_back((int)i);
    }
    if (m.vidx < 0) { err = "No video stream found"; return false; }

    AVStream* vs = m.in_fmt->streams[m.vidx];
    AVCodecParameters* vpar = vs->codecpar;
    m.vinfo.width = vpar->width; m.vinfo.height = vpar->height; m.vinfo.codec_id = vpar->codec_id;
    m.vinfo.time_base = vs->time_base;
    m.vinfo.fps = (vs->avg_frame_rate.num > 0 && vs->avg_frame_rate.den > 0) ? vs->avg_frame_rate
                  : ((vs->r_frame_rate.num > 0 && vs->r_frame_rate.den > 0) ? vs->r_frame_rate : AVRational{30, 1});
    m.vinfo.color_primaries = vpar->color_primaries; m.vinfo.color_trc = vpar->color_trc;
    m.vinfo.color_space = vpar->color_space; m.vinfo.color_range = vpar->color_range;

    if (const AVPacketSideData* sd = av_packet_side_data_get(vpar->coded_side_data, vpar->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX)) {
        if (sd->size >= 36) { memcpy(m.vinfo.display_matrix, sd->data, 36); m.vinfo.has_display_matrix = true; }
    }

    AVPacket* pkt = av_packet_alloc();
    while (av_read_frame(m.in_fmt, pkt) >= 0) {
        if (pkt->stream_index == m.vidx) {
            if ((pkt->flags & AV_PKT_FLAG_KEY) && !m.vpkts.empty()) {
                m.gops.back().end_idx = m.vpkts.size();
                m.gops.push_back({m.gops.size(), m.vpkts.size(), 0, m.vpkts.size(), 0, 0});
            } else if (m.vpkts.empty()) m.gops.push_back({0, 0, 0, 0, 0, 0});
            m.vpkts.push_back(av_packet_clone(pkt));
        } else {
            for (int ai : m.aidxs) if (pkt->stream_index == ai) { m.apkts.push_back(av_packet_clone(pkt)); break; }
        }
        av_packet_unref(pkt);
    }
    av_packet_free(&pkt);
    if (m.vpkts.empty()) { err = "No video frames found"; return false; }
    m.gops.back().end_idx = m.vpkts.size();

    if (m.vinfo.time_base.num > 1) {
        AVRational norm{1, m.vinfo.time_base.den};
        for (AVPacket* vp : m.vpkts) av_packet_rescale_ts(vp, m.vinfo.time_base, norm);
        m.vinfo.time_base = norm;
    }

    int64_t est = (m.vpkts[0]->duration > 0) ? m.vpkts[0]->duration : av_rescale_q(1, av_inv_q(m.vinfo.fps), m.vinfo.time_base);
    m.vinfo.frame_dur_ticks = std::max<int64_t>(1, est);
    m.vinfo.max_gop_frames = 0;

    int64_t min_first = INT64_MAX;
    for (auto& g : m.gops) {
        size_t len = g.end_idx - g.start_idx;
        m.vinfo.max_gop_frames = std::max(m.vinfo.max_gop_frames, len);
        int64_t lo = INT64_MAX, hi = INT64_MIN;
        for (size_t i = g.start_idx; i < g.end_idx; i++) {
            int64_t pts = (m.vpkts[i]->pts != AV_NOPTS_VALUE) ? m.vpkts[i]->pts : m.vpkts[i]->dts;
            if (pts != AV_NOPTS_VALUE) { lo = std::min(lo, pts); hi = std::max(hi, pts); }
        }
        g.start_pts = (lo == INT64_MAX) ? (int64_t)g.frame_offset * m.vinfo.frame_dur_ticks : lo;
        g.end_pts   = (hi == INT64_MIN) ? g.start_pts + (int64_t)len * m.vinfo.frame_dur_ticks : hi + m.vinfo.frame_dur_ticks;
        min_first = std::min(min_first, g.start_pts);
    }
    m.vinfo.first_pts = (min_first == INT64_MAX) ? 0 : min_first;
    return true;
}

static AVCodecContext* open_aac_encoder(AVFormatContext* outFmt, const AVCodecParameters* par) {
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
    if (outFmt->oformat->flags & AVFMT_GLOBALHEADER) ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    if (avcodec_open2(ctx, enc, nullptr) < 0) { avcodec_free_context(&ctx); return nullptr; }
    return ctx;
}

static void transcode_audio_stream(AVFormatContext* outFmt, AVStream* inS, AVStream* outS,
                                   const std::vector<AVPacket*>& apkts, int in_idx) {
    const AVCodec* dec = avcodec_find_decoder(inS->codecpar->codec_id);
    if (!dec) return;
    AVCodecContext* dctx = avcodec_alloc_context3(dec);
    avcodec_parameters_to_context(dctx, inS->codecpar);
    AVCodecContext* ectx = (avcodec_open2(dctx, dec, nullptr) == 0) ? open_aac_encoder(outFmt, inS->codecpar) : nullptr;
    if (!ectx) { avcodec_free_context(&dctx); return; }

    SwrContext* swr = nullptr;
    swr_alloc_set_opts2(&swr, &ectx->ch_layout, ectx->sample_fmt, ectx->sample_rate,
                        &dctx->ch_layout, dctx->sample_fmt, dctx->sample_rate, 0, nullptr);
    swr_init(swr);
    AVAudioFifo* fifo = av_audio_fifo_alloc(ectx->sample_fmt, ectx->ch_layout.nb_channels, 4096);
    AVFrame *df = av_frame_alloc(), *ef = av_frame_alloc();
    AVPacket* op = av_packet_alloc();
    int fsize = ectx->frame_size > 0 ? ectx->frame_size : 1024;
    int64_t next_pts = 0;

    auto drain_enc = [&]() {
        while (avcodec_receive_packet(ectx, op) == 0) {
            op->stream_index = outS->index;
            av_packet_rescale_ts(op, ectx->time_base, outS->time_base);
            op->pos = -1;
            av_interleaved_write_frame(outFmt, op);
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
            int out_n = swr_get_out_samples(swr, df->nb_samples);
            uint8_t** tmp = nullptr; int ls = 0;
            av_samples_alloc_array_and_samples(&tmp, &ls, ectx->ch_layout.nb_channels, out_n, ectx->sample_fmt, 0);
            int got = swr_convert(swr, tmp, out_n, (const uint8_t**)df->extended_data, df->nb_samples);
            if (got > 0) av_audio_fifo_write(fifo, (void**)tmp, got);
            if (tmp) { av_freep(&tmp[0]); av_freep(&tmp); }
            flush_fifo(false);
        }
    };

    for (AVPacket* ap : apkts) if (ap->stream_index == in_idx) { avcodec_send_packet(dctx, ap); drain_dec(); }
    avcodec_send_packet(dctx, nullptr); drain_dec();
    flush_fifo(true);
    avcodec_send_frame(ectx, nullptr); drain_enc();

    av_packet_free(&op); av_frame_free(&df); av_frame_free(&ef);
    av_audio_fifo_free(fifo); swr_free(&swr);
    avcodec_free_context(&dctx); avcodec_free_context(&ectx);
}

bool mux_output(const Config& cfg, const DemuxedMedia& m, const Geometry& g,
                const std::vector<EncodedGop>& encoded_gops, const AvccParts& x264_parts,
                int64_t& total_vframes, std::string& err) {
    AVFormatContext* outFmt = nullptr;
    if (avformat_alloc_output_context2(&outFmt, nullptr, "mp4", cfg.out_path.c_str()) < 0 || !outFmt) {
        err = "Failed to allocate MP4 output context"; return false;
    }

    AVStream* outV = avformat_new_stream(outFmt, nullptr);
    outV->time_base = m.vinfo.time_base;
    AVRational out_fps = (cfg.target_fps > 0) ? av_d2q(cfg.target_fps, 100000) : m.vinfo.fps;
    outV->avg_frame_rate = outV->r_frame_rate = out_fps;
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
        AvccParts vt_parts;
        for (const auto& eg : encoded_gops) if (eg.from_vt && !eg.extradata.empty()) { vt_parts = parse_avcc(eg.extradata); break; }
        extradata = build_avcc_box(vt_parts, x264_parts);
    }
    if (!extradata.empty()) {
        cp->extradata = (uint8_t*)av_mallocz(extradata.size() + AV_INPUT_BUFFER_PADDING_SIZE);
        memcpy(cp->extradata, extradata.data(), extradata.size());
        cp->extradata_size = (int)extradata.size();
    }

    std::vector<int> in_to_out(m.in_fmt->nb_streams, -1);
    std::vector<bool> reencode_audio(m.in_fmt->nb_streams, false);
    in_to_out[m.vidx] = outV->index;

    for (int ai : m.aidxs) {
        AVStream *inA = m.in_fmt->streams[ai], *outA = avformat_new_stream(outFmt, nullptr);
        bool copy_ok = (cfg.audio == AudioMode::Copy) &&
                       (avformat_query_codec(outFmt->oformat, inA->codecpar->codec_id, FF_COMPLIANCE_NORMAL) == 1);
        if (copy_ok) {
            avcodec_parameters_copy(outA->codecpar, inA->codecpar);
            outA->codecpar->codec_tag = 0; outA->time_base = inA->time_base;
        } else {
            reencode_audio[ai] = true;
            if (AVCodecContext* tmp = open_aac_encoder(outFmt, inA->codecpar)) {
                avcodec_parameters_from_context(outA->codecpar, tmp);
                outA->time_base = tmp->time_base;
                avcodec_free_context(&tmp);
            }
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
    for (AVPacket* ap : m.apkts) {
        if (reencode_audio[ap->stream_index] || in_to_out[ap->stream_index] < 0) continue;
        av_packet_ref(outPkt, ap);
        outPkt->stream_index = in_to_out[ap->stream_index];
        av_packet_rescale_ts(outPkt, m.in_fmt->streams[ap->stream_index]->time_base, outFmt->streams[outPkt->stream_index]->time_base);
        outPkt->pos = -1;
        av_interleaved_write_frame(outFmt, outPkt);
        av_packet_unref(outPkt);
    }
    for (int ai : m.aidxs) if (reencode_audio[ai]) transcode_audio_stream(outFmt, m.in_fmt->streams[ai], outFmt->streams[in_to_out[ai]], m.apkts, ai);

    av_packet_free(&outPkt);
    av_write_trailer(outFmt);
    avio_closep(&outFmt->pb);
    avformat_free_context(outFmt);
    return true;
}

} // namespace ffturbo
