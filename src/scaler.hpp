#pragma once

#include "types.hpp"

#include <functional>
#include <utility>
#include <vector>

struct SwsContext;
typedef struct __CVBuffer* CVPixelBufferRef;

namespace ffturbo {

namespace pq { class BicubicScalerI420; }

class MetalScaler {
public:
    MetalScaler();
    ~MetalScaler();

    bool init();
    void configure(const Geometry& g, bool full_range);

    void release_i420(void* mtl_buf);
    void release_nv12(void* nv12_pb);
    void release_passthrough(void* nv12_pb);

    // Packs an I420 frame (dst_w x dst_h) into a pooled NV12 CVPixelBuffer using NEON
    void* pack_i420_to_nv12(const uint8_t* i420_base);

    void scale_nv12_gop_async(size_t gop_index, size_t frame_offset,
                              std::vector<std::pair<int64_t, CVPixelBufferRef>>&& in_frames,
                              bool target_nv12,
                              std::function<void(ScaledGop&&)> on_done);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class CpuScaler {
public:
    CpuScaler(const Geometry& g, bool full_range);
    ~CpuScaler();

    void scale_to_i420(const AVFrame* src, uint8_t* dst_base);

private:
    Geometry g_;
    bool full_range_ = false;
    std::vector<int16_t> hbuf_[4];
    std::unique_ptr<pq::BicubicScalerI420> pq_scaler_;
    SwsContext* sws_ = nullptr;
    int sws_fmt_ = -1, sws_w_ = 0, sws_h_ = 0;

    void neon_downscale_2x_i420(const AVFrame* src, uint8_t* dst_base);
};

} // namespace ffturbo
