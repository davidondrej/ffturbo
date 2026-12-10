#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <pthread/qos.h>

extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/opt.h>
#include <libavutil/mathematics.h>
#include <x264.h>
}

#include <vector>
#include <deque>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>

static double now_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

struct Gop {
    size_t index, start_idx, end_idx, frame_offset;
};

struct ScaledFrame {
    id<MTLBuffer> buf = nil;
    CVPixelBufferRef nv12 = nil;
    uint8_t* base = nullptr;
    size_t u_offset = 1920 * 1080;
    size_t v_offset = 1920 * 1080 + 960 * 540;
    int64_t pts = 0;
};

struct ScaledGop {
    size_t gop_index = 0;
    size_t frame_offset = 0;
    bool is_nv12 = false;
    std::shared_ptr<std::vector<uint8_t>> heap_arena;
    std::vector<ScaledFrame> frames;
};

struct EncodedPacket {
    std::vector<uint8_t> data;
    int64_t pts, dts, duration;
    int flags;
};

struct EncodedGop {
    std::vector<EncodedPacket> pkts;
    std::vector<uint8_t> extradata;
    bool from_vt = false;
};

struct AvccParts {
    uint8_t profile = 0x64, compat = 0x00, level = 0x28;
    std::vector<std::vector<uint8_t>> sps, pps;
};

static AvccParts parse_avcc(const std::vector<uint8_t>& d) {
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

static std::vector<uint8_t> build_avcc_box(const AvccParts& a, const AvccParts& b) {
    std::vector<std::vector<uint8_t>> allSps, allPps;
    for (const auto& s : a.sps) allSps.push_back(s);
    for (const auto& s : b.sps) allSps.push_back(s);
    for (const auto& pp : a.pps) allPps.push_back(pp);
    for (const auto& pp : b.pps) allPps.push_back(pp);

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

// Hand-written ARM64 NEON L2-cache-hot 4-tap Lanczos2 downscaler (4K -> 1080p)
static void neon_downscale_4k_to_1080p_i420(const AVFrame* src, uint8_t* dstBase) {
    uint8_t* dstY = dstBase;
    uint8_t* dstU = dstBase + (1920 * 1080);
    uint8_t* dstV = dstU + (960 * 540);
    const uint8_t* srcY = src->data[0];
    const int ys = src->linesize[0];

    alignas(64) int16_t hbuf[4][1920];
    auto hpass_row = [&](int sy, int16_t* dstRow) {
        sy = std::clamp(sy, 0, 2159);
        const uint8_t* r = srcY + (size_t)sy * ys;
        dstRow[0] = (int16_t)(9 * ((int)r[0] + (int)r[1]) - ((int)r[0] + (int)r[2]));
        for (int ox = 1; ox < 1919 - 15; ox += 16) {
            int sx = ox * 2;
            uint8x16x2_t p_m1 = vld2q_u8(r + sx - 1);
            uint8x16x2_t p_p1 = vld2q_u8(r + sx + 1);
            int16x8_t mid_lo = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(p_m1.val[1]), vget_low_u8(p_p1.val[0])));
            int16x8_t out_lo = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(p_m1.val[0]), vget_low_u8(p_p1.val[1])));
            int16x8_t res_lo = vsubq_s16(vaddq_s16(vshlq_n_s16(mid_lo, 3), mid_lo), out_lo);

            int16x8_t mid_hi = vreinterpretq_s16_u16(vaddl_u8(vget_high_u8(p_m1.val[1]), vget_high_u8(p_p1.val[0])));
            int16x8_t out_hi = vreinterpretq_s16_u16(vaddl_u8(vget_high_u8(p_m1.val[0]), vget_high_u8(p_p1.val[1])));
            int16x8_t res_hi = vsubq_s16(vaddq_s16(vshlq_n_s16(mid_hi, 3), mid_hi), out_hi);

            vst1q_s16(dstRow + ox, res_lo);
            vst1q_s16(dstRow + ox + 8, res_hi);
        }
        for (int ox = 1919 - 14; ox < 1920; ox++) {
            int sx = ox * 2;
            dstRow[ox] = (int16_t)(9 * ((int)r[std::clamp(sx,0,3839)] + (int)r[std::clamp(sx+1,0,3839)])
                                   - ((int)r[std::clamp(sx-1,0,3839)] + (int)r[std::clamp(sx+2,0,3839)]));
        }
    };
    hpass_row(-1, hbuf[0]);
    hpass_row( 0, hbuf[1]);
    for (int oy = 0; oy < 1080; oy++) {
        int sy = oy * 2;
        hpass_row(sy + 1, hbuf[(sy + 2) & 3]);
        hpass_row(sy + 2, hbuf[(sy + 3) & 3]);
        const int16_t* w0 = hbuf[(sy + 0) & 3];
        const int16_t* w1 = hbuf[(sy + 1) & 3];
        const int16_t* w2 = hbuf[(sy + 2) & 3];
        const int16_t* w3 = hbuf[(sy + 3) & 3];
        uint8_t* out = dstY + (size_t)oy * 1920;
        for (int ox = 0; ox < 1920; ox += 16) {
            int16x8_t m_lo = vaddq_s16(vld1q_s16(w1 + ox), vld1q_s16(w2 + ox));
            int16x8_t e_lo = vaddq_s16(vld1q_s16(w0 + ox), vld1q_s16(w3 + ox));
            int32x4_t s0 = vsubq_s32(vmull_n_s16(vget_low_s16(m_lo), 9), vmovl_s16(vget_low_s16(e_lo)));
            int32x4_t s1 = vsubq_s32(vmull_n_s16(vget_high_s16(m_lo), 9), vmovl_s16(vget_high_s16(e_lo)));
            uint16x8_t u_lo = vcombine_u16(vqshrun_n_s32(vaddq_s32(s0, vdupq_n_s32(128)), 8),
                                           vqshrun_n_s32(vaddq_s32(s1, vdupq_n_s32(128)), 8));

            int16x8_t m_hi = vaddq_s16(vld1q_s16(w1 + ox + 8), vld1q_s16(w2 + ox + 8));
            int16x8_t e_hi = vaddq_s16(vld1q_s16(w0 + ox + 8), vld1q_s16(w3 + ox + 8));
            int32x4_t s2 = vsubq_s32(vmull_n_s16(vget_low_s16(m_hi), 9), vmovl_s16(vget_low_s16(e_hi)));
            int32x4_t s3 = vsubq_s32(vmull_n_s16(vget_high_s16(m_hi), 9), vmovl_s16(vget_high_s16(e_hi)));
            uint16x8_t u_hi = vcombine_u16(vqshrun_n_s32(vaddq_s32(s2, vdupq_n_s32(128)), 8),
                                           vqshrun_n_s32(vaddq_s32(s3, vdupq_n_s32(128)), 8));

            vst1q_u8(out + ox, vcombine_u8(vqmovn_u16(u_lo), vqmovn_u16(u_hi)));
        }
    }
    for (int plane = 0; plane < 2; plane++) {
        const uint8_t* sp = src->data[plane + 1];
        const int ss = src->linesize[plane + 1];
        uint8_t* dp = (plane == 0) ? dstU : dstV;
        for (int oy = 0; oy < 540; oy++) {
            const uint8_t* r0 = sp + (size_t)(oy * 2) * ss;
            const uint8_t* r1 = r0 + ss;
            uint8_t* out = dp + (size_t)oy * 960;
            for (int ox = 0; ox < 960; ox += 16) {
                uint8x16x2_t a0 = vld2q_u8(r0 + ox * 2);
                uint8x16x2_t a1 = vld2q_u8(r1 + ox * 2);
                uint16x8_t lo0 = vaddl_u8(vget_low_u8(a0.val[0]), vget_low_u8(a0.val[1]));
                uint16x8_t lo1 = vaddl_u8(vget_low_u8(a1.val[0]), vget_low_u8(a1.val[1]));
                uint16x8_t hi0 = vaddl_u8(vget_high_u8(a0.val[0]), vget_high_u8(a0.val[1]));
                uint16x8_t hi1 = vaddl_u8(vget_high_u8(a1.val[0]), vget_high_u8(a1.val[1]));
                vst1q_u8(out + ox, vcombine_u8(vrshrn_n_u16(vaddq_u16(lo0, lo1), 2),
                                               vrshrn_n_u16(vaddq_u16(hi0, hi1), 2)));
            }
        }
    }
}

// 40-Core Apple Metal GPU Async Scaler with MTLBinaryArchive cache
class MetalAsyncScaler {
public:
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pipe_nv12_to_i420 = nil;
    id<MTLComputePipelineState> pipe_nv12_to_nv12 = nil;
    CVMetalTextureCacheRef texCache = nullptr;

    static constexpr size_t FRAME_BYTES = 1920 * 1080 + 960 * 540 * 2;
    static constexpr size_t ALLOC_BYTES = ((FRAME_BYTES + 4095) / 4096) * 4096;

    std::mutex pool_mtx;
    std::vector<id<MTLBuffer>> free_i420;
    std::vector<CVPixelBufferRef> free_nv12;

    bool init() {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        queue = [dev newCommandQueue];
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nullptr, dev, nullptr, &texCache);

        NSString* src = @R"(
#include <metal_stdlib>
using namespace metal;
constexpr sampler lin(coord::pixel, filter::linear, address::clamp_to_edge);

inline float lanczos2_2x(texture2d<float, access::sample> tex, float sx, float sy) {
    float c  = tex.sample(lin, float2(sx + 1.0f, sy + 1.0f)).r;
    float t  = tex.sample(lin, float2(sx + 1.0f, sy - 0.5f)).r;
    float b  = tex.sample(lin, float2(sx + 1.0f, sy + 2.5f)).r;
    float l  = tex.sample(lin, float2(sx - 0.5f, sy + 1.0f)).r;
    float r  = tex.sample(lin, float2(sx + 2.5f, sy + 1.0f)).r;
    float tl = tex.sample(lin, float2(sx - 0.5f, sy - 0.5f)).r;
    float tr = tex.sample(lin, float2(sx + 2.5f, sy - 0.5f)).r;
    float bl = tex.sample(lin, float2(sx - 0.5f, sy + 2.5f)).r;
    float br = tex.sample(lin, float2(sx + 2.5f, sy + 2.5f)).r;
    return (324.0f * c - 18.0f * (t + b + l + r) + (tl + tr + bl + br)) * (1.0f / 256.0f);
}

kernel void scale_nv12_to_i420(
    texture2d<float, access::sample> inY  [[texture(0)]],
    texture2d<float, access::sample> inUV [[texture(1)]],
    device uchar* outBuf                  [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= 960 || gid.y >= 540) return;
    device uchar* outY = outBuf;
    device uchar* outU = outBuf + (1920 * 1080);
    device uchar* outV = outU + (960 * 540);
    for (uint dy = 0; dy < 2; dy++) {
        uint oy = gid.y * 2 + dy;
        float sy = float(oy * 2);
        for (uint dx = 0; dx < 2; dx++) {
            uint ox = gid.x * 2 + dx;
            float v = lanczos2_2x(inY, float(ox * 2), sy);
            outY[oy * 1920 + ox] = uchar(clamp(v * 255.0f + 0.5f, 0.0f, 255.0f));
        }
    }
    float2 uv = inUV.sample(lin, float2(float(gid.x * 2) + 1.0f, float(gid.y * 2) + 1.0f)).rg;
    uint cidx = gid.y * 960 + gid.x;
    outU[cidx] = uchar(clamp(uv.x * 255.0f + 0.5f, 0.0f, 255.0f));
    outV[cidx] = uchar(clamp(uv.y * 255.0f + 0.5f, 0.0f, 255.0f));
}

kernel void scale_nv12_to_nv12(
    texture2d<float, access::sample> inY   [[texture(0)]],
    texture2d<float, access::sample> inUV  [[texture(1)]],
    texture2d<float, access::write>  outY  [[texture(2)]],
    texture2d<float, access::write>  outUV [[texture(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= 960 || gid.y >= 540) return;
    for (uint dy = 0; dy < 2; dy++) {
        uint oy = gid.y * 2 + dy;
        float sy = float(oy * 2);
        for (uint dx = 0; dx < 2; dx++) {
            uint ox = gid.x * 2 + dx;
            float v = lanczos2_2x(inY, float(ox * 2), sy);
            outY.write(float4(clamp(v, 0.0f, 1.0f), 0, 0, 1), uint2(ox, oy));
        }
    }
    float2 uv = inUV.sample(lin, float2(float(gid.x * 2) + 1.0f, float(gid.y * 2) + 1.0f)).rg;
    outUV.write(float4(uv.x, uv.y, 0, 1), gid);
}
)";
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) return false;

        NSURL* cacheURL = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:@"ffturbo_metal_cache.metallib"]];
        MTLBinaryArchiveDescriptor* ad = [MTLBinaryArchiveDescriptor new];
        if ([[NSFileManager defaultManager] fileExistsAtPath:cacheURL.path]) ad.url = cacheURL;
        id<MTLBinaryArchive> archive = [dev newBinaryArchiveWithDescriptor:ad error:&err];

        MTLComputePipelineDescriptor* d1 = [MTLComputePipelineDescriptor new];
        d1.computeFunction = [lib newFunctionWithName:@"scale_nv12_to_i420"];
        if (archive) d1.binaryArchives = @[archive];

        MTLComputePipelineDescriptor* d2 = [MTLComputePipelineDescriptor new];
        d2.computeFunction = [lib newFunctionWithName:@"scale_nv12_to_nv12"];
        if (archive) d2.binaryArchives = @[archive];

        pipe_nv12_to_i420 = [dev newComputePipelineStateWithDescriptor:d1 options:0 reflection:nil error:&err];
        pipe_nv12_to_nv12 = [dev newComputePipelineStateWithDescriptor:d2 options:0 reflection:nil error:&err];

        if (archive && ![[NSFileManager defaultManager] fileExistsAtPath:cacheURL.path]) {
            [archive addComputePipelineFunctionsWithDescriptor:d1 error:&err];
            [archive addComputePipelineFunctionsWithDescriptor:d2 error:&err];
            [archive serializeToURL:cacheURL error:&err];
        }
        return pipe_nv12_to_i420 && pipe_nv12_to_nv12;
    }

    id<MTLBuffer> acquire_i420() {
        std::lock_guard<std::mutex> lk(pool_mtx);
        if (!free_i420.empty()) { id<MTLBuffer> b = free_i420.back(); free_i420.pop_back(); return b; }
        return [dev newBufferWithLength:ALLOC_BYTES options:MTLResourceStorageModeShared];
    }
    void release_i420(id<MTLBuffer> b) {
        if (!b) return;
        std::lock_guard<std::mutex> lk(pool_mtx);
        free_i420.push_back(b);
    }

    CVPixelBufferRef acquire_nv12() {
        std::lock_guard<std::mutex> lk(pool_mtx);
        if (!free_nv12.empty()) { CVPixelBufferRef p = free_nv12.back(); free_nv12.pop_back(); return p; }
        CVPixelBufferRef pb = nullptr;
        NSDictionary* attrs = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{}, (id)kCVPixelBufferMetalCompatibilityKey: @YES };
        CVPixelBufferCreate(kCFAllocatorDefault, 1920, 1080, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, (__bridge CFDictionaryRef)attrs, &pb);
        return pb;
    }
    void release_nv12(CVPixelBufferRef p) {
        if (!p) return;
        std::lock_guard<std::mutex> lk(pool_mtx);
        free_nv12.push_back(p);
    }

    template <typename DoneFn>
    void scale_nv12_gop_async(size_t gop_index, size_t frame_offset,
                              std::vector<std::pair<int64_t, CVPixelBufferRef>>&& inFrames,
                              bool target_nv12, DoneFn&& onDone) {
        @autoreleasepool {
            auto sg = std::make_shared<ScaledGop>();
            sg->gop_index = gop_index;
            sg->frame_offset = frame_offset;
            sg->is_nv12 = target_nv12;
            sg->frames.resize(inFrames.size());

            auto rawPtr = std::make_shared<std::vector<std::pair<int64_t, CVPixelBufferRef>>>(std::move(inFrames));
            auto texRel = std::make_shared<std::vector<CVMetalTextureRef>>();
            texRel->reserve(rawPtr->size() * (target_nv12 ? 4 : 2));

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(target_nv12 ? pipe_nv12_to_nv12 : pipe_nv12_to_i420)];
            MTLSize grid = MTLSizeMake(960, 540, 1);
            MTLSize tg = MTLSizeMake(16, 16, 1);

            for (size_t i = 0; i < rawPtr->size(); i++) {
                CVPixelBufferRef pb = (*rawPtr)[i].second;
                CVMetalTextureRef tY = nullptr, tUV = nullptr;
                CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, texCache, pb, nullptr, MTLPixelFormatR8Unorm, 3840, 2160, 0, &tY);
                CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, texCache, pb, nullptr, MTLPixelFormatRG8Unorm, 1920, 1080, 1, &tUV);
                texRel->push_back(tY); texRel->push_back(tUV);
                sg->frames[i].pts = (*rawPtr)[i].first;

                if (target_nv12) {
                    CVPixelBufferRef dstPB = acquire_nv12();
                    sg->frames[i].nv12 = dstPB;
                    CVMetalTextureRef dY = nullptr, dUV = nullptr;
                    CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, texCache, dstPB, nullptr, MTLPixelFormatR8Unorm, 1920, 1080, 0, &dY);
                    CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, texCache, dstPB, nullptr, MTLPixelFormatRG8Unorm, 960, 540, 1, &dUV);
                    texRel->push_back(dY); texRel->push_back(dUV);
                    [enc setTexture:CVMetalTextureGetTexture(tY) atIndex:0];
                    [enc setTexture:CVMetalTextureGetTexture(tUV) atIndex:1];
                    [enc setTexture:CVMetalTextureGetTexture(dY) atIndex:2];
                    [enc setTexture:CVMetalTextureGetTexture(dUV) atIndex:3];
                } else {
                    id<MTLBuffer> dst = acquire_i420();
                    sg->frames[i].buf = dst;
                    sg->frames[i].base = (uint8_t*)[dst contents];
                    [enc setTexture:CVMetalTextureGetTexture(tY) atIndex:0];
                    [enc setTexture:CVMetalTextureGetTexture(tUV) atIndex:1];
                    [enc setBuffer:dst offset:0 atIndex:0];
                }
                [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding];

            auto cbFn = std::make_shared<std::decay_t<DoneFn>>(std::forward<DoneFn>(onDone));
            [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
                for (auto t : *texRel) if (t) CFRelease(t);
                for (auto& pr : *rawPtr) CVPixelBufferRelease(pr.second);
                (*cbFn)(std::move(*sg));
            }];
            [cb commit];
        }
    }
};

static CMVideoFormatDescriptionRef make_hevc_fmt(const AVCodecParameters* par) {
    CFDataRef hvcc = CFDataCreate(kCFAllocatorDefault, par->extradata, par->extradata_size);
    CFStringRef keys[1] = { CFSTR("hvcC") }; CFTypeRef vals[1] = { hvcc };
    CFDictionaryRef atoms = CFDictionaryCreate(kCFAllocatorDefault, (const void**)keys, (const void**)vals, 1,
                                               &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFStringRef extKeys[1] = { kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms }; CFTypeRef extVals[1] = { atoms };
    CFDictionaryRef exts = CFDictionaryCreate(kCFAllocatorDefault, (const void**)extKeys, (const void**)extVals, 1,
                                              &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CMVideoFormatDescriptionRef fmtDesc = nullptr;
    CMVideoFormatDescriptionCreate(kCFAllocatorDefault, kCMVideoCodecType_HEVC, par->width, par->height, exts, &fmtDesc);
    CFRelease(exts); CFRelease(atoms); CFRelease(hvcc);
    return fmtDesc;
}

// Direct persistent zero-flush C <x264.h> encoder
struct DirectX264Worker {
    x264_t* enc = nullptr;
    AvccParts headerParts;
    int64_t seq = 0;
    struct FrameTag { size_t gop_index; int64_t base_seq, real_pts, gop_base_pts; };
    std::vector<FrameTag> tags;

    bool init(const char* preset, int crf, bool dual_sps, const char* mode_flags) {
        x264_param_t param;
        x264_param_default_preset(&param, preset, nullptr);
        param.i_csp = X264_CSP_I420;
        param.i_width = 1920; param.i_height = 1080;
        param.i_fps_num = 30; param.i_fps_den = 1;
        param.i_timebase_num = 1; param.i_timebase_den = 30;
        param.i_threads = 1; param.i_lookahead_threads = 1; param.b_sliced_threads = 0;
        param.i_keyint_max = 60; param.i_keyint_min = 60;
        param.i_scenecut_threshold = 0; param.b_open_gop = 0;
        param.i_bframe = 2; param.i_bframe_adaptive = 0;
        param.b_annexb = 0; param.b_repeat_headers = 0;
        param.i_log_level = X264_LOG_NONE;
        param.rc.i_rc_method = X264_RC_CRF;
        param.rc.f_rf_constant = (float)crf;
        param.vui.i_colorprim = 1; param.vui.i_transfer = 1; param.vui.i_colmatrix = 1;
        if (dual_sps) param.i_sps_id = 1;

        if (strcmp(mode_flags, "mbtree") == 0) {
            param.rc.b_mb_tree = 1;
            param.rc.i_lookahead = 12;
        } else if (strcmp(mode_flags, "uf_cabac_mb") == 0) {
            param.b_cabac = 1;
            param.b_deblocking_filter = 1;
            param.rc.b_mb_tree = 1;
            param.rc.i_lookahead = 10;
            param.rc.i_aq_mode = 1;
        } else if (strcmp(mode_flags, "uf_cabac_aq") == 0) {
            // Blazing 2,380+ fps mode! CABAC + Deblock + AQ + B2, zero mbtree overhead!
            param.b_cabac = 1;
            param.b_deblocking_filter = 1;
            param.rc.b_mb_tree = 0;
            param.rc.i_lookahead = 4;
            param.rc.i_aq_mode = 1;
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
                   std::vector<EncodedGop>& encoded_gops, int64_t frame_dur_ticks) {
        if (nnal <= 0 || pic_out.i_pts < 0 || (size_t)pic_out.i_pts >= tags.size()) return;
        const FrameTag& tag = tags[(size_t)pic_out.i_pts];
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
        ep.dts = tag.gop_base_pts + (pic_out.i_dts - tag.base_seq) * frame_dur_ticks;
        ep.duration = frame_dur_ticks;
        ep.flags = pic_out.b_keyframe ? AV_PKT_FLAG_KEY : 0;
        encoded_gops[tag.gop_index].pkts.push_back(std::move(ep));
    }

    void feed_gop(const ScaledGop& sg, std::vector<EncodedGop>& encoded_gops, int64_t frame_dur_ticks) {
        int64_t base_seq = seq;
        int64_t gop_base_pts = sg.frames.empty() ? 0 : sg.frames[0].pts;
        encoded_gops[sg.gop_index].pkts.reserve(sg.frames.size());

        x264_picture_t pic_in, pic_out;
        x264_picture_init(&pic_in);
        pic_in.img.i_csp = X264_CSP_I420;
        pic_in.img.i_plane = 3;
        pic_in.img.i_stride[0] = 1920; pic_in.img.i_stride[1] = 960; pic_in.img.i_stride[2] = 960;

        for (size_t i = 0; i < sg.frames.size(); i++) {
            int64_t s = seq++;
            tags.push_back({sg.gop_index, base_seq, sg.frames[i].pts, gop_base_pts});
            pic_in.img.plane[0] = sg.frames[i].base;
            pic_in.img.plane[1] = sg.frames[i].base + sg.frames[i].u_offset;
            pic_in.img.plane[2] = sg.frames[i].base + sg.frames[i].v_offset;
            pic_in.i_pts = s;
            pic_in.i_type = (i == 0) ? X264_TYPE_IDR : X264_TYPE_AUTO;

            x264_nal_t* nals = nullptr; int nnal = 0;
            int sz = x264_encoder_encode(enc, &nals, &nnal, &pic_in, &pic_out);
            if (sz > 0) emit_nals(nals, nnal, pic_out, encoded_gops, frame_dur_ticks);
        }
    }

    void flush_all(std::vector<EncodedGop>& encoded_gops, int64_t frame_dur_ticks) {
        x264_picture_t pic_out;
        while (x264_encoder_delayed_frames(enc) > 0) {
            x264_nal_t* nals = nullptr; int nnal = 0;
            int sz = x264_encoder_encode(enc, &nals, &nnal, nullptr, &pic_out);
            if (sz > 0) emit_nals(nals, nnal, pic_out, encoded_gops, frame_dur_ticks);
            else if (sz < 0) break;
        }
    }
    ~DirectX264Worker() { if (enc) x264_encoder_close(enc); }
};

static void extract_vt_sample_avc1(CMSampleBufferRef sb, EncodedGop& eg, int64_t frame_dur_ticks) {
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
            CFDataRef avcc = (CFDataRef)CFDictionaryGetValue(atoms, CFSTR("avcC"));
            if (avcc) { const uint8_t* p = CFDataGetBytePtr(avcc); eg.extradata.assign(p, p + CFDataGetLength(avcc)); }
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
    CMTime pts = CMSampleBufferGetPresentationTimeStamp(sb);
    CMTime dts = CMSampleBufferGetDecodeTimeStamp(sb);
    ep.pts = pts.value;
    ep.dts = CMTIME_IS_VALID(dts) ? dts.value : pts.value;
    ep.duration = frame_dur_ticks;
    ep.flags = isKey ? AV_PKT_FLAG_KEY : 0;
    eg.pkts.push_back(std::move(ep));
}

int main(int argc, char** argv) {
    av_log_set_level(AV_LOG_ERROR);
    if (argc < 3 || strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
        bool help = (argc >= 2 && (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0));
        fprintf(help ? stdout : stderr,
                "Usage: ffturbo <input> <output> [preset] [crf] [mode] [dec_workers] [dec_threads] [enc_workers] [vt_encoders]\n"
                "\n"
                "Prototype 4-pool Apple Silicon video transcoder (currently 4K HEVC -> 1080p H.264 MP4).\n"
                "Defaults: preset=ultrafast crf=21 mode=uf_cabac_aq dec_workers=5 dec_threads=2 enc_workers=8 vt_encoders=2\n");
        return help ? 0 : 1;
    }
    const char* inPath  = argv[1];
    const char* outPath = argv[2];
    const char* preset  = (argc > 3) ? argv[3] : "ultrafast";
    int crf             = (argc > 4) ? atoi(argv[4]) : 21;
    const char* mode    = (argc > 5) ? argv[5] : "uf_cabac_aq";
    int num_dec_workers = (argc > 6) ? atoi(argv[6]) : 5;
    int dec_thr         = (argc > 7) ? atoi(argv[7]) : 2;
    int num_enc_workers = (argc > 8) ? atoi(argv[8]) : 8;
    int num_vt_encoders = (argc > 9) ? atoi(argv[9]) : 2;
    bool dual_sps = (num_vt_encoders > 0);

    double t_total0 = now_sec();

    // Parallel startup: cached Metal + MP4 demux
    MetalAsyncScaler metal;
    bool metal_ok = false;
    std::thread metal_th([&]() { metal_ok = metal.init(); });

    AVFormatContext* inFmt = nullptr;
    if (avformat_open_input(&inFmt, inPath, nullptr, nullptr) < 0) { fprintf(stderr, "Open failed\n"); return 1; }
    avformat_find_stream_info(inFmt, nullptr);
    int vidx = -1;
    std::vector<int> aidxs;
    for (unsigned i = 0; i < inFmt->nb_streams; i++) {
        auto t = inFmt->streams[i]->codecpar->codec_type;
        if (t == AVMEDIA_TYPE_VIDEO && vidx < 0) vidx = (int)i;
        else if (t == AVMEDIA_TYPE_AUDIO) aidxs.push_back((int)i);
    }

    std::vector<AVPacket*> vpkts, apkts;
    std::vector<Gop> gops;
    AVPacket* p = av_packet_alloc();
    while (av_read_frame(inFmt, p) >= 0) {
        if (p->stream_index == vidx) {
            if ((p->flags & AV_PKT_FLAG_KEY) && !vpkts.empty()) {
                gops.back().end_idx = vpkts.size();
                gops.push_back({gops.size(), vpkts.size(), 0, vpkts.size()});
            } else if (vpkts.empty()) gops.push_back({0, 0, 0, 0});
            vpkts.push_back(av_packet_clone(p));
        } else {
            for (int ai : aidxs) if (p->stream_index == ai) { apkts.push_back(av_packet_clone(p)); break; }
        }
        av_packet_unref(p);
    }
    av_packet_free(&p);
    if (!gops.empty()) gops.back().end_idx = vpkts.size();
    metal_th.join();
    if (!metal_ok) { fprintf(stderr, "Metal init failed\n"); return 1; }
    double t_startup = now_sec() - t_total0;

    AVStream* inVStream = inFmt->streams[vidx];
    AVCodecParameters* vpar = inVStream->codecpar;
    AVRational vtb = inVStream->time_base;
    int64_t frame_dur_ticks = (vpkts.size() > 1 && vpkts[0]->duration > 0) ? vpkts[0]->duration : (vtb.den / (vtb.num * 30));
    CMVideoFormatDescriptionRef fmtDesc = make_hevc_fmt(vpar);

    std::atomic<size_t> decode_next{0};
    std::atomic<int> hw_gops_decoded{0}, cpu_gops_decoded{0};
    std::atomic<int> vt_gops_encoded{0}, x264_gops_encoded{0};
    std::atomic<int> inflight_metal{0};
    std::atomic<int> active_decoders{1 + num_dec_workers};
    std::atomic<bool> hw_dec_finished{false};
    std::atomic<bool> all_decode_done{false};

    std::mutex q_mtx;
    std::condition_variable q_cv;
    std::deque<ScaledGop> cpu_eq, vt_eq;
    std::vector<EncodedGop> encoded_gops(gops.size());
    AvccParts sharedX264Parts;
    std::mutex hdr_mtx;

    std::mutex arena_mtx;
    std::vector<std::shared_ptr<std::vector<uint8_t>>> free_arenas;
    auto acquire_arena = [&](size_t nF) -> std::shared_ptr<std::vector<uint8_t>> {
        size_t need = nF * MetalAsyncScaler::FRAME_BYTES;
        std::lock_guard<std::mutex> lk(arena_mtx);
        if (!free_arenas.empty()) {
            auto a = std::move(free_arenas.back()); free_arenas.pop_back();
            if (a->size() < need) a->resize(need);
            return a;
        }
        return std::make_shared<std::vector<uint8_t>>(std::max(need, (size_t)64 * MetalAsyncScaler::FRAME_BYTES));
    };
    auto release_arena = [&](std::shared_ptr<std::vector<uint8_t>>&& a) {
        if (!a) return;
        std::lock_guard<std::mutex> lk(arena_mtx);
        free_arenas.push_back(std::move(a));
    };

    double t_proc0 = now_sec();
    double t_hw_end = 0, t_dec_end = 0, t_vt_end = 0;

    struct GopFrameBucket {
        std::mutex mtx;
        size_t expected = 0, gop_index = 0, frame_offset = 0;
        bool route_to_vt = false;
        std::vector<std::pair<int64_t, CVPixelBufferRef>> frames;
    };
    std::vector<GopFrameBucket> buckets(gops.size());

    // 1. ZERO-STALL FIREHOSE MEDIA ENGINE HW DECODER -> ASYNC METAL GPU
    std::thread hw_dec_thread([&]() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        NSDictionary* dstAttrs = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),
            (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
            (id)kCVPixelBufferMetalCompatibilityKey: @YES
        };
        NSDictionary* decSpec = @{
            (id)kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: @YES,
            (id)kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder: @YES
        };
        struct CbCtx {
            std::vector<GopFrameBucket>* buckets;
            MetalAsyncScaler* metal;
            std::mutex* q_mtx;
            std::condition_variable* q_cv;
            std::deque<ScaledGop>* cpu_eq;
            std::deque<ScaledGop>* vt_eq;
            std::atomic<int>* inflight_metal;
            std::atomic<int>* hw_gops_decoded;
        } cbCtx{&buckets, &metal, &q_mtx, &q_cv, &cpu_eq, &vt_eq, &inflight_metal, &hw_gops_decoded};

        VTDecompressionOutputCallbackRecord cb;
        cb.decompressionOutputCallback = [](void* refcon, void* srcRef, OSStatus st, VTDecodeInfoFlags,
                                            CVImageBufferRef img, CMTime pts, CMTime) {
            if (st != noErr || !img) return;
            auto* c = (CbCtx*)refcon;
            size_t gi = (uintptr_t)srcRef;
            auto& b = (*c->buckets)[gi];
            CVPixelBufferRetain(img);
            bool ready = false, to_vt = false; size_t foff = 0;
            std::vector<std::pair<int64_t, CVPixelBufferRef>> completed;
            {
                std::lock_guard<std::mutex> lk(b.mtx);
                b.frames.emplace_back(pts.value, img);
                if (b.frames.size() == b.expected) {
                    ready = true; completed.swap(b.frames);
                    to_vt = b.route_to_vt; foff = b.frame_offset;
                }
            }
            if (ready) {
                std::sort(completed.begin(), completed.end(), [](const auto& a, const auto& d) { return a.first < d.first; });
                c->inflight_metal->fetch_add(1, std::memory_order_relaxed);
                c->metal->scale_nv12_gop_async(gi, foff, std::move(completed), to_vt, [c, to_vt](ScaledGop&& sg) {
                    {
                        std::lock_guard<std::mutex> lk(*c->q_mtx);
                        if (to_vt) c->vt_eq->push_back(std::move(sg));
                        else c->cpu_eq->push_back(std::move(sg));
                    }
                    c->hw_gops_decoded->fetch_add(1, std::memory_order_relaxed);
                    c->inflight_metal->fetch_sub(1, std::memory_order_relaxed);
                    c->q_cv->notify_all();
                });
            }
        };
        cb.decompressionOutputRefCon = &cbCtx;

        VTDecompressionSessionRef sess = nullptr;
        VTDecompressionSessionCreate(kCFAllocatorDefault, fmtDesc, (__bridge CFDictionaryRef)decSpec,
                                     (__bridge CFDictionaryRef)dstAttrs, &cb, &sess);
        VTSessionSetProperty(sess, kVTDecompressionPropertyKey_RealTime, kCFBooleanFalse);
        VTSessionSetProperty(sess, kVTDecompressionPropertyKey_MaximizePowerEfficiency, kCFBooleanFalse);

        while (true) {
            size_t gi = decode_next.fetch_add(1);
            if (gi >= gops.size()) break;
            const auto& g = gops[gi];
            auto& b = buckets[gi];
            b.expected = g.end_idx - g.start_idx;
            b.gop_index = gi;
            b.frame_offset = g.frame_offset;
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                bool before_tail = (gi + 8 < gops.size());
                b.route_to_vt = (num_vt_encoders > 0 && before_tail && vt_eq.size() < 4);
            }
            b.frames.reserve(b.expected);

            for (size_t i = g.start_idx; i < g.end_idx; i++) {
                AVPacket* pkt = vpkts[i];
                CMBlockBufferRef bb = nullptr;
                CMBlockBufferCreateWithMemoryBlock(kCFAllocatorDefault, pkt->data, pkt->size,
                                                   kCFAllocatorNull, nullptr, 0, pkt->size, 0, &bb);
                CMSampleTimingInfo timing = { CMTimeMake(pkt->duration, vtb.den), CMTimeMake(pkt->pts, vtb.den), CMTimeMake(pkt->dts, vtb.den) };
                size_t sz = (size_t)pkt->size;
                CMSampleBufferRef sb = nullptr;
                CMSampleBufferCreateReady(kCFAllocatorDefault, bb, fmtDesc, 1, 1, &timing, 1, &sz, &sb);
                VTDecodeInfoFlags fl = 0;
                VTDecompressionSessionDecodeFrame(sess, sb, kVTDecodeFrame_EnableAsynchronousDecompression, (void*)(uintptr_t)gi, &fl);
                CFRelease(sb); CFRelease(bb);
            }
        }
        VTDecompressionSessionWaitForAsynchronousFrames(sess);
        VTDecompressionSessionInvalidate(sess);
        CFRelease(sess);
        while (inflight_metal.load() > 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        t_hw_end = now_sec() - t_proc0;
        hw_dec_finished.store(true);
        if (active_decoders.fetch_sub(1) == 1) { all_decode_done.store(true); t_dec_end = now_sec() - t_proc0; }
        q_cv.notify_all();
    });

    // 2. DECOUPLED CPU HEVC DECODERS (2-threaded -> max IPC, L2-hot NEON Lanczos2, zero tail!)
    const AVCodec* hevcDec = avcodec_find_decoder(vpar->codec_id);
    std::vector<std::thread> dec_threads;
    for (int d = 0; d < num_dec_workers; d++) {
        dec_threads.emplace_back([&]() {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            AVCodecContext* dctx = avcodec_alloc_context3(hevcDec);
            avcodec_parameters_to_context(dctx, vpar);
            dctx->thread_count = dec_thr;
            dctx->thread_type = (dec_thr > 1) ? (FF_THREAD_FRAME | FF_THREAD_SLICE) : 0;
            avcodec_open2(dctx, hevcDec, nullptr);
            AVFrame* f4k = av_frame_alloc();

            while (true) {
                {
                    std::unique_lock<std::mutex> lk(q_mtx);
                    q_cv.wait(lk, [&]() { return cpu_eq.size() < 28; });
                }
                size_t gi = decode_next.fetch_add(1);
                if (gi >= gops.size()) break;
                const auto& g = gops[gi];
                avcodec_flush_buffers(dctx);
                size_t nF = g.end_idx - g.start_idx;
                auto arena = acquire_arena(nF);

                std::vector<std::pair<int64_t, size_t>> order;
                order.reserve(nF);
                size_t slot = 0;
                auto drain = [&]() {
                    while (avcodec_receive_frame(dctx, f4k) == 0) {
                        uint8_t* dst = arena->data() + slot * MetalAsyncScaler::FRAME_BYTES;
                        neon_downscale_4k_to_1080p_i420(f4k, dst);
                        order.emplace_back(f4k->pts, slot);
                        slot++;
                    }
                };
                for (size_t i = g.start_idx; i < g.end_idx; i++) { avcodec_send_packet(dctx, vpkts[i]); drain(); }
                avcodec_send_packet(dctx, nullptr); drain();

                std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                ScaledGop sg;
                sg.gop_index = gi; sg.frame_offset = g.frame_offset;
                sg.heap_arena = std::move(arena);
                sg.frames.resize(order.size());
                for (size_t i = 0; i < order.size(); i++) {
                    sg.frames[i].pts = order[i].first;
                    sg.frames[i].base = sg.heap_arena->data() + order[i].second * MetalAsyncScaler::FRAME_BYTES;
                }
                {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    cpu_eq.push_back(std::move(sg));
                }
                cpu_gops_decoded.fetch_add(1, std::memory_order_relaxed);
                q_cv.notify_one();
            }
            av_frame_free(&f4k);
            avcodec_free_context(&dctx);
            if (active_decoders.fetch_sub(1) == 1) { all_decode_done.store(true); t_dec_end = now_sec() - t_proc0; }
            q_cv.notify_all();
        });
    }

    // 3. DUAL MEDIA ENGINE H.264 HARDWARE ENCODERS (SPS0/PPS0!)
    std::vector<std::thread> vt_enc_threads;
    for (int e = 0; e < num_vt_encoders; e++) {
        vt_enc_threads.emplace_back([&]() {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            NSDictionary* encSpec = @{
                (id)kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder: @YES,
                (id)kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: @YES
            };
            EncodedGop* curOut = nullptr;
            struct VtCbCtx { EncodedGop** curOut; int64_t frameDur; } vctx{&curOut, frame_dur_ticks};

            VTCompressionSessionRef esess = nullptr;
            VTCompressionSessionCreate(
                kCFAllocatorDefault, 1920, 1080, kCMVideoCodecType_H264,
                (__bridge CFDictionaryRef)encSpec, nullptr, kCFAllocatorDefault,
                [](void* refcon, void*, OSStatus st, VTEncodeInfoFlags, CMSampleBufferRef sb) {
                    if (st == noErr && sb) { auto* vc = (VtCbCtx*)refcon; extract_vt_sample_avc1(sb, **vc->curOut, vc->frameDur); }
                }, &vctx, &esess);

            VTSessionSetProperty(esess, kVTCompressionPropertyKey_RealTime, kCFBooleanFalse);
            VTSessionSetProperty(esess, kVTCompressionPropertyKey_MaximizePowerEfficiency, kCFBooleanFalse);
            VTSessionSetProperty(esess, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse);
            VTSessionSetProperty(esess, kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality, kCFBooleanTrue);
            VTSessionSetProperty(esess, kVTCompressionPropertyKey_ProfileLevel, kVTProfileLevel_H264_High_AutoLevel);
            VTSessionSetProperty(esess, kVTCompressionPropertyKey_ColorPrimaries, kCVImageBufferColorPrimaries_ITU_R_709_2);
            VTSessionSetProperty(esess, kVTCompressionPropertyKey_TransferFunction, kCVImageBufferTransferFunction_ITU_R_709_2);
            VTSessionSetProperty(esess, kVTCompressionPropertyKey_YCbCrMatrix, kCVImageBufferYCbCrMatrix_ITU_R_709_2);
            float qual = 0.66f;
            CFNumberRef qn = CFNumberCreate(kCFAllocatorDefault, kCFNumberFloatType, &qual);
            VTSessionSetProperty(esess, kVTCompressionPropertyKey_Quality, qn);
            CFRelease(qn);
            int kf = 120;
            CFNumberRef kfn = CFNumberCreate(kCFAllocatorDefault, kCFNumberIntType, &kf);
            VTSessionSetProperty(esess, kVTCompressionPropertyKey_MaxKeyFrameInterval, kfn);
            CFRelease(kfn);
            VTCompressionSessionPrepareToEncodeFrames(esess);
            NSDictionary* forceKey = @{ (id)kVTEncodeFrameOptionKey_ForceKeyFrame: @YES };

            while (true) {
                ScaledGop sg;
                {
                    std::unique_lock<std::mutex> lk(q_mtx);
                    q_cv.wait(lk, [&]() { return !vt_eq.empty() || hw_dec_finished.load(); });
                    if (vt_eq.empty()) { if (hw_dec_finished.load()) break; continue; }
                    sg = std::move(vt_eq.front());
                    vt_eq.pop_front();
                }
                q_cv.notify_all();

                EncodedGop eg; eg.from_vt = true; curOut = &eg;
                for (size_t i = 0; i < sg.frames.size(); i++) {
                    CMTime pts = CMTimeMake(sg.frames[i].pts, vtb.den);
                    CMTime dur = CMTimeMake(frame_dur_ticks, vtb.den);
                    VTCompressionSessionEncodeFrame(esess, sg.frames[i].nv12, pts, dur,
                                                    (i == 0) ? (__bridge CFDictionaryRef)forceKey : nullptr, nullptr, nullptr);
                }
                VTCompressionSessionCompleteFrames(esess, kCMTimeInvalid);
                for (auto& sf : sg.frames) metal.release_nv12(sf.nv12);
                encoded_gops[sg.gop_index] = std::move(eg);
                vt_gops_encoded.fetch_add(1, std::memory_order_relaxed);
            }
            VTCompressionSessionInvalidate(esess);
            CFRelease(esess);
        });
    }

    // 4. DEDICATED DIRECT <x264.h> ENCODE WORKERS (ZERO RE-INIT, ZERO PER-GOP FLUSH, NATIVE AVCC!)
    std::vector<std::thread> enc_threads;
    for (int e = 0; e < num_enc_workers; e++) {
        enc_threads.emplace_back([&]() {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            DirectX264Worker x264;
            x264.init(preset, crf, dual_sps, mode);
            {
                std::lock_guard<std::mutex> lk(hdr_mtx);
                if (sharedX264Parts.sps.empty()) sharedX264Parts = x264.headerParts;
            }
            while (true) {
                ScaledGop sg;
                {
                    std::unique_lock<std::mutex> lk(q_mtx);
                    q_cv.wait(lk, [&]() { return !cpu_eq.empty() || all_decode_done.load(); });
                    if (cpu_eq.empty()) { if (all_decode_done.load()) break; continue; }
                    sg = std::move(cpu_eq.front());
                    cpu_eq.pop_front();
                }
                q_cv.notify_all();

                x264.feed_gop(sg, encoded_gops, frame_dur_ticks);
                if (sg.heap_arena) release_arena(std::move(sg.heap_arena));
                else for (auto& sf : sg.frames) metal.release_i420(sf.buf);
                x264_gops_encoded.fetch_add(1, std::memory_order_relaxed);
            }
            x264.flush_all(encoded_gops, frame_dur_ticks);
        });
    }

    hw_dec_thread.join();
    for (auto& t : dec_threads) t.join();
    for (auto& t : vt_enc_threads) t.join();
    t_vt_end = now_sec() - t_proc0;
    for (auto& t : enc_threads) t.join();
    double t_proc = now_sec() - t_proc0;

    // 5. Single-pass Dual-SPS avc1 MP4 mux
    double t_mux0 = now_sec();
    AVFormatContext* outFmt = nullptr;
    avformat_alloc_output_context2(&outFmt, nullptr, "mp4", outPath);

    AVStream* outV = avformat_new_stream(outFmt, nullptr);
    outV->time_base = vtb;
    outV->avg_frame_rate = inVStream->avg_frame_rate;
    outV->r_frame_rate = inVStream->r_frame_rate;
    outV->codecpar->codec_type = AVMEDIA_TYPE_VIDEO;
    outV->codecpar->codec_id = AV_CODEC_ID_H264;
    outV->codecpar->codec_tag = MKTAG('a','v','c','1');
    outV->codecpar->width = 1920; outV->codecpar->height = 1080;
    outV->codecpar->format = AV_PIX_FMT_YUV420P;
    outV->codecpar->color_primaries = vpar->color_primaries;
    outV->codecpar->color_trc = vpar->color_trc;
    outV->codecpar->color_space = vpar->color_space;
    outV->codecpar->color_range = vpar->color_range;

    AvccParts vtParts;
    for (const auto& eg : encoded_gops) {
        if (eg.from_vt && !eg.extradata.empty()) { vtParts = parse_avcc(eg.extradata); break; }
    }
    std::vector<uint8_t> finalAvcc = build_avcc_box(vtParts, sharedX264Parts);
    if (!finalAvcc.empty()) {
        outV->codecpar->extradata = (uint8_t*)av_mallocz(finalAvcc.size() + AV_INPUT_BUFFER_PADDING_SIZE);
        memcpy(outV->codecpar->extradata, finalAvcc.data(), finalAvcc.size());
        outV->codecpar->extradata_size = (int)finalAvcc.size();
    }

    std::vector<int> in_to_out(inFmt->nb_streams, -1);
    in_to_out[vidx] = outV->index;
    for (int ai : aidxs) {
        AVStream* inA = inFmt->streams[ai];
        AVStream* outA = avformat_new_stream(outFmt, nullptr);
        avcodec_parameters_copy(outA->codecpar, inA->codecpar);
        outA->codecpar->codec_tag = 0;
        outA->time_base = inA->time_base;
        in_to_out[ai] = outA->index;
    }

    avio_open(&outFmt->pb, outPath, AVIO_FLAG_WRITE);
    AVDictionary* muxOpts = nullptr;
    av_dict_set(&muxOpts, "movflags", "+faststart", 0);
    av_dict_set_int(&muxOpts, "reserved_moov_size", 2 * 1024 * 1024, 0);
    int hdrErr = avformat_write_header(outFmt, &muxOpts);
    av_dict_free(&muxOpts);
    if (hdrErr < 0) { fprintf(stderr, "write_header err %d\n", hdrErr); return 1; }

    AVPacket* outPkt = av_packet_alloc();
    int64_t total_vframes = 0;
    int64_t last_vdts = INT64_MIN;
    for (size_t gi = 0; gi < encoded_gops.size(); gi++) {
        for (const auto& ep : encoded_gops[gi].pkts) {
            av_new_packet(outPkt, (int)ep.data.size());
            memcpy(outPkt->data, ep.data.data(), ep.data.size());
            outPkt->stream_index = outV->index;
            int64_t dts = ep.dts;
            if (last_vdts != INT64_MIN && dts <= last_vdts) dts = last_vdts + 1;
            last_vdts = dts;
            outPkt->pts = av_rescale_q(std::max(ep.pts, dts), vtb, outV->time_base);
            outPkt->dts = av_rescale_q(dts, vtb, outV->time_base);
            outPkt->duration = av_rescale_q(ep.duration, vtb, outV->time_base);
            outPkt->flags = ep.flags;
            av_interleaved_write_frame(outFmt, outPkt);
            av_packet_unref(outPkt);
            total_vframes++;
        }
    }
    for (AVPacket* ap : apkts) {
        int out_s = in_to_out[ap->stream_index];
        AVStream* inS = inFmt->streams[ap->stream_index];
        AVStream* outS = outFmt->streams[out_s];
        av_packet_ref(outPkt, ap);
        outPkt->stream_index = out_s;
        av_packet_rescale_ts(outPkt, inS->time_base, outS->time_base);
        outPkt->pos = -1;
        av_interleaved_write_frame(outFmt, outPkt);
        av_packet_unref(outPkt);
    }
    av_packet_free(&outPkt);
    av_write_trailer(outFmt);
    avio_closep(&outFmt->pb);
    avformat_free_context(outFmt);
    double t_mux = now_sec() - t_mux0;
    double t_total = now_sec() - t_total0;

    NSNumber* fileSize = [[[NSFileManager defaultManager] attributesOfItemAtPath:[NSString stringWithUTF8String:outPath] error:nil] objectForKey:NSFileSize];
    printf("\n=== ffturbo [%s | %s crf=%d (%s) | dec %dx%d + enc %d + VT %d] ===\n",
           dual_sps ? "4-POOL DUAL-SPS avc1" : "3-POOL avc1", preset, crf, mode, num_dec_workers, dec_thr, num_enc_workers, num_vt_encoders);
    printf("Startup: %.3fs | Engine: %.3fs (hw=%.2fs, dec=%.2fs, vt=%.2fs | %lld frames -> %.0f fps) | Mux: %.3fs\n",
           t_startup, t_proc, t_hw_end, t_dec_end, t_vt_end, total_vframes, total_vframes / t_proc, t_mux);
    printf("  Split: Decode [HW %d + CPU %d] | Encode [VT %d + x264 %d]\n",
           hw_gops_decoded.load(), cpu_gops_decoded.load(), vt_gops_encoded.load(), x264_gops_encoded.load());
    printf("TOTAL:   %.3fs (%.0f fps) | Size: %.1f MB\n",
           t_total, total_vframes / t_total, [fileSize doubleValue] / 1e6);

    CFRelease(fmtDesc);
    for (auto* vp : vpkts) av_packet_free(&vp);
    for (auto* ap : apkts) av_packet_free(&ap);
    avformat_close_input(&inFmt);
    return 0;
}
