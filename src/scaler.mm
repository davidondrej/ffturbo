#import <Foundation/Foundation.h>
#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>
#include <arm_neon.h>

extern "C" {
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include "cpu_scaler_pq.hpp"
#include "scaler.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>

namespace ffturbo {

struct ScaleParams {
    uint32_t srcW, srcH, dstW, dstH;
    uint32_t cropX, cropY, cropW, cropH;
    uint32_t padX, padY, padW, padH;
    uint32_t isFullRange, pad0;
};

struct MetalScaler::Impl {
    struct TmpPair {
        id<MTLTexture> y = nil;
        id<MTLTexture> uv = nil;
        int w = 0, h = 0;
    };

    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pipe[2][2]{};  // [exact2x][target_nv12] single-pass (2x-fast / 1:1)
    id<MTLComputePipelineState> pipeH_Y = nil; // Pass 1 separable horizontal bicubic (Y -> R16Unorm)
    id<MTLComputePipelineState> pipeH_UV = nil;// Pass 1 separable horizontal bicubic (UV -> RG16Unorm)
    id<MTLComputePipelineState> pipeV[2]{};    // Pass 2 separable vertical bicubic [target_nv12]
    CVMetalTextureCacheRef texCache = nullptr;
    Geometry geom;
    bool full_range = false;
    size_t alloc_bytes = 0;
    std::mutex pool_mtx;
    std::vector<id<MTLBuffer>> free_i420;
    std::vector<CVPixelBufferRef> free_nv12;
    std::vector<TmpPair> free_tmp;

    ~Impl() {
        for (auto p : free_nv12) if (p) CVPixelBufferRelease(p);
        if (texCache) CFRelease(texCache);
    }
    id<MTLBuffer> acquire_i420() {
        std::lock_guard<std::mutex> lk(pool_mtx);
        if (!free_i420.empty()) { id<MTLBuffer> b = free_i420.back(); free_i420.pop_back(); return b; }
        return [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
    }
    CVPixelBufferRef acquire_nv12() {
        std::lock_guard<std::mutex> lk(pool_mtx);
        if (!free_nv12.empty()) { CVPixelBufferRef p = free_nv12.back(); free_nv12.pop_back(); return p; }
        CVPixelBufferRef pb = nullptr;
        OSType fmt = full_range ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
        NSDictionary* attrs = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{}, (id)kCVPixelBufferMetalCompatibilityKey: @YES };
        CVPixelBufferCreate(kCFAllocatorDefault, geom.dst_w, geom.dst_h, fmt, (__bridge CFDictionaryRef)attrs, &pb);
        return pb;
    }
    TmpPair acquire_tmp() {
        int tw = std::max(1, geom.pad_w), th = std::max(1, geom.crop_h);
        {
            std::lock_guard<std::mutex> lk(pool_mtx);
            while (!free_tmp.empty()) {
                TmpPair tp = std::move(free_tmp.back()); free_tmp.pop_back();
                if (tp.w == tw && tp.h == th) return tp;
            }
        }
        MTLTextureDescriptor* yd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Unorm
                                                                                      width:(NSUInteger)tw
                                                                                     height:(NSUInteger)th
                                                                                  mipmapped:NO];
        yd.storageMode = MTLStorageModePrivate;
        yd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

        MTLTextureDescriptor* uvd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Unorm
                                                                                       width:(NSUInteger)std::max(1, tw / 2)
                                                                                      height:(NSUInteger)std::max(1, (th + 1) / 2)
                                                                                   mipmapped:NO];
        uvd.storageMode = MTLStorageModePrivate;
        uvd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        return TmpPair{ [dev newTextureWithDescriptor:yd], [dev newTextureWithDescriptor:uvd], tw, th };
    }
    void release_tmp(TmpPair&& tp) {
        if (!tp.y || !tp.uv) return;
        std::lock_guard<std::mutex> lk(pool_mtx);
        if (tp.w == std::max(1, geom.pad_w) && tp.h == std::max(1, geom.crop_h))
            free_tmp.push_back(std::move(tp));
    }
};

MetalScaler::MetalScaler() : impl_(std::make_unique<Impl>()) {}
MetalScaler::~MetalScaler() = default;

bool MetalScaler::init() {
    auto& d = *impl_;
    d.dev = MTLCreateSystemDefaultDevice();
    if (!d.dev) return false;
    d.queue = [d.dev newCommandQueue];
    CVMetalTextureCacheCreate(kCFAllocatorDefault, nullptr, d.dev, nullptr, &d.texCache);

    NSString* src = @R"(
#include <metal_stdlib>
using namespace metal;

constant bool kExact2x [[function_constant(0)]];
struct ScaleParams {
    uint srcW, srcH, dstW, dstH;
    uint cropX, cropY, cropW, cropH;
    uint padX, padY, padW, padH;
    uint isFullRange, pad0;
};
constexpr sampler lin(coord::pixel, filter::linear, address::clamp_to_edge);

inline float cubic(float d) {
    d = fabs(d);
    return d < 1.0f ? (1.4f * d - 2.4f) * d * d + 1.0f : d < 2.0f ? ((3.0f - 0.6f * d) * d - 4.8f) * d + 2.4f : 0.0f;
}
// Overshoot-preserving 16-bit intermediate encoding: maps [-0.5, +1.5] -> [0.0, 1.0] in R16Unorm/RG16Unorm
// so negative/positive Keys bicubic ringing passes between Pass 1 and Pass 2 unclipped at 15-bit linear precision.
inline float  encode_tmp1(float  v) { return clamp(v * 0.5f + 0.25f, 0.0f, 1.0f); }
inline float2 encode_tmp2(float2 v) { return clamp(v * 0.5f + 0.25f, float2(0.0f), float2(1.0f)); }
inline float  decode_tmp1(float  v) { return v * 2.0f - 0.5f; }
inline float2 decode_tmp2(float2 v) { return v * 2.0f - 0.5f; }

// Single-pass 2D bicubic (used for 1:1 direct copy/crop/pad and fallback).
inline float2 bicubic(texture2d<float, access::sample> tex, constant ScaleParams& p, float2 pos, float sub) {
    float2 crop = float2(p.cropX, p.cropY), size = float2(p.cropW, p.cropH);
    float2 scale = size / float2(p.padW, p.padH), c = sub * (crop + pos * scale);
    if (p.cropW == p.padW && p.cropH == p.padH) return tex.read(uint2(c)).rg;
    float2 s = max(scale, 1.0f), first = ceil(c - 2.0f * s - 0.5f) + 0.5f; // shrinking widens the filter
    float3 sum = 0.0f; // r, g, total weight
    for (float y = first.y; y < c.y + 2.0f * s.y; y++)
        for (float x = first.x; x < c.x + 2.0f * s.x; x++)
            sum += cubic((x - c.x) / s.x) * cubic((y - c.y) / s.y) *
                   float3(tex.read(uint2(clamp(float2(x, y), sub * crop, sub * (crop + size) - 1.0f))).rg, 1.0f);
    return sum.xy / sum.z;
}

inline float sample_y(texture2d<float, access::sample> tex, constant ScaleParams& p, uint ox, uint oy) {
    if (kExact2x) {
        float sx = float(ox * 2), sy = float(oy * 2);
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
    if (ox < p.padX || ox >= p.padX + p.padW || oy < p.padY || oy >= p.padY + p.padH)
        return p.isFullRange ? 0.0f : (16.0f / 255.0f);
    return bicubic(tex, p, float2(ox - p.padX, oy - p.padY) + 0.5f, 1.0f).r;
}

inline float2 sample_uv(texture2d<float, access::sample> tex, constant ScaleParams& p, uint2 gid) {
    if (kExact2x) return tex.sample(lin, float2(float(gid.x * 2) + 1.0f, float(gid.y * 2) + 1.0f)).rg;
    uint cx = gid.x * 2, cy = gid.y * 2;
    if (cx < p.padX || cx >= p.padX + p.padW || cy < p.padY || cy >= p.padY + p.padH)
        return float2(128.0f / 255.0f);
    return bicubic(tex, p, float2(cx - p.padX, cy - p.padY) + 1.0f, 0.5f);
}

kernel void scale_to_i420(texture2d<float, access::sample> inY [[texture(0)]],
                          texture2d<float, access::sample> inUV [[texture(1)]],
                          device uchar* outBuf [[buffer(0)]], constant ScaleParams& p [[buffer(1)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint halfW = p.dstW >> 1, halfH = p.dstH >> 1;
    if (gid.x >= halfW || gid.y >= halfH) return;
    uint ox0 = gid.x * 2;
    for (uint dy = 0; dy < 2; dy++) {
        uint oy = gid.y * 2 + dy;
        uchar y0 = uchar(clamp(sample_y(inY, p, ox0,      oy) * 255.0f + 0.5f, 0.0f, 255.0f));
        uchar y1 = uchar(clamp(sample_y(inY, p, ox0 + 1u, oy) * 255.0f + 0.5f, 0.0f, 255.0f));
        *(device uchar2*)(outBuf + oy * p.dstW + ox0) = uchar2(y0, y1);
    }
    float2 uv = sample_uv(inUV, p, gid);
    uint cidx = gid.y * halfW + gid.x;
    outBuf[p.dstW * p.dstH + cidx] = uchar(clamp(uv.x * 255.0f + 0.5f, 0.0f, 255.0f));
    outBuf[p.dstW * p.dstH + halfW * halfH + cidx] = uchar(clamp(uv.y * 255.0f + 0.5f, 0.0f, 255.0f));
}

kernel void scale_to_nv12(texture2d<float, access::sample> inY [[texture(0)]],
                          texture2d<float, access::sample> inUV [[texture(1)]],
                          texture2d<float, access::write> outY [[texture(2)]],
                          texture2d<float, access::write> outUV [[texture(3)]],
                          constant ScaleParams& p [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= (p.dstW >> 1) || gid.y >= (p.dstH >> 1)) return;
    for (uint dy = 0; dy < 2; dy++)
        for (uint dx = 0; dx < 2; dx++) {
            uint ox = gid.x * 2 + dx, oy = gid.y * 2 + dy;
            outY.write(float4(clamp(sample_y(inY, p, ox, oy), 0.0f, 1.0f), 0, 0, 1), uint2(ox, oy));
        }
    float2 uv = clamp(sample_uv(inUV, p, gid), float2(0.0f), float2(1.0f));
    outUV.write(float4(uv.x, uv.y, 0, 1), gid);
}

// --- 2-Pass Separable Bicubic Pipeline (O(k^2) -> O(2k) for all non-2x arbitrary scales) ---

kernel void scale_h_y(texture2d<float, access::read> inY [[texture(0)]],
                      texture2d<float, access::write> tmpY [[texture(1)]],
                      constant ScaleParams& p [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.padW || gid.y >= p.cropH) return;
    uint sy = min(p.cropY + gid.y, inY.get_height() - 1u);
    if (p.cropW == p.padW) {
        uint sx = min(p.cropX + gid.x, inY.get_width() - 1u);
        tmpY.write(float4(encode_tmp1(inY.read(uint2(sx, sy)).r), 0, 0, 1), gid);
        return;
    }
    float scaleX = float(p.cropW) / float(p.padW);
    float cx = float(p.cropX) + (float(gid.x) + 0.5f) * scaleX;
    float sx = max(scaleX, 1.0f);
    float firstX = ceil(cx - 2.0f * sx - 0.5f) + 0.5f;
    float endX = cx + 2.0f * sx;
    float minX = float(p.cropX);
    float maxX = min(float(p.cropX + p.cropW) - 1.0f, float(inY.get_width() - 1u));
    float sum = 0.0f, wsum = 0.0f;
    for (float x = firstX; x < endX; x += 1.0f) {
        float w = cubic((x - cx) / sx);
        sum += w * inY.read(uint2(uint(clamp(x, minX, maxX)), sy)).r;
        wsum += w;
    }
    tmpY.write(float4(encode_tmp1(sum / wsum), 0, 0, 1), gid);
}

kernel void scale_h_uv(texture2d<float, access::read> inUV [[texture(0)]],
                       texture2d<float, access::write> tmpUV [[texture(1)]],
                       constant ScaleParams& p [[buffer(0)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint outW = p.padW >> 1;
    uint uvCropH = max(1u, (p.cropH + 1u) >> 1);
    if (gid.x >= outW || gid.y >= uvCropH) return;
    uint sy = min((p.cropY >> 1) + gid.y, inUV.get_height() - 1u);
    if (p.cropW == p.padW) {
        uint sx = min((p.cropX >> 1) + gid.x, inUV.get_width() - 1u);
        tmpUV.write(float4(encode_tmp2(inUV.read(uint2(sx, sy)).rg), 0, 1), gid);
        return;
    }
    float scaleX = float(p.cropW) / float(p.padW);
    float cx = 0.5f * float(p.cropX) + (float(gid.x) + 0.5f) * scaleX;
    float sx = max(scaleX, 1.0f);
    float firstX = ceil(cx - 2.0f * sx - 0.5f) + 0.5f;
    float endX = cx + 2.0f * sx;
    float minX = 0.5f * float(p.cropX);
    float maxX = max(minX, min(0.5f * float(p.cropX + p.cropW) - 1.0f, float(inUV.get_width() - 1u)));
    float2 sum = 0.0f;
    float wsum = 0.0f;
    for (float x = firstX; x < endX; x += 1.0f) {
        float w = cubic((x - cx) / sx);
        sum += w * inUV.read(uint2(uint(clamp(x, minX, maxX)), sy)).rg;
        wsum += w;
    }
    tmpUV.write(float4(encode_tmp2(sum / wsum), 0, 1), gid);
}

// Compute vertical bicubic for a horizontal pair (ox0, ox0+1) at output row oy,
// sharing cubic() filter weights across both columns.
inline float2 sample_v_y_pair(texture2d<float, access::read> tmpY, constant ScaleParams& p, uint ox0, uint oy) {
    float padVal = p.isFullRange ? 0.0f : (16.0f / 255.0f);
    if (oy < p.padY || oy >= p.padY + p.padH) return float2(padVal);
    bool in0 = (ox0 >= p.padX && ox0 < p.padX + p.padW);
    bool in1 = (ox0 + 1u >= p.padX && ox0 + 1u < p.padX + p.padW);
    if (!in0 && !in1) return float2(padVal);

    uint lx0 = in0 ? (ox0 - p.padX) : 0u;
    uint lx1 = in1 ? (ox0 + 1u - p.padX) : 0u;
    uint ly = oy - p.padY;
    float maxY = float(tmpY.get_height() - 1u);

    if (p.cropH == p.padH) {
        uint ry = min(ly, tmpY.get_height() - 1u);
        return float2(in0 ? decode_tmp1(tmpY.read(uint2(lx0, ry)).r) : padVal,
                      in1 ? decode_tmp1(tmpY.read(uint2(lx1, ry)).r) : padVal);
    }
    float scaleY = float(p.cropH) / float(p.padH);
    float cy = (float(ly) + 0.5f) * scaleY;
    float sy = max(scaleY, 1.0f);
    float firstY = ceil(cy - 2.0f * sy - 0.5f) + 0.5f;
    float endY = cy + 2.0f * sy;
    float2 sum = 0.0f;
    float wsum = 0.0f;
    for (float y = firstY; y < endY; y += 1.0f) {
        float w = cubic((y - cy) / sy);
        uint ry = uint(clamp(y, 0.0f, maxY));
        float v0 = in0 ? decode_tmp1(tmpY.read(uint2(lx0, ry)).r) : 0.0f;
        float v1 = in1 ? decode_tmp1(tmpY.read(uint2(lx1, ry)).r) : 0.0f;
        sum += w * float2(v0, v1);
        wsum += w;
    }
    float2 res = sum / wsum;
    return float2(in0 ? res.x : padVal, in1 ? res.y : padVal);
}

inline float2 sample_v_uv(texture2d<float, access::read> tmpUV, constant ScaleParams& p, uint2 gid) {
    uint cx = gid.x * 2, cyPx = gid.y * 2;
    if (cx < p.padX || cx >= p.padX + p.padW || cyPx < p.padY || cyPx >= p.padY + p.padH)
        return float2(128.0f / 255.0f);
    uint lx = (cx - p.padX) >> 1;
    uint ly = (cyPx - p.padY) >> 1;
    float maxY = min(float(tmpUV.get_height() - 1u), max(0.0f, 0.5f * float(p.cropH) - 1.0f));
    if (p.cropH == p.padH) {
        uint ry = min(ly, tmpUV.get_height() - 1u);
        return decode_tmp2(tmpUV.read(uint2(lx, ry)).rg);
    }
    float scaleY = float(p.cropH) / float(p.padH);
    float cy = (float(ly) + 0.5f) * scaleY;
    float sy = max(scaleY, 1.0f);
    float firstY = ceil(cy - 2.0f * sy - 0.5f) + 0.5f;
    float endY = cy + 2.0f * sy;
    float2 sum = 0.0f;
    float wsum = 0.0f;
    for (float y = firstY; y < endY; y += 1.0f) {
        float w = cubic((y - cy) / sy);
        uint ry = uint(clamp(y, 0.0f, maxY));
        sum += w * decode_tmp2(tmpUV.read(uint2(lx, ry)).rg);
        wsum += w;
    }
    return sum / wsum;
}

kernel void scale_v_to_i420(texture2d<float, access::read> tmpY [[texture(0)]],
                            texture2d<float, access::read> tmpUV [[texture(1)]],
                            device uchar* outBuf [[buffer(0)]], constant ScaleParams& p [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint halfW = p.dstW >> 1, halfH = p.dstH >> 1;
    if (gid.x >= halfW || gid.y >= halfH) return;
    uint ox0 = gid.x * 2;
    for (uint dy = 0; dy < 2; dy++) {
        uint oy = gid.y * 2 + dy;
        float2 yc = clamp(sample_v_y_pair(tmpY, p, ox0, oy) * 255.0f + 0.5f, float2(0.0f), float2(255.0f));
        *(device uchar2*)(outBuf + oy * p.dstW + ox0) = uchar2(uchar(yc.x), uchar(yc.y));
    }
    float2 uv = sample_v_uv(tmpUV, p, gid);
    uint cidx = gid.y * halfW + gid.x;
    outBuf[p.dstW * p.dstH + cidx] = uchar(clamp(uv.x * 255.0f + 0.5f, 0.0f, 255.0f));
    outBuf[p.dstW * p.dstH + halfW * halfH + cidx] = uchar(clamp(uv.y * 255.0f + 0.5f, 0.0f, 255.0f));
}

kernel void scale_v_to_nv12(texture2d<float, access::read> tmpY [[texture(0)]],
                            texture2d<float, access::read> tmpUV [[texture(1)]],
                            texture2d<float, access::write> outY [[texture(2)]],
                            texture2d<float, access::write> outUV [[texture(3)]],
                            constant ScaleParams& p [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= (p.dstW >> 1) || gid.y >= (p.dstH >> 1)) return;
    uint ox0 = gid.x * 2;
    for (uint dy = 0; dy < 2; dy++) {
        uint oy = gid.y * 2 + dy;
        float2 yp = clamp(sample_v_y_pair(tmpY, p, ox0, oy), float2(0.0f), float2(1.0f));
        outY.write(float4(yp.x, 0, 0, 1), uint2(ox0,      oy));
        outY.write(float4(yp.y, 0, 0, 1), uint2(ox0 + 1u, oy));
    }
    float2 uv = clamp(sample_v_uv(tmpUV, p, gid), float2(0.0f), float2(1.0f));
    outUV.write(float4(uv.x, uv.y, 0, 1), gid);
}
)";

    NSError* err = nil;
    id<MTLLibrary> lib = [d.dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) return false;

    NSURL* cacheURL = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:@"ffturbo_metal_v5.metallib"]];
    MTLBinaryArchiveDescriptor* ad = [MTLBinaryArchiveDescriptor new];
    bool had_cache = [[NSFileManager defaultManager] fileExistsAtPath:cacheURL.path];
    if (had_cache) ad.url = cacheURL;
    id<MTLBinaryArchive> archive = [d.dev newBinaryArchiveWithDescriptor:ad error:&err];

    std::vector<MTLComputePipelineDescriptor*> descs;
    descs.reserve(8);
    auto make_pipe = [&](NSString* fnName, MTLFunctionConstantValues* fc) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = fc ? [lib newFunctionWithName:fnName constantValues:fc error:&err]
                                : [lib newFunctionWithName:fnName];
        if (!fn) return nil;
        MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = fn;
        if (archive) desc.binaryArchives = @[archive];
        descs.push_back(desc);
        return [d.dev newComputePipelineStateWithDescriptor:desc options:0 reflection:nil error:&err];
    };

    for (int ex = 0; ex < 2; ex++) {
        MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
        bool flag = (ex == 1);
        [fc setConstantValue:&flag type:MTLDataTypeBool atIndex:0];
        if (!(d.pipe[ex][0] = make_pipe(@"scale_to_i420", fc))) return false;
        if (!(d.pipe[ex][1] = make_pipe(@"scale_to_nv12", fc))) return false;
    }
    if (!(d.pipeH_Y  = make_pipe(@"scale_h_y",       nil))) return false;
    if (!(d.pipeH_UV = make_pipe(@"scale_h_uv",      nil))) return false;
    if (!(d.pipeV[0] = make_pipe(@"scale_v_to_i420", nil))) return false;
    if (!(d.pipeV[1] = make_pipe(@"scale_v_to_nv12", nil))) return false;

    if (archive && !had_cache) {
        for (auto desc : descs) [archive addComputePipelineFunctionsWithDescriptor:desc error:&err];
        [archive serializeToURL:cacheURL error:&err];
    }
    return true;
}

void MetalScaler::configure(const Geometry& g, bool full_range) {
    std::lock_guard<std::mutex> lk(impl_->pool_mtx);
    impl_->geom = g; impl_->full_range = full_range;
    impl_->alloc_bytes = ((g.frame_bytes() + 4095) / 4096) * 4096;
    impl_->free_tmp.clear();
}
void MetalScaler::release_i420(void* mtl_buf) {
    if (!mtl_buf) return;
    id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)mtl_buf;
    std::lock_guard<std::mutex> lk(impl_->pool_mtx);
    impl_->free_i420.push_back(b);
}
void MetalScaler::release_nv12(void* nv12_pb) {
    if (!nv12_pb) return;
    std::lock_guard<std::mutex> lk(impl_->pool_mtx);
    impl_->free_nv12.push_back((CVPixelBufferRef)nv12_pb);
}
void MetalScaler::release_passthrough(void* nv12_pb) {
    if (nv12_pb) CVPixelBufferRelease((CVPixelBufferRef)nv12_pb);
}

void* MetalScaler::pack_i420_to_nv12(const uint8_t* i420_base) {
    const auto& g = impl_->geom;
    CVPixelBufferRef pb = impl_->acquire_nv12();
    CVPixelBufferLockBaseAddress(pb, 0);
    uint8_t* dstY = (uint8_t*)CVPixelBufferGetBaseAddressOfPlane(pb, 0);
    size_t dstYs = CVPixelBufferGetBytesPerRowOfPlane(pb, 0);
    for (int y = 0; y < g.dst_h; y++) memcpy(dstY + y * dstYs, i420_base + (size_t)y * g.dst_w, g.dst_w);

    uint8_t* dstUV = (uint8_t*)CVPixelBufferGetBaseAddressOfPlane(pb, 1);
    size_t dstUVs = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);
    int hw = g.dst_w / 2, hh = g.dst_h / 2;
    const uint8_t* srcU = i420_base + g.y_bytes(), *srcV = srcU + g.uv_bytes();
    for (int y = 0; y < hh; y++) {
        const uint8_t* u = srcU + (size_t)y * hw, *v = srcV + (size_t)y * hw;
        uint8_t* d = dstUV + y * dstUVs;
        int x = 0;
        for (; x + 16 <= hw; x += 16) { uint8x16x2_t uv = {{ vld1q_u8(u + x), vld1q_u8(v + x) }}; vst2q_u8(d + x * 2, uv); }
        for (; x < hw; x++) { d[x * 2] = u[x]; d[x * 2 + 1] = v[x]; }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    return (void*)pb;
}

void MetalScaler::scale_nv12_gop_async(size_t gop_index, size_t frame_offset,
                                       std::vector<std::pair<int64_t, CVPixelBufferRef>>&& in_frames,
                                       bool target_nv12, std::function<void(ScaledGop&&)> on_done) {
    auto& d = *impl_;
    const auto& g = d.geom;
    if (g.passthrough && target_nv12) {
        ScaledGop sg; sg.gop_index = gop_index; sg.frame_offset = frame_offset; sg.is_nv12 = true;
        sg.frames.resize(in_frames.size());
        for (size_t i = 0; i < in_frames.size(); i++) {
            sg.frames[i].pts = in_frames[i].first;
            sg.frames[i].nv12_pb = (void*)in_frames[i].second;
            sg.frames[i].passthrough_pb = true;
        }
        on_done(std::move(sg));
        return;
    }

    @autoreleasepool {
        auto sg = std::make_shared<ScaledGop>();
        sg->gop_index = gop_index; sg->frame_offset = frame_offset; sg->is_nv12 = target_nv12;
        sg->frames.resize(in_frames.size());
        auto rawPtr = std::make_shared<std::vector<std::pair<int64_t, CVPixelBufferRef>>>(std::move(in_frames));
        auto texRel = std::make_shared<std::vector<CVMetalTextureRef>>();
        texRel->reserve(rawPtr->size() * (target_nv12 ? 4 : 2));

        ScaleParams params{(uint32_t)g.src_w, (uint32_t)g.src_h, (uint32_t)g.dst_w, (uint32_t)g.dst_h,
                           (uint32_t)g.crop_x, (uint32_t)g.crop_y, (uint32_t)g.crop_w, (uint32_t)g.crop_h,
                           (uint32_t)g.pad_x, (uint32_t)g.pad_y, (uint32_t)g.pad_w, (uint32_t)g.pad_h,
                           d.full_range ? 1u : 0u, 0u};

        bool use_sep = !g.exact_2x && (g.crop_w != g.pad_w || g.crop_h != g.pad_h);
        auto tmp = std::make_shared<Impl::TmpPair>();
        if (use_sep) {
            *tmp = d.acquire_tmp();
            if (!tmp->y || !tmp->uv) use_sep = false;
        }

        id<MTLCommandBuffer> cb = [d.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        MTLSize grid = MTLSizeMake((NSUInteger)(g.dst_w / 2), (NSUInteger)(g.dst_h / 2), 1);
        MTLSize gridHY  = MTLSizeMake((NSUInteger)std::max(1, g.pad_w), (NSUInteger)std::max(1, g.crop_h), 1);
        MTLSize gridHUV = MTLSizeMake((NSUInteger)std::max(1, g.pad_w / 2), (NSUInteger)std::max(1, (g.crop_h + 1) / 2), 1);
        MTLSize tg = MTLSizeMake(16, 16, 1);

        if (!use_sep) {
            [enc setComputePipelineState:d.pipe[g.exact_2x ? 1 : 0][target_nv12 ? 1 : 0]];
        }

        for (size_t i = 0; i < rawPtr->size(); i++) {
            CVPixelBufferRef pb = (*rawPtr)[i].second;
            size_t pw = CVPixelBufferGetWidth(pb), ph = CVPixelBufferGetHeight(pb);
            CVMetalTextureRef tY = nullptr, tUV = nullptr;
            CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, d.texCache, pb, nullptr, MTLPixelFormatR8Unorm, pw, ph, 0, &tY);
            CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, d.texCache, pb, nullptr, MTLPixelFormatRG8Unorm, pw / 2, ph / 2, 1, &tUV);
            texRel->push_back(tY); texRel->push_back(tUV);
            sg->frames[i].pts = (*rawPtr)[i].first;

            if (use_sep) {
                // Pass 1: Horizontal bicubic into pooled GPU-private 16-bit intermediate textures
                [enc setComputePipelineState:d.pipeH_Y];
                [enc setTexture:CVMetalTextureGetTexture(tY) atIndex:0];
                [enc setTexture:tmp->y atIndex:1];
                [enc setBytes:&params length:sizeof(params) atIndex:0];
                [enc dispatchThreads:gridHY threadsPerThreadgroup:tg];

                [enc setComputePipelineState:d.pipeH_UV];
                [enc setTexture:CVMetalTextureGetTexture(tUV) atIndex:0];
                [enc setTexture:tmp->uv atIndex:1];
                [enc setBytes:&params length:sizeof(params) atIndex:0];
                [enc dispatchThreads:gridHUV threadsPerThreadgroup:tg];

                // Pass 2: Vertical bicubic directly into target I420 MTLBuffer or NV12 CVPixelBuffer
                [enc setComputePipelineState:d.pipeV[target_nv12 ? 1 : 0]];
                [enc setTexture:tmp->y atIndex:0];
                [enc setTexture:tmp->uv atIndex:1];
            } else {
                [enc setTexture:CVMetalTextureGetTexture(tY) atIndex:0];
                [enc setTexture:CVMetalTextureGetTexture(tUV) atIndex:1];
            }

            if (target_nv12) {
                CVPixelBufferRef dstPB = d.acquire_nv12();
                sg->frames[i].nv12_pb = (void*)dstPB;
                CVMetalTextureRef dY = nullptr, dUV = nullptr;
                CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, d.texCache, dstPB, nullptr, MTLPixelFormatR8Unorm, g.dst_w, g.dst_h, 0, &dY);
                CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, d.texCache, dstPB, nullptr, MTLPixelFormatRG8Unorm, g.dst_w / 2, g.dst_h / 2, 1, &dUV);
                texRel->push_back(dY); texRel->push_back(dUV);
                [enc setTexture:CVMetalTextureGetTexture(dY) atIndex:2];
                [enc setTexture:CVMetalTextureGetTexture(dUV) atIndex:3];
                [enc setBytes:&params length:sizeof(params) atIndex:0];
            } else {
                id<MTLBuffer> dst = d.acquire_i420();
                sg->frames[i].mtl_buf = (__bridge_retained void*)dst;
                sg->frames[i].base = (uint8_t*)[dst contents];
                [enc setBuffer:dst offset:0 atIndex:0];
                [enc setBytes:&params length:sizeof(params) atIndex:1];
            }
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        }
        [enc endEncoding];

        Impl* implPtr = impl_.get();
        auto cbFn = std::make_shared<std::function<void(ScaledGop&&)>>(std::move(on_done));
        [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
            for (auto t : *texRel) if (t) CFRelease(t);
            for (auto& pr : *rawPtr) CVPixelBufferRelease(pr.second);
            if (tmp->y && tmp->uv) implPtr->release_tmp(std::move(*tmp));
            (*cbFn)(std::move(*sg));
        }];
        [cb commit];
    }
}

// --- CpuScaler ---

CpuScaler::CpuScaler(const Geometry& g, bool full_range) : g_(g), full_range_(full_range) {
    if (g_.exact_2x) {
        for (int i = 0; i < 4; i++) hbuf_[i].resize((size_t)g_.dst_w + 16);
    } else if (!g_.passthrough) {
        auto sc = std::make_unique<pq::BicubicScalerI420>();
        sc->configure(g_.src_w, g_.src_h, g_.crop_x, g_.crop_y, g_.crop_w, g_.crop_h,
                      g_.dst_w, g_.dst_h, g_.pad_x, g_.pad_y, g_.pad_w, g_.pad_h, full_range_);
        // Pure-integer Q14 NEON/AVX2 beats libswscale on <=16-tap scales (up to 4x downscale);
        // keep libswscale fallback for extreme >4x (>16-tap) CPU downscales.
        if (sc->y_scaler().h_filter().filter_size <= 16) pq_scaler_ = std::move(sc);
    }
}
CpuScaler::~CpuScaler() { if (sws_) sws_freeContext(sws_); }

void CpuScaler::neon_downscale_2x_i420(const AVFrame* src, uint8_t* dstBase) {
    const int dstW = g_.dst_w, dstH = g_.dst_h, srcW = g_.src_w, srcH = g_.src_h, hw = dstW / 2, hh = dstH / 2;
    uint8_t* dstY = dstBase, *dstU = dstBase + g_.y_bytes(), *dstV = dstU + g_.uv_bytes();
    const uint8_t* srcY = src->data[0]; const int ys = src->linesize[0];

    auto hpass = [&](int sy, int16_t* dstRow) {
        const uint8_t* r = srcY + (size_t)std::clamp(sy, 0, srcH - 1) * ys;
        dstRow[0] = (int16_t)(9 * ((int)r[0] + (int)r[1]) - ((int)r[0] + (int)r[2]));
        int ox = 1;
        for (; ox < dstW - 16; ox += 16) {
            uint8x16x2_t pm = vld2q_u8(r + ox * 2 - 1), pp = vld2q_u8(r + ox * 2 + 1);
            int16x8_t ml = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(pm.val[1]), vget_low_u8(pp.val[0])));
            int16x8_t ol = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(pm.val[0]), vget_low_u8(pp.val[1])));
            vst1q_s16(dstRow + ox, vsubq_s16(vaddq_s16(vshlq_n_s16(ml, 3), ml), ol));
            int16x8_t mh = vreinterpretq_s16_u16(vaddl_u8(vget_high_u8(pm.val[1]), vget_high_u8(pp.val[0])));
            int16x8_t oh = vreinterpretq_s16_u16(vaddl_u8(vget_high_u8(pm.val[0]), vget_high_u8(pp.val[1])));
            vst1q_s16(dstRow + ox + 8, vsubq_s16(vaddq_s16(vshlq_n_s16(mh, 3), mh), oh));
        }
        for (; ox < dstW; ox++) {
            int sx = ox * 2;
            dstRow[ox] = (int16_t)(9 * ((int)r[std::clamp(sx, 0, srcW - 1)] + (int)r[std::clamp(sx + 1, 0, srcW - 1)])
                                   - ((int)r[std::clamp(sx - 1, 0, srcW - 1)] + (int)r[std::clamp(sx + 2, 0, srcW - 1)]));
        }
    };

    hpass(-1, hbuf_[0].data()); hpass(0, hbuf_[1].data());
    for (int oy = 0; oy < dstH; oy++) {
        int sy = oy * 2;
        hpass(sy + 1, hbuf_[(sy + 2) & 3].data()); hpass(sy + 2, hbuf_[(sy + 3) & 3].data());
        const int16_t *w0 = hbuf_[(sy + 0) & 3].data(), *w1 = hbuf_[(sy + 1) & 3].data(),
                      *w2 = hbuf_[(sy + 2) & 3].data(), *w3 = hbuf_[(sy + 3) & 3].data();
        uint8_t* out = dstY + (size_t)oy * dstW;
        int ox = 0;
        for (; ox + 16 <= dstW; ox += 16) {
            auto v8 = [&](int o) {
                int16x8_t m = vaddq_s16(vld1q_s16(w1 + o), vld1q_s16(w2 + o));
                int16x8_t e = vaddq_s16(vld1q_s16(w0 + o), vld1q_s16(w3 + o));
                int32x4_t s0 = vsubq_s32(vmull_n_s16(vget_low_s16(m), 9), vmovl_s16(vget_low_s16(e)));
                int32x4_t s1 = vsubq_s32(vmull_n_s16(vget_high_s16(m), 9), vmovl_s16(vget_high_s16(e)));
                return vcombine_u16(vqshrun_n_s32(vaddq_s32(s0, vdupq_n_s32(128)), 8),
                                    vqshrun_n_s32(vaddq_s32(s1, vdupq_n_s32(128)), 8));
            };
            vst1q_u8(out + ox, vcombine_u8(vqmovn_u16(v8(ox)), vqmovn_u16(v8(ox + 8))));
        }
        for (; ox < dstW; ox++)
            out[ox] = (uint8_t)std::clamp((9 * ((int)w1[ox] + (int)w2[ox]) - ((int)w0[ox] + (int)w3[ox]) + 128) >> 8, 0, 255);
    }

    for (int pl = 0; pl < 2; pl++) {
        const uint8_t* sp = src->data[pl + 1]; const int ss = src->linesize[pl + 1];
        uint8_t* dp = pl ? dstV : dstU;
        for (int oy = 0; oy < hh; oy++) {
            const uint8_t *r0 = sp + (size_t)(oy * 2) * ss, *r1 = r0 + ss;
            uint8_t* out = dp + (size_t)oy * hw;
            int ox = 0;
            // 3-op zero-bias 2x2 box average: vhadd(vrhadd(r0e, r0o), vrhadd(r1e, r1o))
            // Exact on all non-.5 sums, 50/50 tie-break on exact .5 sums (0.000 DC bias vs +0.125 for +2>>2).
            for (; ox + 16 <= hw; ox += 16) {
                uint8x16x2_t a0 = vld2q_u8(r0 + ox * 2), a1 = vld2q_u8(r1 + ox * 2);
                vst1q_u8(out + ox, vhaddq_u8(vrhaddq_u8(a0.val[0], a0.val[1]),
                                             vrhaddq_u8(a1.val[0], a1.val[1])));
            }
            for (; ox < hw; ox++) out[ox] = pq::chroma_box2x_zero_bias(r0[ox*2], r0[ox*2+1], r1[ox*2], r1[ox*2+1]);
        }
    }
}

void CpuScaler::scale_to_i420(const AVFrame* src, uint8_t* dstBase) {
    bool is_i420 = (src->format == AV_PIX_FMT_YUV420P || src->format == AV_PIX_FMT_YUVJ420P);
    if (g_.passthrough && is_i420 && src->width == g_.src_w && src->height == g_.src_h) {
        int hw = g_.dst_w / 2, hh = g_.dst_h / 2;
        uint8_t *dU = dstBase + g_.y_bytes(), *dV = dU + g_.uv_bytes();
        for (int y = 0; y < g_.dst_h; y++) memcpy(dstBase + (size_t)y * g_.dst_w, src->data[0] + (size_t)y * src->linesize[0], g_.dst_w);
        for (int y = 0; y < hh; y++) {
            memcpy(dU + (size_t)y * hw, src->data[1] + (size_t)y * src->linesize[1], hw);
            memcpy(dV + (size_t)y * hw, src->data[2] + (size_t)y * src->linesize[2], hw);
        }
        return;
    }
    if (g_.exact_2x && is_i420 && src->width == g_.src_w && src->height == g_.src_h) { neon_downscale_2x_i420(src, dstBase); return; }
    if (pq_scaler_ && is_i420 && src->width == g_.src_w && src->height == g_.src_h &&
        (src->width & 1) == 0 && (src->height & 1) == 0) {
        pq_scaler_->scale(src->data[0], src->linesize[0],
                          src->data[1], src->linesize[1],
                          src->data[2], src->linesize[2], dstBase);
        return;
    }

    if (g_.pad_w != g_.dst_w || g_.pad_h != g_.dst_h) {
        memset(dstBase, full_range_ ? 0 : 16, g_.y_bytes());
        memset(dstBase + g_.y_bytes(), 128, g_.uv_bytes() * 2);
    }
    int cw = std::min(g_.crop_w, src->width - g_.crop_x), ch = std::min(g_.crop_h, src->height - g_.crop_y);
    if (!sws_ || sws_fmt_ != src->format || sws_w_ != cw || sws_h_ != ch) {
        sws_ = sws_getCachedContext(sws_, cw, ch, (AVPixelFormat)src->format, g_.pad_w, g_.pad_h, AV_PIX_FMT_YUV420P, SWS_BICUBIC, nullptr, nullptr, nullptr);
        sws_fmt_ = src->format; sws_w_ = cw; sws_h_ = ch;
    }

    const uint8_t* srcData[4]{};
    const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get((AVPixelFormat)src->format);
    for (int p = 0; p < 4 && src->data[p]; p++) {
        int sx = (p == 1 || p == 2) && desc ? desc->log2_chroma_w : 0;
        int sy = (p == 1 || p == 2) && desc ? desc->log2_chroma_h : 0;
        int step = 1;
        if (desc) for (int c = 0; c < desc->nb_components; c++) if (desc->comp[c].plane == p) { step = desc->comp[c].step; break; }
        srcData[p] = src->data[p] + (size_t)(g_.crop_y >> sy) * src->linesize[p] + (size_t)(g_.crop_x >> sx) * step;
    }
    int hw = g_.dst_w / 2;
    uint8_t* dstData[4] = {
        dstBase + (size_t)g_.pad_y * g_.dst_w + g_.pad_x,
        dstBase + g_.y_bytes() + (size_t)(g_.pad_y / 2) * hw + (g_.pad_x / 2),
        dstBase + g_.y_bytes() + g_.uv_bytes() + (size_t)(g_.pad_y / 2) * hw + (g_.pad_x / 2), nullptr
    };
    int dstStride[4] = { g_.dst_w, hw, hw, 0 };
    sws_scale(sws_, srcData, src->linesize, 0, ch, dstData, dstStride);
}

} // namespace ffturbo
