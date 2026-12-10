# ffturbo

The goal of `ffturbo` is to be the fastest possible video re-encoding and re-rendering tool optimized for Apple Silicon hardware.

## Why

Existing media tools leave most of an Apple Silicon chip idle during a transcode. FFmpeg picks either CPU or VideoToolbox, ignores the GPU for scaling, and bottlenecks hardware HEVC decoding through a synchronous wrapper.

`ffturbo` splits a video across keyframes and drives every engine on the chip at the same time: the Media Engine hardware decoders, CPU decode threads, Metal GPU compute shaders, ARM64 NEON SIMD cores, hardware VideoToolbox encoders, and direct `libx264` workers.

## How it works

- Input MP4s are demuxed into independent GOPs on an atomic work-stealing queue so hardware and CPU workers stay balanced.
- Hardware-decoded frames stay on `IOSurface` and scale on the Metal GPU with a cached `MTLBinaryArchive`.
- CPU-decoded frames scale in L2 cache with hand-written ARM64 NEON 4-tap Lanczos2 intrinsics, avoiding GPU memory-pinning overhead.
- Dual Media Engine VideoToolbox H.264 encoders and persistent zero-flush `libx264` workers encode GOPs in parallel.
- Hardware and CPU H.264 streams use separate SPS IDs (`0` and `1`) inside one standard `avc1` `avcC` header so the output MP4 plays cleanly in QuickTime.

## Early prototype benchmark

Measured on an Apple M3 Max (16-core CPU, 40-core GPU, dual Media Engines) transcoding a 5m 30s 4K HEVC MP4 (9,890 frames) to 1080p H.264 with audio stream copy:

- `ffmpeg` (`libx264 -preset slow -crf 20`): 39.4s (97.86 VMAF, 0.9943 SSIM)
- `ffturbo` (4-pool prototype): 9.01s, 1,143 fps (97.86 VMAF, 0.9953 SSIM)

All frames decoded cleanly in both FFmpeg and Apple AVFoundation.

## Status

Early prototype. The current binary in `src/ffturbo.mm` validates the core 4-pool engine on 4K HEVC to 1080p H.264 MP4 transcoding.

Planned next steps:

- Clean CLI interface for re-encoding, size reduction at native resolution, scaling, trimming, and remuxing
- Dynamic resolution, pixel format, and codec support (H.264, HEVC, ProRes)
- Hardware auto-tuning across M1, M2, M3, and M4 variants
- Streaming MP4 muxing while final GOPs finish encoding
- Reproducible benchmark and verification suite

## Requirements

- macOS on Apple Silicon (arm64)
- Xcode Command Line Tools (`clang++`)
- Homebrew `ffmpeg` and `x264`

```sh
brew install ffmpeg x264
```

## Build and run

```sh
make
./ffturbo input.mp4 output.mp4
```

Run `./ffturbo --help` for prototype tuning flags.

## License

MIT. See [LICENSE](LICENSE).
