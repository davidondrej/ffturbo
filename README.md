# ffturbo

`ffturbo` is an **Apple Silicon video engine** — built from scratch to be the fastest possible way to re-encode, scale, and cut video on M-series Macs.

![ffturbo vs ffmpeg benchmark on Apple M3 Max](docs/assets/ffturbo-vs-ffmpeg.png)

## Install

Requires macOS on Apple Silicon (`arm64`) with Xcode Command Line Tools (`xcode-select --install`):

```sh
brew install davidondrej/tap/ffturbo
```

Upgrade later with `brew upgrade ffturbo`.

To link the bundled AI agent skills globally after a Homebrew install:

```sh
mkdir -p ~/.agents/skills && ln -sfn "$(brew --prefix)/share/ffturbo/skills/"* ~/.agents/skills/
```

## Philosophy: from scratch for Apple Silicon

Apple Silicon hardware is the only real limit. Existing media tools and wrappers leave most of the chip idle. FFmpeg picks either CPU or VideoToolbox, ignores the GPU for scaling, and bottlenecks hardware HEVC decoding through a synchronous wrapper.

`ffturbo` is built around a simple rule documented in [ADR 0001](docs/adr/0001-build-from-scratch-for-apple-silicon.md): assume every existing library can be beaten, write low-level native code from scratch, and keep third-party dependencies as small as possible. Today `ffturbo` combines custom Metal compute shaders, hand-written ARM64 NEON intrinsics, direct VideoToolbox sessions, and parallel GOP work-stealing, with the goal of replacing remaining third-party library dependencies (`libavformat`, `libswscale`, `libswresample`, `x264`) with faster native Apple Silicon code over time.

## Bundled agent skills

`ffturbo` ships four focused, verb-named project-level agent skills directly in [.agents/skills/](.agents/skills/) (with a `.claude/skills` symlink for Claude Code — see [ADR 0002](docs/adr/0002-ship-project-level-agent-skills.md)). When people open this repo in Codex, Claude Code, Cursor, Cloudroom, or Antigravity, their AI agents discover these skills automatically with zero setup:

- `encode` — re-encode, compress, scale, crop/pad aspect ratios, change FPS, or encode HEVC
- `cut` — trim start/end, remove middle ranges, and choose between `--fast-cut` and smart H.264 GOP passthrough
- `probe` — inspect video/audio streams, bit depth, rotation, and GOP layout via `ffturbo probe --json`
- `benchmark` — profile worker pools (`--stats` / `--json`), compare against `ffmpeg`, and run `make test`

To also link these skills globally into `~/.agents/skills/`, run `make install-skills`.

## How it works

- Input videos (MP4, MOV, MKV) are demuxed into independent GOPs on an atomic work-stealing queue so hardware and CPU workers stay balanced.
- Same-resolution encodes pass hardware-decoded `IOSurface` frames straight to VideoToolbox with zero GPU dispatch and zero copy.
- Exact 2x downscales (such as 4K to 1080p) run specialized Metal 9-tap Lanczos2 and L2-hot ARM64 NEON Lanczos2 kernels.
- Arbitrary resolutions, crop/pad aspect changes, and 10-bit inputs run on parameterized Metal shaders and per-thread CPU scalers.
- Dual Media Engine VideoToolbox encoders and persistent zero-flush `libx264` workers encode GOPs in parallel, merged into one QuickTime-compatible `avc1` MP4 via Dual-SPS `avcC` (or `hvc1` for HEVC).
- Cutting and trimming skip dropped GOPs before decode, stream-copy interior H.264 GOPs untouched via Dual-SPS smart passthrough, and sample-trim audio tracks in parallel with 3ms seam fades.

## Benchmarks (Apple M3 Max)

Measured end-to-end on a 5m 30s 4K HEVC MP4 (803 MB, 9,890 frames, 3 AAC audio tracks, faststart MP4; frame-locked 300-frame VMAF):

- **4K HEVC → 1080p H.264:** `ffturbo --scale 1080p` **9.42s** (1,050 fps, 123.5 MB, 92.96 VMAF) vs `ffmpeg` `libx264 veryfast` 23.31s (2.47×), `libx264 medium` 29.56s (3.14×), `libx264 slow` 38.49s (4.09×), full VideoToolbox 48.53s (5.15×, 81.57 VMAF)
- **4K → 4K H.264 compression:** `ffturbo --crf 24` **22.61s** (437 fps, 171.9 MB) vs `ffmpeg` `libx264 medium` 59.98s (2.65×), `h264_videotoolbox` 89.82s (3.97×)
- **4K → 4K HEVC compression:** `ffturbo --codec hevc --crf 26` **50.14s** (197 fps, 116.1 MB) vs `ffmpeg` `hevc_videotoolbox` 96.24s (1.92×, 193.9 MB)
- **4K → 9:16 vertical crop:** `ffturbo --scale 1080x1920 --fit crop` **9.10s** (1,086 fps) vs `ffmpeg` `libx264 medium` 23.36s (2.57×)
- **4K trim + 2 middle cuts + 1080p + 3 AAC tracks:** `ffturbo` **7.06s** (1,094 fps) vs `ffmpeg` `filter_complex + veryfast` 22.18s (3.14×)
- **Smart H.264 cut (5m 30s 1080p, trim + 2 middle cuts):** `ffturbo` **1.94s** (3,968 fps, 128 copied / 6 boundary GOPs) vs `ffmpeg` frame-exact trim/concat 8.31s (4.28×)
- **Lossless keyframe cut (`--fast-cut`, 4K HEVC):** `ffturbo` **0.52s** (11,117 fps, 0ms A/V drift) vs `ffmpeg` 3× `-c copy` + concat 0.59s (43ms drift)

All outputs decode with zero errors in FFmpeg and Apple AVFoundation (`AVAssetReader`).

## Usage

```sh
# Same-resolution compression (keep original size and fps, reduce file size)
ffturbo input.mp4 -o smaller.mp4 --crf 24
ffturbo input.mp4 -o smaller.mp4 --codec hevc --crf 26
ffturbo input.mp4 -o smaller.mp4 --bitrate 8M

# Scale by shorthand or dimensions
ffturbo input.mp4 -o out.mp4 --scale 1080p
ffturbo input.mp4 -o out.mp4 --scale 720p
ffturbo input.mp4 -o out.mp4 --scale 1280:-2

# Aspect ratio conversion (16:9 to 9:16 vertical)
ffturbo input.mp4 -o vertical.mp4 --scale 1080x1920 --fit crop
ffturbo input.mp4 -o letterbox.mp4 --scale 1080x1920 --fit pad

# Trim and cut (smart GOP passthrough on H.264, exact audio sync)
ffturbo input.mp4 -o trimmed.mp4 --trim 0:02.5-5:20
ffturbo input.mp4 -o edited.mp4 --cut 0:12-0:45,2:10-2:30
ffturbo input.mp4 -o fast.mp4 --trim 0:10-2:00 --fast-cut
ffturbo input.mp4 -o cut1080.mp4 --trim 0:02-5:25 --cut 1:10-1:45 --scale 1080p

# Inspect metadata and preview execution plans (agent-friendly JSON)
ffturbo probe input.mp4 --json
ffturbo input.mp4 -o out.mp4 --scale 1080p --dry-run --json
ffturbo input.mp4 -o out.mp4 --scale 1080p --json
ffturbo --version

# Frame rate, audio, and engine controls
ffturbo input.mp4 -o out.mp4 --fps 30 --audio aac
ffturbo input.mp4 -o out.mp4 --mode vt
ffturbo input.mp4 -o out.mp4 --mode x264 --preset medium
```

Run `ffturbo --help` for all options and worker tuning flags.

## Build from source

Requires macOS on Apple Silicon (`arm64`), Xcode Command Line Tools (`clang++`), and Homebrew `ffmpeg` + `x264`:

```sh
brew install ffmpeg x264
make
make test
make install          # installs ffturbo into $(PREFIX)/bin (default: Homebrew prefix)
make install-skills   # optional: symlink skills into ~/.agents/skills/
```

## Architecture docs

- [AGENTS.md](AGENTS.md) covers contributor and AI agent guidelines.
- [docs/adr/](docs/adr/) holds Architecture Decision Records ([0001](docs/adr/0001-build-from-scratch-for-apple-silicon.md), [0002](docs/adr/0002-ship-project-level-agent-skills.md)).

## Planned next

- Locked autoresearch benchmark harness for autonomous low-level hill climbing
- Streaming GOP muxer to cut peak 4K RAM usage
- Native zero-copy `mmap` MP4 demuxer and streaming muxer (replacing `libavformat`)
- Native Metal/NEON 10-bit and arbitrary scalers (replacing `libswscale`)
- Prebuilt Apple Silicon release bottles once third-party deps are removed

## License

MIT. See [LICENSE](LICENSE).
