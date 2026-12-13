# AGENTS.md

Instructions for AI coding agents working on `ffturbo`, an Apple Silicon video engine.

## Core engineering philosophy (ADR 0001)

- **Apple Silicon hardware is the only real limit.** Never assume an existing library, wrapper, or codec tool is already near the ceiling. Assume we can build it faster from first principles.
- **Build from scratch with minimal third-party dependencies.** Prefer native low-level code (C++20, Objective-C++, Metal compute shaders, ARM64 NEON intrinsics, VideoToolbox, AudioToolbox, CoreVideo, `mmap` I/O) over general-purpose third-party libraries.
- **Actively shrink dependencies over time.** Current Homebrew `ffmpeg` (`libavformat`, `libavcodec`, `libswscale`, `libswresample`) and `x264` links are stepping stones, not permanent architecture. Replacing them with faster native Apple Silicon implementations is a primary goal.
- **Never add new third-party dependencies** without explicit user approval.
- **Fewer LOC is better.** Keep modules small, direct, and readable. Delete dead code and avoid unnecessary abstractions.

## Project-level agent skills (ADR 0002)

- This public repository ships **focused, verb-named project-level agent skills** under `.agents/skills/` (`encode`, `cut`, `probe`, `benchmark`, plus a `.claude/skills` symlink) so users' AI agents auto-discover them with zero install step.
- Keep project-level skills modular and targeted (one clear verb per skill, not one giant mega-skill).
- Whenever CLI flags, cutting/encoding behavior, JSON schemas, or optimization workflows change, update the matching skills in the same change.

## Architecture Decision Records

- ADRs live in `docs/adr/` as `NNNN-short-slug.md` (see `docs/adr/0001-build-from-scratch-for-apple-silicon.md` and `docs/adr/0002-ship-project-level-agent-skills.md`).
- Read `docs/adr/` before making architectural decisions. Newer ADRs supersede older ones.

## Codebase layout

- `src/types.hpp` — shared structs, timeline model, work-stealing `Pipeline`
- `src/cli.cpp` — CLI parsing (`probe`, `--dry-run`, `--json`, `--version`), JSON/text output, geometry, timeline, Apple Silicon `sysctl` auto-tuning
- `src/decoder.mm` — VideoToolbox HW decode + multi-worker CPU decode + cut/FPS remapping
- `src/scaler.hpp`, `src/scaler.mm` — zero-copy passthrough, Metal GPU shaders, ARM64 NEON 2x Lanczos2, general fallback
- `src/encoder.mm` — zero-flush VideoToolbox H.264/HEVC pool, Dual-SPS `avcC` merger, direct `<x264.h>` pool
- `src/muxer.mm` — MP4/MOV/MKV GOP demux, stream-copy passthrough, faststart muxer, parallel sample-accurate audio
- `src/main.mm` — startup and pipeline orchestration
- `tests/verify.sh` — automated correctness, QuickTime `AVAssetReader`, and A/V sync test suite

## Build, test, and optimization rules

```sh
make          # builds ./ffturbo with -O3 -mcpu=native -Wall -Wextra
make test     # runs tests/verify.sh (must pass 100% with 0 errors)
```

- **Zero compiler warnings** under `-Wall -Wextra`.
- **Never game benchmarks.** Every optimization must keep `make test` green, produce zero FFmpeg and Apple `AVAssetReader` decode errors, and hold VMAF/SSIM and file size within bounds.
- **Measure on real hardware.** Log real end-to-end timings (median of 3 runs) before keeping any optimization commit; revert changes that add complexity without a clear speedup beyond run-to-run noise.
- **Keep the repo clean.** Never commit `.mp4`/media files, personal paths, credentials, or scratch logs (`results.tsv`, `run.log`).
