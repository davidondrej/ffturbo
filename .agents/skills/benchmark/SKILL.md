---
name: benchmark
description: 'Profile ffturbo worker pools, benchmark speed and file size against ffmpeg on Apple Silicon, tune concurrency flags, and validate correctness with make test. Use when measuring throughput, diagnosing bottlenecks, or verifying low-level engine optimizations.'
---

# Benchmark and profile ffturbo

Measure real end-to-end performance on Apple Silicon hardware and verify correctness before keeping any optimization.

## Build and baseline check

```sh
make
make test
```

Never benchmark a build with compiler warnings (`-Wall -Wextra`) or failing `make test` checks.

## Profile pool timings

Use `--stats` (human) or `--json` (scriptable) to see where time is spent across startup, decode, encode, and mux:

```sh
./ffturbo input.mp4 -o /tmp/bench.mp4 --scale 1080p --stats -y
./ffturbo input.mp4 -o /tmp/bench.mp4 --scale 1080p --json -y
```

Key JSON fields to inspect:
- `timings_sec`: `startup`, `engine`, `mux`, `total`
- `fps` and `speed_x` (realtime multiplier)
- `gops`: `hw_dec`, `cpu_dec`, `vt_enc`, `x264_enc` (check load balance across pools)
- `compression_ratio` and `out_bytes` (watch for file-size regressions)

## Tune worker pools

Override auto-tuned counts to isolate bottlenecks:

```sh
./ffturbo input.mp4 -o /tmp/bench.mp4 --scale 1080p \
  --dec-workers 4 --dec-threads 2 --enc-workers 8 --vt-encoders 2 --json -y
```

Compare single engines with `--mode vt` (hardware only) or `--mode x264` (CPU only).

## Fair comparison rules

- Run a warm-up pass, then take the **median of 3 runs** for both `ffturbo` and `ffmpeg`.
- Record wall time, fps, output size, and frame-locked VMAF/SSIM (never use fast `-ss` seeks for VMAF — trim by frame index so frames stay aligned).
- Delete temporary `.mp4` files after measuring; never commit media or scratch logs (`results.tsv`, `run.log`).

## Mandatory verification loop

After any code change:
1. Run `make` — verify zero warnings.
2. Run `make test` — verify 100% pass (FFmpeg decode, QuickTime `AVAssetReader`, A/V sync, JSON/dry-run/probe checks).
3. Revert any optimization that adds complexity without a clear speedup beyond run-to-run noise.
