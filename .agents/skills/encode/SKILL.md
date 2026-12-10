---
name: encode
description: 'Re-encode, compress, resize, crop or pad aspect ratios, change FPS, or transcode to HEVC using ffturbo on Apple Silicon. Use when shrinking video size, downscaling (e.g. 4K to 1080p), making 9:16 vertical clips, or converting codecs. For trimming or cutting segments, use the cut skill.'
---

# Encode with ffturbo

Use `ffturbo` to saturate Apple Silicon Media Engines, Metal GPU, and CPU cores in parallel.

## Check setup

```sh
BIN="$(command -v ffturbo || echo ./ffturbo)"
"$BIN" --version
```

If missing, build from repo root with `make` (requires `brew install ffmpeg x264`).

## Standard agent workflow

1. Inspect the input first:
   ```sh
   "$BIN" probe input.mp4 --json
   ```
2. Preview the resolved geometry, engine mode, and worker plan without writing a file:
   ```sh
   "$BIN" input.mp4 -o out.mp4 --scale 1080p --dry-run --json
   ```
3. Run the encode with `--json` (add `-y` only when overwriting an existing output is intended):
   ```sh
   "$BIN" input.mp4 -o out.mp4 --scale 1080p --json
   ```

## Common recipes

```sh
# Same-resolution compression (zero-copy passthrough, smaller file)
"$BIN" input.mp4 -o smaller.mp4 --crf 24 --json

# 4K to 1080p (triggers exact 2x Metal/NEON Lanczos2 fast path + 4-pool H.264)
"$BIN" input.mp4 -o 1080p.mp4 --scale 1080p --json

# 16:9 to 9:16 vertical (center crop or letterbox pad)
"$BIN" input.mp4 -o vertical.mp4 --scale 1080x1920 --fit crop --json
"$BIN" input.mp4 -o padded.mp4 --scale 1080x1920 --fit pad --json

# Target file size via bitrate (overrides --crf)
"$BIN" input.mp4 -o web.mp4 --bitrate 6M --json

# Same-res or scaled HEVC (dual VideoToolbox hardware encoders)
"$BIN" input.mp4 -o hevc.mp4 --codec hevc --crf 26 --json

# Resample frame rate or re-encode/strip audio
"$BIN" input.mp4 -o 30fps.mp4 --fps 30 --audio aac --json
```

## Speed and quality rules

- Leave `--mode turbo` (default) for H.264 — it combines VideoToolbox and `libx264` via Dual-SPS `avcC` for peak throughput.
- Prefer `--scale 1080p` on 4K input to hit the `2x-fast` kernel path (`scale_path` in `--dry-run`).
- Use `--codec hevc` when smaller files matter more than raw H.264 speed.
- Use `--mode x264 --preset medium` only when minimizing file size beats speed.
- Check `"$BIN" --help` for full flag details.

## Verify output

Confirm the JSON response has `"ok": true`, non-zero `frames` and `out_bytes`, and the expected `dst.width` / `dst.height`. On failure (`"ok": false`, exit code `1`), read the `error` field, fix the flag or path, and re-run.
