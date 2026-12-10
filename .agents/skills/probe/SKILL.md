---
name: probe
description: 'Inspect video and audio metadata, resolution, FPS, bit depth, rotation, GOP structure, and smart-cut eligibility using ffturbo probe. Use before encoding or cutting to pick the fastest flags, or when inspecting a video file''s technical properties.'
---

# Probe media with ffturbo

`ffturbo probe` scans container headers and GOP structure without loading packet payloads into RAM or initializing Metal.

## Check setup

```sh
BIN="$(command -v ffturbo || echo ./ffturbo)"
"$BIN" --version
```

## Commands

```sh
# Machine-readable JSON (preferred for agents)
"$BIN" probe input.mp4 --json

# Concise human-readable summary
"$BIN" probe input.mp4
```

## JSON output shape

```json
{
  "ok": true,
  "file": "input.mp4",
  "size_bytes": 803241920,
  "format": "mov,mp4,m4a,3gp,3g2,mj2",
  "duration_sec": 330.000,
  "video": {
    "codec": "hevc",
    "width": 3840,
    "height": 2160,
    "fps": 30.000,
    "frames": 9890,
    "gops": 165,
    "max_gop_frames": 60,
    "bit_depth": 8,
    "rotation": 0,
    "bitrate_bps": 19400000,
    "smart_cut_ready": false
  },
  "audio": [
    {"index": 1, "codec": "aac", "sample_rate": 48000, "channels": 2, "bitrate_bps": 128000}
  ]
}
```

## How to act on the result

- **`smart_cut_ready: true`** — H.264 `avc1` input supports zero-loss interior GOP passthrough during frame-exact cuts (`cut` skill).
- **`smart_cut_ready: false`** (e.g. HEVC) — use `--fast-cut` for instant keyframe trims, or normal `--trim`/`--cut` for frame-exact re-encoding.
- **`width: 3840, height: 2160`** — `--scale 1080p` hits the exact `2x-fast` Metal/NEON Lanczos2 path (`encode` skill).
- **`bit_depth: 10`** — handled automatically via the 10-bit fallback path.
- **`rotation != 0`** — display matrix rotation is preserved automatically on output.
- **`audio` codec is non-AAC/MP3** (e.g. `opus` in MKV) — `ffturbo` auto-transcodes audio to AAC for MP4 compatibility.
