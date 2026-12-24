---
name: cut
description: 'Trim start/end timestamps and remove middle sections of video using ffturbo with instant keyframe copy, smart H.264 GOP passthrough, or frame-exact cutting with synced audio. Use when trimming intros/outros, removing dead air, or clipping ranges. For compression or scaling without cuts, use the encode skill.'
---

# Cut and trim with ffturbo

`ffturbo` skips dropped GOPs before decoding, stream-copies untouched interior H.264 GOPs via Dual-SPS, and sample-trims audio tracks in parallel with 3ms anti-click fades.

## Check setup

```sh
BIN="$(command -v ffturbo || echo ./ffturbo)"
"$BIN" --version
```

If missing, build from repo root with `make`.

## Pick the right cut mode

1. **Instant keyframe cut (`--fast-cut`)** — sub-second lossless stream copy on any codec (H.264 or HEVC). `--trim` snaps outward to keyframes; `--cut` must land on keyframes, or it exits with the exact range to use. Cannot combine with `--scale`, `--crf`, `--bitrate`, `--fps`, or `--codec`.
2. **Smart H.264 cut (default when no re-encode flags)** — frame-exact cuts on H.264 (`smart_cut_ready: true`). Interior closed GOPs stream-copy untouched; only boundary GOPs re-encode.
3. **Cut + encode in one pass** — combine `--trim`/`--cut` with `--scale`, `--crf`, or `--codec`. Dropped GOPs are skipped before decode so cutting speeds up the encode.

## Standard agent workflow

1. Probe the file to verify duration and `smart_cut_ready`:
   ```sh
   "$BIN" probe input.mp4 --json
   ```
2. Preview kept ranges and copied vs re-encoded GOP counts:
   ```sh
   "$BIN" input.mp4 -o edited.mp4 --trim 0:02.5-5:20 --cut 1:10-1:45 --dry-run --json
   ```
3. Run the cut with `--json`:
   ```sh
   "$BIN" input.mp4 -o edited.mp4 --trim 0:02.5-5:20 --cut 1:10-1:45 --json
   ```

## Common recipes

```sh
# Trim start and end (supports SS.ms, MM:SS, HH:MM:SS, or end)
"$BIN" input.mp4 -o trimmed.mp4 --trim 0:05-2:30 --json
"$BIN" input.mp4 -o tail.mp4 --start 0:10 --json

# Remove multiple middle sections (comma-separated or repeatable --cut)
"$BIN" input.mp4 -o clean.mp4 --cut 0:12-0:45,2:10-2:30 --json

# Sub-second lossless keyframe trim (4K HEVC or H.264)
"$BIN" input.mp4 -o clip.mp4 --trim 0:30-1:45 --fast-cut --json

# Frame-exact trim + cuts + 1080p downscale in one pass
"$BIN" input.mp4 -o final.mp4 --trim 0:02-5:20 --cut 1:10-1:45 --scale 1080p --json
```

## Audio sync rules

- When cutting without `--fast-cut`, audio defaults to `--audio aac` so every track is sample-trimmed to the exact keep ranges with 3ms fades.
- Pass `--audio copy` only when keyframe-level audio alignment is acceptable, or `--audio none` to strip audio.

## Verify output

Confirm `"ok": true`, check `duration_sec` matches the sum of `keep_ranges` from `--dry-run`, and verify `gops.copy > 0` when expecting `smart-cut` or `stream-copy`.
