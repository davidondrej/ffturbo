#!/usr/bin/env bash
set -euo pipefail

BIN="${1:-./ffturbo}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/ffturbo-test.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0

check_decode() {
  local f="$1" exp_w="$2" exp_h="$3" exp_codec="$4" exp_audio="${5:-1}"
  local err
  err="$(ffmpeg -v error -i "$f" -f null - 2>&1 || true)"
  if [[ -n "$err" ]]; then
    echo "FAIL [ffmpeg decode errors] $f: $err"
    FAIL=$((FAIL + 1)); return 1
  fi
  local info
  info="$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames -of csv=p=0 "$f")"
  local codec w h frames
  IFS=, read -r codec w h frames <<< "$info"
  if [[ "$codec" != "$exp_codec" || "$w" != "$exp_w" || "$h" != "$exp_h" ]]; then
    echo "FAIL [mismatch] $f: got ${codec} ${w}x${h}, expected ${exp_codec} ${exp_w}x${exp_h}"
    FAIL=$((FAIL + 1)); return 1
  fi
  local acount
  acount="$(ffprobe -v error -select_streams a -show_entries stream=index -of csv=p=0 "$f" | wc -l | tr -d ' ')"
  if [[ "$acount" != "$exp_audio" ]]; then
    echo "FAIL [audio streams] $f: got $acount, expected $exp_audio"
    FAIL=$((FAIL + 1)); return 1
  fi
  PASS=$((PASS + 1))
}

cat > "$TMP/qt_check.swift" << 'EOF'
import AVFoundation
import Foundation
let url = URL(fileURLWithPath: CommandLine.arguments[1])
let asset = AVURLAsset(url: url)
guard let track = asset.tracks(withMediaType: .video).first else { exit(2) }
let reader = try! AVAssetReader(asset: asset)
let out = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange])
reader.add(out)
guard reader.startReading() else { exit(3) }
var n = 0
while let _ = out.copyNextSampleBuffer() { n += 1 }
if reader.status != .completed || n == 0 {
  fputs("AVAssetReader failed: status=\(reader.status.rawValue) frames=\(n) err=\(String(describing: reader.error))\n", stderr)
  exit(4)
}
EOF
swiftc -suppress-warnings "$TMP/qt_check.swift" -o "$TMP/qt_check"

check_quicktime() {
  "$TMP/qt_check" "$1"
}

echo "Generating synthetic test inputs in $TMP..."

# 1. 1080p 30fps H.264 + AAC (4s, 2 GOPs)
ffmpeg -v error -y -f lavfi -i testsrc2=size=1920x1080:rate=30:duration=4 \
  -f lavfi -i sine=frequency=440:duration=4 \
  -c:v libx264 -preset ultrafast -g 60 -pix_fmt yuv420p -c:a aac -b:a 128k "$TMP/in_1080_h264.mp4"

# 2. 4K 30fps HEVC 8-bit + AAC (4s, 2 GOPs)
ffmpeg -v error -y -f lavfi -i testsrc2=size=3840x2160:rate=30:duration=4 \
  -f lavfi -i sine=frequency=520:duration=4 \
  -c:v hevc_videotoolbox -g 60 -b:v 12M -tag:v hvc1 -c:a aac -b:a 128k "$TMP/in_4k_hevc.mp4"

# 3. 1080p 30fps HEVC 10-bit (yuv420p10le) + AAC (3s)
ffmpeg -v error -y -f lavfi -i testsrc2=size=1920x1080:rate=30:duration=3 \
  -f lavfi -i sine=frequency=660:duration=3 \
  -c:v libx265 -preset ultrafast -x265-params keyint=45:log-level=error -pix_fmt yuv420p10le -tag:v hvc1 -c:a aac "$TMP/in_10bit_hevc.mp4"

# 4. 720p 60fps H.264 + AAC (3s)
ffmpeg -v error -y -f lavfi -i testsrc2=size=1280x720:rate=60:duration=3 \
  -f lavfi -i sine=frequency=880:duration=3 \
  -c:v libx264 -preset ultrafast -g 60 -pix_fmt yuv420p -c:a aac "$TMP/in_60fps.mp4"

# 5. Rotated portrait 1080p (coded 1920x1080 + 90 deg display rotation)
ffmpeg -v error -y -display_rotation:v:0 90 -i "$TMP/in_1080_h264.mp4" -c copy "$TMP/in_rotated.mp4"

# 6. MKV with Opus audio (tests MP4 auto-AAC fallback)
ffmpeg -v error -y -i "$TMP/in_1080_h264.mp4" -c:v copy -c:a libopus -b:a 96k "$TMP/in_opus.mkv"

echo "Running ffturbo test matrix..."

# T1: Same-res H.264 compression + CRF monotonicity
"$BIN" "$TMP/in_1080_h264.mp4" -o "$TMP/t1_crf18.mp4" --crf 18 -y -q
"$BIN" "$TMP/in_1080_h264.mp4" -o "$TMP/t1_crf28.mp4" --crf 28 -y -q
check_decode "$TMP/t1_crf18.mp4" 1920 1080 h264 1
check_decode "$TMP/t1_crf28.mp4" 1920 1080 h264 1
check_quicktime "$TMP/t1_crf18.mp4"
sz18=$(stat -f%z "$TMP/t1_crf18.mp4")
sz28=$(stat -f%z "$TMP/t1_crf28.mp4")
if (( sz28 >= sz18 )); then
  echo "FAIL [crf monotonicity] crf28 ($sz28) >= crf18 ($sz18)"; FAIL=$((FAIL + 1))
else
  PASS=$((PASS + 1))
fi

# T2: Bitrate mode (turbo + vt)
"$BIN" "$TMP/in_1080_h264.mp4" -o "$TMP/t2_br1.mp4" --bitrate 1M -y -q
"$BIN" "$TMP/in_1080_h264.mp4" -o "$TMP/t2_br6.mp4" --bitrate 6M -y -q
check_decode "$TMP/t2_br1.mp4" 1920 1080 h264 1
check_decode "$TMP/t2_br6.mp4" 1920 1080 h264 1
s1=$(stat -f%z "$TMP/t2_br1.mp4"); s6=$(stat -f%z "$TMP/t2_br6.mp4")
if (( s1 >= s6 )); then
  echo "FAIL [bitrate monotonicity] 1M ($s1) >= 6M ($s6)"; FAIL=$((FAIL + 1))
else
  PASS=$((PASS + 1))
fi

# T3: 4K HEVC -> 1080p (exact 2x fast path, turbo 4-pool) + QuickTime check
"$BIN" "$TMP/in_4k_hevc.mp4" -o "$TMP/t3_2x.mp4" --scale 1080p -y -q
check_decode "$TMP/t3_2x.mp4" 1920 1080 h264 1
check_quicktime "$TMP/t3_2x.mp4"

# T4: 4K HEVC -> same-res 4K HEVC output (--codec hevc) + QuickTime check
"$BIN" "$TMP/in_4k_hevc.mp4" -o "$TMP/t4_hevc.mp4" --codec hevc --crf 26 -y -q
check_decode "$TMP/t4_hevc.mp4" 3840 2160 hevc 1
check_quicktime "$TMP/t4_hevc.mp4"

# T5: Arbitrary scaling + aspect ratios (720p, 9:16 crop, 9:16 pad, contain)
"$BIN" "$TMP/in_4k_hevc.mp4" -o "$TMP/t5_720p.mp4" --scale 720p -y -q
check_decode "$TMP/t5_720p.mp4" 1280 720 h264 1

"$BIN" "$TMP/in_1080_h264.mp4" -o "$TMP/t5_crop.mp4" --scale 720x1280 --fit crop -y -q
check_decode "$TMP/t5_crop.mp4" 720 1280 h264 1

"$BIN" "$TMP/in_1080_h264.mp4" -o "$TMP/t5_pad.mp4" --scale 720x1280 --fit pad -y -q
check_decode "$TMP/t5_pad.mp4" 720 1280 h264 1

"$BIN" "$TMP/in_1080_h264.mp4" -o "$TMP/t5_contain.mp4" --scale 720x1280 --fit contain -y -q
check_decode "$TMP/t5_contain.mp4" 720 406 h264 1

# T6: 10-bit HEVC input (both turbo and pure x264 CPU path)
"$BIN" "$TMP/in_10bit_hevc.mp4" -o "$TMP/t6_10bit_turbo.mp4" --scale 720p -y -q
check_decode "$TMP/t6_10bit_turbo.mp4" 1280 720 h264 1
"$BIN" "$TMP/in_10bit_hevc.mp4" -o "$TMP/t6_10bit_x264.mp4" --mode x264 --scale 720p -y -q
check_decode "$TMP/t6_10bit_x264.mp4" 1280 720 h264 1

# T7: 60fps preserve and 60fps -> 30fps resample
"$BIN" "$TMP/in_60fps.mp4" -o "$TMP/t7_60.mp4" -y -q
check_decode "$TMP/t7_60.mp4" 1280 720 h264 1
"$BIN" "$TMP/in_60fps.mp4" -o "$TMP/t7_30.mp4" --fps 30 -y -q
check_decode "$TMP/t7_30.mp4" 1280 720 h264 1
f60="$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$TMP/t7_60.mp4")"
f30="$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$TMP/t7_30.mp4")"
if (( f60 < 170 || f30 < 85 || f30 > 95 )); then
  echo "FAIL [fps resample] f60=$f60 f30=$f30"; FAIL=$((FAIL + 1))
else
  PASS=$((PASS + 1))
fi

# T8: Engine modes (vt only, x264 only, preset medium)
"$BIN" "$TMP/in_1080_h264.mp4" -o "$TMP/t8_vt.mp4" --mode vt --scale 720p -y -q
check_decode "$TMP/t8_vt.mp4" 1280 720 h264 1
check_quicktime "$TMP/t8_vt.mp4"
"$BIN" "$TMP/in_1080_h264.mp4" -o "$TMP/t8_x264.mp4" --mode x264 --preset medium --scale 720p -y -q
check_decode "$TMP/t8_x264.mp4" 1280 720 h264 1

# T9: Rotation display matrix preservation
"$BIN" "$TMP/in_rotated.mp4" -o "$TMP/t9_rot.mp4" --scale 720p -y -q
check_decode "$TMP/t9_rot.mp4" 1280 720 h264 1
rot="$(ffprobe -v error -select_streams v:0 -show_entries stream_side_data=rotation -of csv=p=0 "$TMP/t9_rot.mp4")"
if [[ "$rot" != "90" && "$rot" != "-90" ]]; then
  echo "FAIL [rotation] got '$rot', expected 90/-90"; FAIL=$((FAIL + 1))
else
  PASS=$((PASS + 1))
fi

# T10: Audio modes (aac, none, MKV+Opus auto-AAC)
"$BIN" "$TMP/in_1080_h264.mp4" -o "$TMP/t10_aac.mp4" --audio aac --scale 720p -y -q
check_decode "$TMP/t10_aac.mp4" 1280 720 h264 1
"$BIN" "$TMP/in_1080_h264.mp4" -o "$TMP/t10_none.mp4" --audio none --scale 720p -y -q
check_decode "$TMP/t10_none.mp4" 1280 720 h264 0
"$BIN" "$TMP/in_opus.mkv" -o "$TMP/t10_mkv.mp4" --scale 720p -y -q
check_decode "$TMP/t10_mkv.mp4" 1280 720 h264 1

# T11: Refuse overwrite without -y
if "$BIN" "$TMP/in_1080_h264.mp4" -o "$TMP/t10_none.mp4" -q 2>/dev/null; then
  echo "FAIL [overwrite protection] succeeded without -y"; FAIL=$((FAIL + 1))
else
  PASS=$((PASS + 1))
fi

echo "=== verify.sh: $PASS passed, $FAIL failed ==="
(( FAIL == 0 ))
