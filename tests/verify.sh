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

# 7. 10s (5 GOPs) 720p H.264 + AAC for cutting, smart-passthrough, and A/V sync tests
ffmpeg -v error -y -f lavfi -i testsrc2=size=1280x720:rate=30:duration=10 \
  -f lavfi -i sine=frequency=440:duration=10 \
  -c:v libx264 -preset ultrafast -g 60 -keyint_min 60 -sc_threshold 0 -pix_fmt yuv420p -c:a aac -b:a 128k "$TMP/in_10s_h264.mp4"

check_duration() {
  local f="$1" exp_s="$2" tol_s="${3:-0.12}"
  local vd ad
  vd="$(ffprobe -v error -select_streams v:0 -show_entries stream=duration -of csv=p=0 "$f")"
  ad="$(ffprobe -v error -select_streams a:0 -show_entries stream=duration -of csv=p=0 "$f")"
  python3 - "$f" "$vd" "$ad" "$exp_s" "$tol_s" << 'PY'
import sys
f, vd, ad, exp, tol = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
if abs(vd - exp) > tol or abs(ad - exp) > tol or abs(vd - ad) > tol:
    print(f"FAIL [duration/sync] {f}: video={vd:.3f}s audio={ad:.3f}s expected={exp:.3f}s (tol={tol}s)")
    sys.exit(1)
PY
  PASS=$((PASS + 1))
}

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

# T12: Smart H.264 passthrough (trim + middle cut, interior GOPs copied + boundary Dual-SPS)
t12_out="$("$BIN" "$TMP/in_10s_h264.mp4" -o "$TMP/t12_smart.mp4" --trim 0:00.5-0:09.5 --cut 0:03.2-0:05.7 --stats -y)"
check_decode "$TMP/t12_smart.mp4" 1280 720 h264 1
check_quicktime "$TMP/t12_smart.mp4"
check_duration "$TMP/t12_smart.mp4" 6.50 0.12
if ! grep -q "smart-cut" <<< "$t12_out" || ! grep -q "Copy 1" <<< "$t12_out"; then
  echo "FAIL [smart-cut stats] expected smart-cut with copied interior GOP: $t12_out"; FAIL=$((FAIL + 1))
else
  PASS=$((PASS + 1))
fi

# T13: Multi-range middle cuts (including cut inside a single GOP)
"$BIN" "$TMP/in_10s_h264.mp4" -o "$TMP/t13_multi.mp4" --cut 0:00.5-0:01.5,0:04.0-0:06.0,0:08.5-0:09.5 -y -q
check_decode "$TMP/t13_multi.mp4" 1280 720 h264 1
check_quicktime "$TMP/t13_multi.mp4"
check_duration "$TMP/t13_multi.mp4" 6.00 0.12

# T14: --fast-cut lossless stream copy on 4K HEVC
t14_out="$("$BIN" "$TMP/in_4k_hevc.mp4" -o "$TMP/t14_fast.mp4" --trim 0:01-0:03 --fast-cut --stats -y)"
check_decode "$TMP/t14_fast.mp4" 3840 2160 hevc 1
check_quicktime "$TMP/t14_fast.mp4"
if ! grep -q "stream-copy" <<< "$t14_out"; then
  echo "FAIL [fast-cut mode] expected stream-copy: $t14_out"; FAIL=$((FAIL + 1))
else
  PASS=$((PASS + 1))
fi

# T15: Frame-exact cut + scale combined on 4K HEVC
"$BIN" "$TMP/in_4k_hevc.mp4" -o "$TMP/t15_cut_scale.mp4" --start 0:00.5 --cut 0:01.5-0:02.5 --scale 720p -y -q
check_decode "$TMP/t15_cut_scale.mp4" 1280 720 h264 1
check_quicktime "$TMP/t15_cut_scale.mp4"
check_duration "$TMP/t15_cut_scale.mp4" 2.50 0.12

# T16: Explicit --audio copy with trim + cut
"$BIN" "$TMP/in_10s_h264.mp4" -o "$TMP/t16_acopy.mp4" --trim 0:01-0:08 --cut 0:03-0:05 --audio copy -y -q
check_decode "$TMP/t16_acopy.mp4" 1280 720 h264 1
check_duration "$TMP/t16_acopy.mp4" 5.00 0.15

# T17: --version (text + --json)
ver_txt="$("$BIN" --version)"
ver_json="$("$BIN" --version --json)"
python3 - "$ver_txt" "$ver_json" << 'PY'
import json, sys
assert "ffturbo" in sys.argv[1]
d = json.loads(sys.argv[2])
assert d["ok"] is True and d["version"] and d["arch"] == "arm64"
PY
PASS=$((PASS + 1))

# T18: probe (H.264 smart-cut, 10-bit HEVC, rotated, MKV/Opus)
probe_h264="$("$BIN" probe "$TMP/in_10s_h264.mp4" --json)"
probe_10b="$("$BIN" probe "$TMP/in_10bit_hevc.mp4" --json)"
probe_rot="$("$BIN" probe "$TMP/in_rotated.mp4" --json)"
probe_mkv="$("$BIN" probe "$TMP/in_opus.mkv" --json)"
"$BIN" probe "$TMP/in_4k_hevc.mp4" >/dev/null
python3 - "$probe_h264" "$probe_10b" "$probe_rot" "$probe_mkv" << 'PY'
import json, sys
h, b10, rot, mkv = [json.loads(x) for x in sys.argv[1:]]
assert h["ok"] and h["video"]["codec"] == "h264" and h["video"]["gops"] == 5 and h["video"]["smart_cut_ready"] is True
assert h["video"]["frames"] == 300 and len(h["audio"]) == 1 and h["audio"][0]["codec"] == "aac"
assert b10["ok"] and b10["video"]["bit_depth"] == 10 and b10["video"]["smart_cut_ready"] is False
assert rot["ok"] and abs(rot["video"]["rotation"]) == 90
assert mkv["ok"] and mkv["audio"][0]["codec"] == "opus"
PY
PASS=$((PASS + 1))

# T19: --dry-run (text + --json, never creates output file, accurate smart-cut plan)
dry_out="$TMP/t19_never_written.mp4"
dry_json="$("$BIN" "$TMP/in_10s_h264.mp4" -o "$dry_out" --trim 0:00.5-0:09.5 --cut 0:03.2-0:05.7 --dry-run --json)"
"$BIN" "$TMP/in_4k_hevc.mp4" -o "$dry_out" --scale 1080p --dry-run >/dev/null
if [[ -e "$dry_out" ]]; then
  echo "FAIL [dry-run] created output file $dry_out"; FAIL=$((FAIL + 1))
else
  PASS=$((PASS + 1))
fi
python3 - "$dry_json" << 'PY'
import json, sys
d = json.loads(sys.argv[1])
assert d["ok"] and d["dry_run"] and d["output_exists"] is False
assert d["engine"]["mode"] == "smart-cut" and d["gops"]["copy"] == 1 and d["gops"]["total"] == 5
assert len(d["keep_ranges"]) == 2
PY
PASS=$((PASS + 1))

# T20: --json on encode success and on error
enc_json="$("$BIN" "$TMP/in_4k_hevc.mp4" -o "$TMP/t20_json.mp4" --scale 1080p --json -y)"
check_decode "$TMP/t20_json.mp4" 1920 1080 h264 1
set +e
err_json="$("$BIN" "$TMP/in_4k_hevc.mp4" -o "$TMP/t20_json.mp4" --json 2>/dev/null)"
err_rc=$?
set -e
python3 - "$enc_json" "$err_json" "$err_rc" << 'PY'
import json, sys
ok, err, rc = json.loads(sys.argv[1]), json.loads(sys.argv[2]), int(sys.argv[3])
assert ok["ok"] is True and ok["frames"] == 120 and ok["out_bytes"] > 0
assert ok["dst"]["width"] == 1920 and ok["dst"]["height"] == 1080 and ok["scale_path"] == "2x-fast"
assert ok["timings_sec"]["total"] > 0 and ok["fps"] > 0
assert rc != 0 and err["ok"] is False and "exists" in err["error"]
PY
PASS=$((PASS + 1))

# T21: Bundled project-level agent skills structure & YAML frontmatter
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 - "$REPO_DIR" << 'PY'
import os, re, sys
root = sys.argv[1]
assert os.path.islink(os.path.join(root, ".claude", "skills"))
for verb in ("encode", "cut", "probe", "benchmark"):
    p = os.path.join(root, ".agents", "skills", verb, "SKILL.md")
    text = open(p).read()
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    assert m, f"Missing frontmatter in {p}"
    fm = m.group(1)
    assert f"name: {verb}\n" in fm, f"name mismatch in {p}"
    assert "description:" in fm, f"Missing description in {p}"
PY
PASS=$((PASS + 1))

assert() { # label, then a test command
  if "${@:2}"; then PASS=$((PASS + 1)); else echo "FAIL [$1]"; FAIL=$((FAIL + 1)); fi
}
packets() { ffprobe -v error -select_streams v -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$1"; }
gen() { ffmpeg -v error -nostdin -y -f lavfi -i "$@"; }
gen testsrc2=size=5120x320:rate=30:duration=8 -c:v hevc_videotoolbox -b:v 10M -g 15 -tag:v hvc1 "$TMP/in_5k.mp4" &
gen testsrc2=size=1280x720:rate=30:duration=8 -c:v libx265 -preset ultrafast -x265-params keyint=60:min-keyint=60:scenecut=0:open-gop=1:bframes=4:log-level=error -tag:v hvc1 "$TMP/in_open.mp4" &
gen testsrc2=size=1280x720:rate=30:duration=4 -c:v prores_ks -profile:v 2 "$TMP/in_prores.mov" &
gen "smptehdbars=size=3840x2160:rate=30:duration=6,noise=alls=2:allf=u,drawbox=x=mod(t*60\,3600):y=900:w=160:h=160:t=fill,format=yuv420p" -c:v libx264 -preset ultrafast -crf 8 -g 60 "$TMP/in_calm.mp4" &
gen testsrc2=size=3840x2160:rate=30:duration=6,format=yuv420p,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709 -c:v hevc_videotoolbox -b:v 60M -g 30 -tag:v hvc1 "$TMP/in_4k_709.mp4" &
gen testsrc2=size=1280x720:rate=30:duration=8 -c:v libx264 -preset ultrafast -profile:v high10 -pix_fmt yuv420p10le -g 60 "$TMP/in_h10.mp4" &
wait

# T22: No frame goes missing: wider than hardware H.264 allows, and open-GOP input (the x265 default)
for f in 5k open; do
  "$BIN" "$TMP/in_$f.mp4" -o "$TMP/t22_$f.mp4" -y -q
  assert "$f keeps every frame" test "$(packets "$TMP/t22_$f.mp4")" = 240
done

# T23: --fast-cut refuses a cut that would leave footage in, and accepts a keyframe-aligned one
assert "off-keyframe --fast-cut refused" eval '! "$BIN" "$TMP/in_10s_h264.mp4" -o "$TMP/t23_no.mp4" --cut 2.5-3.5 --fast-cut -y -q 2>/dev/null'
"$BIN" "$TMP/in_10s_h264.mp4" -o "$TMP/t23.mp4" --cut 2-4 --fast-cut -y -q
assert "aligned --fast-cut" test "$(packets "$TMP/t23.mp4")" = 240

# T24: All-intra input (ProRes) does not make every output frame a keyframe
"$BIN" "$TMP/in_prores.mov" -o "$TMP/t24.mp4" -y -q
assert "ProRes keyframes" test "$(ffprobe -v error -select_streams v -show_entries packet=flags -of csv=p=0 "$TMP/t24.mp4" | grep -c K)" -le 12

# T25: --bitrate holds its target on calm footage
"$BIN" "$TMP/in_calm.mp4" -o "$TMP/t25.mp4" --codec hevc --bitrate 20M -y -q
assert "calm bitrate" test "$(ffprobe -v error -select_streams v -show_entries stream=bit_rate -of csv=p=0 "$TMP/t25.mp4")" -ge 10000000

# T26: GPU- and CPU-decoded GOPs scale equally sharp (per-second PSNR against one bicubic reference)
"$BIN" "$TMP/in_4k_709.mp4" -o "$TMP/t26.mp4" --scale 1440p --codec hevc --crf 9 -y -q
ffmpeg -v error -nostdin -i "$TMP/t26.mp4" -i "$TMP/in_4k_709.mp4" -lavfi "[0:v]settb=1/30,setpts=N[a];[1:v]scale=2560:1440:flags=bicubic,settb=1/30,setpts=N[b];[a][b]psnr=stats_file=$TMP/t26.log" -f null - 2>/dev/null
assert "scaler consistency" python3 -c "
import re, sys
p = [float(x) for x in re.findall(r'psnr_y:(\S+)', open(sys.argv[1]).read())]
g = [sum(p[i:i + 30]) / 30 for i in range(0, 180, 30)]
sys.exit(max(g) - min(g) > 4)" "$TMP/t26.log"

# T27: 10-bit H.264 re-encodes fully, since spliced 8-bit GOPs break QuickTime
"$BIN" "$TMP/in_h10.mp4" -o "$TMP/t27.mp4" --trim 0.5-7.5 -y -q
assert "10-bit H.264 cut plays" check_quicktime "$TMP/t27.mp4"

# T28: A failed write (full disk, simulated with a file size limit) is an error
assert "failed write reported" eval '! (trap "" XFSZ; ulimit -f 500; "$BIN" "$TMP/in_1080_h264.mp4" -o "$TMP/t28.mp4" -y -q 2>/dev/null)'

echo "=== verify.sh: $PASS passed, $FAIL failed ==="
(( FAIL == 0 ))
