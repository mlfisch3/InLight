#!/usr/bin/env bash
# Measure peak RSS at the five resolutions the memory work is judged on.
# Each measurement runs in its own process so the resize buffers never enter the number.
set -euo pipefail

PY="${PY:?set PY to the interpreter that has the requirements installed}"
SOURCE="${SOURCE:-examples/afternoon.jpg}"
LABEL="${1:-run}"
OUT="${OUT:-bench/results}"

mkdir -p "$OUT"

declare -a SIZES=("1920x1080:1080p" "3840x2160:4K" "3672x2451:9MP" "3870x2584:10MP" "4239x2831:12MP")

for entry in "${SIZES[@]}"; do
    size="${entry%%:*}"
    name="${entry##*:}"
    $PY bench/driver.py prep "$SOURCE" "$size" "in_$name" > /dev/null
    $PY bench/driver.py measure "bench/scratch/in_$name.png" native \
        --label "$LABEL/$name" --out "$OUT/${LABEL}_${name}.json" > /dev/null
    $PY - "$OUT/${LABEL}_${name}.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"{d['label']:24s} {d['megapixels']:6.2f} MP  frame {d['frame_mb']:7.2f} MB  "
      f"baseline {d['baseline_rss_mb']:7.1f}  peak {d['peak_rss_mb']:7.1f}  "
      f"at-guard {d['rss_at_guard_mb']:7.1f}  peak-above-baseline {d['peak_above_baseline_frames']:5.2f} frames")
EOF
done
