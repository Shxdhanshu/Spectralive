#!/usr/bin/env bash
# Run every experimental protocol, in the order the spec's build plan calls for.
#
# The gates come first and are FATAL. Each one exists because skipping it produces a
# great-looking, worthless result:
#   leakage tests   -- identity/video leakage silently inflates every number
#   source probe    -- if the corpora are trivially separable, P3 is uninterpretable
#   ONNX smoke test -- a late export failure would invalidate the architecture
#   baseline        -- numbers mean nothing without a floor to compare against
#
# Then P3 (the headline experiment) BEFORE P2, because P3 is the result the project
# exists to produce.
#
# Usage:
#   bash scripts/run_all_protocols.sh
#   EXTRA="--set data.subset_fraction=0.2" bash scripts/run_all_protocols.sh   # fast pass
#
# Point at a different manifest/cache with EXTRA, e.g.
#   EXTRA="--set paths.manifest=data/manifest_synth.csv paths.crops_root=data/crops_synth"

set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
# torch's ONNX exporter prints UTF-8 status ticks; Windows shells default to cp1252.
export PYTHONIOENCODING=utf-8

# Locate a Python interpreter. Git Bash on Windows often does not inherit the PATH
# entry that PowerShell uses, so `python` can be missing here while working fine there.
# Override explicitly with:  PYTHON=/c/Python314/python.exe bash scripts/<script>.sh
PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
  for candidate in python python3 py; do
    if command -v "$candidate" >/dev/null 2>&1; then PYTHON="$candidate"; break; fi
  done
fi
if [ -z "$PYTHON" ]; then
  for candidate in /c/Python3*/python.exe                    "$LOCALAPPDATA"/Programs/Python/Python3*/python.exe                    /c/Program*Files/Python3*/python.exe; do
    if [ -x "$candidate" ]; then PYTHON="$candidate"; break; fi
  done
fi
if [ -z "$PYTHON" ]; then
  echo "ERROR: no Python interpreter found." >&2
  echo "Set it explicitly, e.g.:  PYTHON=/c/Python314/python.exe bash $0" >&2
  exit 1
fi
echo "Using Python: $PYTHON  ($("$PYTHON" --version 2>&1))"

EXTRA="${EXTRA:-}"
SEEDS="${SEEDS:-1337 2024 31415}"
VARIANTS="${VARIANTS:-spatial_only freq_only both}"
CKPT_DIR="models/checkpoints"

banner() { printf '\n\033[1m=== %s ===\033[0m\n' "$*"; }

# ---------------------------------------------------------------------------------
banner "STAGE 2  leakage tests (identity- and video-disjoint splits)"
"$PYTHON" -m pytest tests/test_splits.py tests/test_metrics.py tests/test_cdc.py \
                 tests/test_dwt.py tests/test_augmentation.py tests/test_extraction.py -q

banner "STAGE 2b  source-shortcut probe -- FATAL if the corpora are separable"
# Exits non-zero when the probe reaches ~100%, which means the P3 table would be
# uninterpretable. Fix normalisation before going further.
"$PYTHON" -m src.data.source_probe --config configs/protocol_p1.yaml --epochs 3 $EXTRA

banner "STAGE 3c  ONNX export smoke test on an UNTRAINED model"
"$PYTHON" -m src.export --config configs/protocol_p1.yaml --smoke-test $EXTRA

# ---------------------------------------------------------------------------------
banner "STAGE 3b  EfficientNet-B0 baseline -- the floor for every table"
"$PYTHON" -m src.train --config configs/protocol_p1.yaml --tag baseline --evaluate \
    --set model.arch=efficientnet_b0 loss.aux_lambda=0.0 $EXTRA

# ---------------------------------------------------------------------------------
banner "STAGE 7  PROTOCOL P3 -- cross-family generalisation (THE headline result)"
# 3 variants x 4 runs x 3 seeds. Seed variance is mandatory here: single-seed ACER on
# this task swings by 1-2 points, which is larger than the effect being measured.
for protocol in p3_a p3_b p3_c p3_d; do
  for variant in $VARIANTS; do
    for seed in $SEEDS; do
      banner "P3 | $protocol | $variant | seed $seed"
      "$PYTHON" -m src.train --config configs/protocol_p3.yaml --evaluate \
          --set protocol=$protocol model.variant=$variant seed=$seed $EXTRA
    done
  done
done

# ---------------------------------------------------------------------------------
banner "STAGE 4-6  PROTOCOL P1 -- in-distribution, all three variants, 3 seeds"
for variant in $VARIANTS; do
  for seed in $SEEDS; do
    banner "P1 | $variant | seed $seed"
    "$PYTHON" -m src.train --config configs/protocol_p1.yaml --evaluate \
        --set model.variant=$variant seed=$seed $EXTRA
  done
done

# ---------------------------------------------------------------------------------
banner "STAGE 8  PROTOCOL P2 -- leave-one-attack-type-out"
# One run per attack type present in the manifest.
TYPES=$("$PYTHON" - "$@" <<'PY'
import sys, pandas as pd, yaml, pathlib
cfg = yaml.safe_load(open("configs/base.yaml"))
path = pathlib.Path(cfg["paths"]["manifest"])
for extra in sys.argv[1:]:
    if extra.startswith("paths.manifest="):
        path = pathlib.Path(extra.split("=", 1)[1])
frame = pd.read_csv(path)
print(" ".join(sorted(frame.loc[frame.label == 1, "attack_type"].astype(str).unique())))
PY
)
for attack_type in $TYPES; do
  banner "P2 | leaving out $attack_type"
  "$PYTHON" -m src.train --config configs/protocol_p2.yaml --evaluate \
      --set protocol=p2_$attack_type $EXTRA
done

# ---------------------------------------------------------------------------------
banner "STAGE 10  robustness curve -- ACER vs JPEG quality"
BEST="$CKPT_DIR/p1_both_seed1337.pt"
for quality in 95 75 50 30; do
  "$PYTHON" -m src.evaluate --config configs/protocol_p1.yaml --checkpoint "$BEST" \
      --results-csv results/robustness.csv --tag "jpeg$quality" \
      --set data.eval_jpeg_quality=$quality $EXTRA
done
"$PYTHON" -m src.interpret --config configs/protocol_p1.yaml \
    --robustness-from results/robustness.csv $EXTRA

# ---------------------------------------------------------------------------------
banner "STAGE 11  interpretability -- Grad-CAM, subband energy, failure gallery, fairness"
"$PYTHON" -m src.interpret --config configs/protocol_p1.yaml --checkpoint "$BEST" --all $EXTRA

banner "STAGE 12  deployment -- ONNX FP32 + INT8 + CPU latency"
"$PYTHON" -m src.export --config configs/protocol_p1.yaml --checkpoint "$BEST" $EXTRA

banner "DONE -- results/ now holds every table"
ls -la results/*.csv
