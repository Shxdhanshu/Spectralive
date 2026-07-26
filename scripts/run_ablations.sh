#!/usr/bin/env bash
# Ablations A1-A7 (spec sec 8). These are the interview material: each one answers a
# specific question about whether a design decision earned its place.
#
#   A1  spatial / frequency / both      Does the two-branch design earn its complexity?
#   A2  CDC theta in {0, 0.3, 0.7, 1}   Does central difference help? (theta=0 = vanilla)
#   A3  DWT vs FFT vs raw pixels        Was the wavelet choice justified?
#   A4  keep LL vs drop LL              Does dropping low frequencies cut identity memorisation?
#   A5  with / without compression aug  The sec 5.4 conflict -- measured, not guessed
#   A6  aux lambda in {0, 0.3, 1.0}     Does family-level supervision help binary detection?
#   A7  tight crop vs 1.4x crop         Quantifies the border-evidence claim
#
# Every row lands in results/ablations.csv. A1 runs 3 seeds (it is a headline claim);
# A2-A7 use a single fixed seed, which is stated in the README.
#
# A7 needs a SECOND CACHE extracted at --crop-scale 1.0; see the note in that block.
#
# Usage:
#   bash scripts/run_ablations.sh
#   ONLY=A2 bash scripts/run_ablations.sh                      # one ablation only
#   EXTRA="--set data.subset_fraction=0.2" bash scripts/run_ablations.sh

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
SEED="${SEED:-1337}"
A1_SEEDS="${A1_SEEDS:-1337 2024 31415}"
CSV="${CSV:-results/ablations.csv}"
CFG="${CFG:-configs/protocol_p1.yaml}"
# Must match paths.checkpoints_dir in the config -- override both together via EXTRA.
CKPT_DIR="${CKPT_DIR:-models/checkpoints}"
# Restrict which ablations run, e.g. ONLY=A2 for a quick check. Empty = run all.
ONLY="${ONLY:-}"

banner()    { printf '\n\033[1m--- %s ---\033[0m\n' "$*"; }
should_run() { [ -z "$ONLY" ] || [ "$ONLY" = "$1" ]; }

# Resolve the model variant out of a list of `--set` overrides, so the checkpoint path
# below matches the name src/train.py actually writes.
variant_of() {
  local variant="both"
  for arg in "$@"; do
    case "$arg" in model.variant=*) variant="${arg#model.variant=}" ;; esac
  done
  printf '%s' "$variant"
}

# Train, then evaluate. Each row records the full run description, so ablations that
# help in-distribution but hurt cross-family are visible side by side in the CSV.
run() {
  local tag="$1"; shift
  banner "$tag"
  "$PYTHON" -m src.train --config "$CFG" --tag "$tag" --set seed=$SEED "$@" $EXTRA
  "$PYTHON" -m src.evaluate --config "$CFG" --results-csv "$CSV" --tag "$tag" \
      --checkpoint "${CKPT_DIR}/p1_$(variant_of "$@")_seed${SEED}_${tag}.pt" \
      --set seed=$SEED "$@" $EXTRA
}

# ==================================================================================
if should_run A1; then
  banner "A1  branch ablation (3 seeds -- this is a headline claim)"
  for variant in spatial_only freq_only both; do
    for seed in $A1_SEEDS; do
      "$PYTHON" -m src.train --config "$CFG" --tag a1 \
          --set model.variant=$variant seed=$seed $EXTRA
      "$PYTHON" -m src.evaluate --config "$CFG" --results-csv "$CSV" --tag a1 \
          --checkpoint "${CKPT_DIR}/p1_${variant}_seed${seed}_a1.pt" \
          --set model.variant=$variant seed=$seed $EXTRA
    done
  done
fi

# ==================================================================================
if should_run A2; then
  banner "A2  CDC theta sweep (theta=0 is exactly a vanilla convolution)"
  for theta in 0.0 0.3 0.7 1.0; do
    run "a2_theta$theta" model.spatial.cdc_theta=$theta
  done
fi

# ==================================================================================
if should_run A3; then
  banner "A3  second-branch transform: DWT vs FFT vs raw pixels"
  # All three arms are projected to the same width, so this compares transforms and
  # not capacities. 'pixel' is the control: would ANY second branch have done?
  for transform in dwt fft pixel; do
    run "a3_$transform" model.frequency.transform=$transform
  done
fi

# ==================================================================================
if should_run A4; then
  banner "A4  keep the LL subband vs drop it"
  run a4_drop_ll model.frequency.drop_ll=true
  run a4_keep_ll model.frequency.drop_ll=false
fi

# ==================================================================================
if should_run A5; then
  banner "A5  compression augmentation on / off  (the sec 5.4 conflict)"
  # Load-bearing, not optional. Train two identical models differing only in
  # compression augmentation, then evaluate BOTH on clean and on JPEG-q50 test data
  # -> a 2x2 grid. The branch-dropout arms below show how much the frequency branch
  # still contributes in each condition.
  #
  # If the frequency branch's contribution collapses under compression, SAY SO: that
  # is an honest negative result about frequency-domain forensics under real-world
  # degradation. The response is to narrow the JPEG range to q65-95 and re-measure,
  # then document whichever range you settle on and why.
  for jpeg_p in 0.5 0.0; do
    tag="a5_jpegaug${jpeg_p}"
    "$PYTHON" -m src.train --config "$CFG" --tag "$tag" \
        --set augment.jpeg.p=$jpeg_p seed=$SEED $EXTRA
    ckpt="${CKPT_DIR}/p1_both_seed${SEED}_${tag}.pt"

    for quality in null 50; do
      "$PYTHON" -m src.evaluate --config "$CFG" --results-csv "$CSV" \
          --tag "${tag}_test$quality" --checkpoint "$ckpt" \
          --set augment.jpeg.p=$jpeg_p data.eval_jpeg_quality=$quality seed=$SEED $EXTRA
    done

    for variant in spatial_only freq_only; do
      "$PYTHON" -m src.train --config "$CFG" --tag "${tag}_$variant" \
          --set augment.jpeg.p=$jpeg_p model.variant=$variant seed=$SEED $EXTRA
      "$PYTHON" -m src.evaluate --config "$CFG" --results-csv "$CSV" \
          --tag "${tag}_$variant" \
          --checkpoint "${CKPT_DIR}/p1_${variant}_seed${SEED}_${tag}_${variant}.pt" \
          --set augment.jpeg.p=$jpeg_p model.variant=$variant seed=$SEED $EXTRA
    done
  done
fi

# ==================================================================================
if should_run A6; then
  banner "A6  auxiliary loss weight (lambda=0 removes family supervision entirely)"
  for lam in 0.0 0.3 1.0; do
    run "a6_lambda$lam" loss.aux_lambda=$lam
  done
fi

# ==================================================================================
if should_run A7; then
  banner "A7  tight crop vs 1.4x expanded crop"
  # A7 compares two CACHES, not two configs: the crop is baked in at extraction time.
  # Build the tight-crop cache first:
  #   python -m src.data.extract_frames --source celeba_spoof --root <path> \
  #       --crop-scale 1.0 --crops-root data/crops_tight --manifest data/manifest_tight.csv
  #   python -m src.data.extract_frames --source dfdc --root <path> --parts 0 1 2 3 \
  #       --crop-scale 1.0 --crops-root data/crops_tight --manifest data/manifest_tight.csv
  #   python -m src.data.build_splits --protocol p1 \
  #       --set paths.manifest=data/manifest_tight.csv paths.splits_dir=data/splits_tight
  if [ -f "data/manifest_tight.csv" ]; then
    run a7_crop1.0 \
        paths.manifest=data/manifest_tight.csv \
        paths.crops_root=data/crops_tight \
        paths.splits_dir=data/splits_tight
    run a7_crop1.4
  else
    echo "SKIPPING A7: data/manifest_tight.csv not found."
    echo "Extract a --crop-scale 1.0 cache first (see the comment above)."
  fi
fi

banner "DONE -- $CSV"
