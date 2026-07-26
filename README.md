# SPECTRALIVE

**Unified physical & digital face attack detection for single-frame passive liveness.**

---

> ## ⚠️ Status: pipeline complete, experiments not yet run
>
> Every module, test, config and script in this repository is implemented and verified
> end to end on a synthetic corpus. **No experiment has been run on real data yet**,
> because CelebA-Spoof and DFDC are not on disk and the development machine has no GPU.
>
> Every results table below is therefore an **empty template** marked `PENDING`, with
> the exact command that fills it. Nothing in this README is a fabricated number. The
> only figures quoted are architectural facts that do not depend on data (parameter
> count, ONNX graph size, export parity), and they are labelled as such.
>
> To produce the real numbers: get the data (§ Getting the data), then run
> `bash scripts/run_all_protocols.sh` on a T4/P100.

---

## 1. The problem, in three sentences

When you open a bank account from your phone, the app checks that your ID is genuine,
that your selfie matches the ID photo, and — critically — that a *live human* is
actually in front of the camera. Without that third check the face match is worthless:
a fraudster can hold up a printed photo of the victim and the matcher will happily
report a 99% match, because it genuinely *is* the victim's face. This repository is
about that third check, from a single image, with no user interaction.

## 2. Two attack families that leave completely different evidence

| Family | Mechanism | Evidence left behind |
|---|---|---|
| **Physical** (presentation attack) | Something fake is held in front of a real camera: printed photo, phone screen, video replay, paper or silicone mask | **Texture**: screen moiré, glare, paper grain, flat lighting, absent skin micro-detail, no depth |
| **Digital** (injection attack) | No camera involved. A virtual-camera driver registers itself as a webcam and pipes a deepfake stream straight into the app | **Spectral**: GAN/diffusion generators leave statistical fingerprints in the frequency domain. No paper, no screen, no glare |

**Why one model is blind to the other.** A texture-based detector learns "real skin has
high-frequency micro-detail that a reproduction loses." An injected deepfake is a
*synthetic image rendered at full quality* — it never passed through paper or a screen,
so it has no reproduction artifacts to find and the texture detector waves it through.
Conversely, a spectral detector learns generator fingerprints; a photo of a printed
photo has no generator in its history, so its spectrum looks like an ordinary
(slightly degraded) camera image, and the spectral detector waves *that* through.

### The hypothesis this project tests

> A model trained on one attack family is blind to the other, and a two-branch model
> with an explicit frequency pathway closes that gap without sacrificing
> in-distribution accuracy.

This is measured directly, in **Protocol P3** (§7). The cross-family failure result is
the single most important experimental output of this project — including if it comes
out negative or weak.

## 3. Architecture

```
                    input 224x224x3 (augmented)
                              |
        +---------------------+---------------------+
        |                                           |
  SPATIAL BRANCH                              FREQUENCY BRANCH
  CDC-MobileNetV3-Small                       2D DWT (Haar/db2, 2 levels)
  (texture / physical cues)                   drop LL, keep LH/HL/HH
        |                                     -> 9 channels per level
        |                                     small CNN (4 conv blocks) per level
   GAP -> 576-d                                     |
        |                                      GAP -> 256-d
        +---------------------+---------------------+
                              |
                    concat -> 832-d
                    FC 832->256, BN, ReLU, Dropout(0.3)
                              |
        +---------------------+---------------------+
        |                                           |
   BINARY HEAD                              AUXILIARY HEAD
   256 -> 1  (live vs attack)               256 -> 3 (live/physical/digital)
   PRIMARY METRIC                           regulariser + interpretability
```

**Verified architectural facts** (data-independent, measured in this repo):

| Property | Value |
|---|---|
| Trainable parameters (full two-branch model) | **1.52 M** |
| Spatial-only / frequency-only variants | 1.08 M / 0.44 M |
| EfficientNet-B0 baseline | 4.01 M |
| FP32 ONNX, self-contained | **6.28 MB** |
| INT8 ONNX (static, QDQ) | **2.17 MB** (2.9× smaller) |
| ONNX export parity, max abs diff vs PyTorch | **1.2 × 10⁻⁷** (tolerance 1 × 10⁻⁴) |
| ONNX opset actually produced | **18** (see note below) |
| CDC-converted layers | `features.0.0` (3×3 stem) + depthwise convs of blocks 1–4 |

### Three design decisions worth defending

**Central Difference Convolution in the spatial branch** (Yu et al., CVPR 2020). CDC
interpolates between a vanilla convolution and a central-difference operator:

```
y(p0) = SUM_pn[ w(pn) * x(p0+pn) ]  -  theta * x(p0) * SUM_pn[ w(pn) ]
```

It responds to local intensity *gradients* rather than intensity, which is precisely
what separates real skin micro-texture from a flat reproduction of it. Only the 3×3
stem and the early depthwise convolutions are converted — texture evidence lives in
early, high-resolution layers, and CDC is mathematically degenerate on 1×1 pointwise
convolutions (the difference term collapses to a rescaling), so those are left alone.
`theta=0` reduces *exactly* to `nn.Conv2d`, which is asserted in `tests/test_cdc.py`
and is the control arm of ablation A2.

**Wavelets, not a plain FFT, in the frequency branch.** Wavelets are jointly localised
in space *and* frequency. Generator artifacts are often spatially localised — around
blend boundaries, eyes, hair — and a global FFT averages that away. Multi-resolution
decomposition also separates artifact scales naturally. Ablation A3 tests this against
an FFT-only and a raw-pixel second branch.

**The DWT is a frozen strided convolution, not `pytorch_wavelets`.** A single-level 2D
DWT *is* a stride-2 grouped convolution with four fixed filter banks. Writing it as
`F.conv2d` with `requires_grad=False` weights means it exports to ONNX cleanly and
quantises with the rest of the graph. `pytorch_wavelets` is convenient in a notebook and
frequently fails ONNX export — a wall you would hit at the very end, with everything
else already finished. `tests/test_dwt.py` validates the implementation against a
hand-written Haar reference, checks orthonormal energy preservation, and exports to
ONNX. (`pytorch_wavelets` is used only as an optional independent cross-check.)

The **LL subband is discarded at every level**: it carries identity and semantics, which
invites the model to memorise faces instead of detecting artifacts. Ablation A4 tests
whether that was the right call. Levels are processed by **separate stems and never
upsampled** to a common size — upsampling level 2 would reintroduce interpolation
artifacts into exactly the frequency range being measured.

## 4. Scope boundary

This project solves the **pixel layer only**: given one image, is it a live capture or
an attack?

It does **not** solve the **session layer** — device attestation, rooted/emulator
detection, virtual-camera driver enumeration, cryptographic frame signing. Those are
systems-engineering defences requiring SDK and OS access, not machine learning. A
determined injection attack is ultimately defeated there, not here. Knowing where the
ML ends is part of the work.

Also out of scope by design: video/multi-frame temporal modelling (single frame only —
cheaper, faster, and what production passive-liveness SDKs actually ship), active
liveness ("blink", "turn your head"), and face *recognition*.

## 5. Getting the data

Neither corpus is redistributed here. Both are ungated in the sense that no committee
approval is needed, but both need an account and a large download.

| Role | Dataset | Scale | Where |
|---|---|---|---|
| Physical attacks + live | **CelebA-Spoof** | 625,537 images, 10,177 subjects, 10 spoof types | Google Drive / Baidu links on `ZhangYuanhan-AI/CelebA-Spoof`; Kaggle mirrors exist. Non-commercial research licence |
| Digital attacks + live | **DFDC** | 128,154 clips, 3,426 consented paid actors, 8 manipulation techniques | Kaggle DFDC competition data / Meta AI datasets page |

Take **8–10 DFDC parts**, not all ~50 — the full training set is far too large for a
student setup. The ~5,000-video **DFDC Preview** release is enough for a first
end-to-end pipeline test. DFDC is heavily imbalanced (~100k fake to ~19k real, ~84%
manipulated), so it must not be sampled naively.

**Target working set** ≈ 120k–160k crops:

| Class | Source | Target |
|---|---|---|
| Live | CelebA-Spoof | ~25k |
| Live | DFDC real clips (4 frames/clip) | ~25k |
| Physical attack | CelebA-Spoof, all 10 types | ~50k |
| Digital attack | DFDC fake clips, all 8 techniques | ~50k |

Live totals ~30–35%: imbalanced enough to be realistic, balanced enough to train.
Attack types are sampled **evenly**, not proportionally to raw availability
(`--max-per-attack-type`), or per-type APCER for the rare types becomes noise.

### Upgrade paths (requested in parallel, non-blocking)

- **UniAttackData** — ~28,706 videos, 1,800 identities, each appearing live + 2 physical
  + 12 digital attack types. Identity-consistent and single-capture-pipeline, which
  eliminates the source confound in §8 entirely. This is the scientifically clean
  option; if access arrives, **rerun every protocol on it and report both tables**.
- **CASIA-SURF CeFA** — the only FAS dataset with explicit ethnicity labels
  (Africa, East Asia, Central Asia). Turns the fairness slice from approximate into
  rigorous.

### Unseen-generator test set — evaluation only

Both build corpora are 2020-era GAN and face-swap. Neither contains diffusion-generated
faces, which is what current fraud actually looks like. Hold out at least one generator
the model has never seen — Celeb-DF v2 or WildDeepfake, or failing that a few hundred
swaps generated with a modern open-source tool. **This set never enters training,
validation, or threshold selection.**

### Deliberately not used

OULU-NPU, SiW, CASIA-MFSD, Replay-Attack, MSU-MFSD. These are small, 2012–2018 vintage
and saturated — the CelebA-Spoof authors report a vanilla ResNet-18 already reaching
100% on SiW. Beating them demonstrates nothing. Useful only for optional cross-dataset
generalisation checks, never as a headline benchmark.

## 6. Metrics and threshold selection

Reported in **ISO/IEC 30107-3** vocabulary. **Accuracy is deliberately absent from
`src/metrics.py` entirely** — the classes are heavily imbalanced, accuracy would
mislead, and its mere presence would invite someone to quote it. A test asserts it
stays absent.

Convention, fixed once and used everywhere: `label` 1 = attack, 0 = bona fide;
`score` = P(attack); decide ATTACK when `score >= threshold`.

| Metric | Definition |
|---|---|
| **APCER** | Attack Presentation Classification Error Rate — attacks accepted as live. Computed **per attack type**; **max** (ISO convention) *and* **mean** are reported, with the sample count per type |
| **BPCER** | Bona-fide Presentation Classification Error Rate — live users rejected |
| **ACER** | (mean-APCER + BPCER) / 2 — headline number. **Mean-APCER, stated explicitly** |
| **HTER** | (pooled-APCER + BPCER) / 2 at the EER threshold |
| **AUC** | Threshold-free ranking quality |
| **TPR @ FAR 1%, 0.1%** | Attack detection rate while falsely rejecting at most 1% / 0.1% of genuine users |

Max-APCER is the ISO convention but is dominated by whichever attack type has the
fewest samples, making it noisy. Both are reported, always next to per-type counts, so
a reader can see which numbers are supported by enough data.

### Threshold selection procedure

Every threshold-dependent metric is computed **twice**, at two thresholds **both fitted
on validation only**:

1. the **EER threshold** (APCER = BPCER) — the academic convention;
2. the **BPCER = 1% threshold** — the production-realistic operating point, where the
   system is tuned to reject at most 1% of genuine users.

This is enforced *structurally*, not by convention: `evaluate_scores()` takes a
threshold as a **required argument and contains no fitting code**, so fitting on test
is impossible rather than merely discouraged. Protocol definitions derive each split's
validation filter from its *training* filter, so an operating point can never be tuned
on the target domain. Both properties are asserted in `tests/`.

### Seed variance

Single-seed ACER on this task routinely swings by 1–2 percentage points, which is larger
than most of the effects being measured. **3 seeds (mean ± std) are mandatory** for
every row of P1, P3 and ablation A1. Ablations A2–A7 use a single fixed seed (1337) —
stated here rather than buried.

### Baseline

Numbers mean nothing without a floor. A plain **EfficientNet-B0** binary classifier
(ImageNet-init, no CDC, no frequency branch, identical data / augmentation / schedule /
splits) is the first row of every table. **If the two-branch model does not beat it,
that is the finding** and it gets reported as such.

## 7. Results

> All tables below are `PENDING`. They are filled by the commands shown. No numbers
> have been invented.

### 7.1 Protocol P3 — cross-family generalisation (THE headline result)

| Run | Train on | Test on | Expectation |
|---|---|---|---|
| **P3-a** | physical + live | digital + live | spatial-only collapses |
| **P3-b** | digital + live | physical + live | frequency-only collapses |
| **P3-c** | both families | both families | full model holds |
| **P3-d** | physical + live (CelebA-Spoof only) | physical + live (CelebA-Spoof, held-out identities) | **control**: same family, same source |

ACER % (mean ± std over 3 seeds), at the validation-fitted EER threshold:

| Model variant | P3-a (phys→digital) | P3-b (digital→phys) | P3-c (both→both) | P3-d (control) |
|---|---|---|---|---|
| EfficientNet-B0 baseline | PENDING | PENDING | PENDING | PENDING |
| Spatial only | PENDING | PENDING | PENDING | PENDING |
| Frequency only | PENDING | PENDING | PENDING | PENDING |
| **Both (SPECTRALIVE)** | PENDING | PENDING | PENDING | PENDING |

```bash
bash scripts/run_all_protocols.sh
```

### 7.2 Protocol P1 — in-distribution

The easy number. It should be good, and it proves nothing about robustness.

| Model | ACER % | APCER mean % | APCER max % (type) | BPCER % | HTER % | AUC | TPR@FAR1% |
|---|---|---|---|---|---|---|---|
| EfficientNet-B0 baseline | PENDING | | | | | | |
| Spatial only | PENDING | | | | | | |
| Frequency only | PENDING | | | | | | |
| **Both** | PENDING | | | | | | |

### 7.3 Protocol P2 — leave-one-attack-type-out

Per-type APCER when that type was unseen in training. Simulates the real deployment
condition: fraudsters always arrive with a technique you did not train on.

| Held-out attack type | n (test) | APCER % | ACER % |
|---|---|---|---|
| PENDING — one row per attack type in the manifest | | | |

### 7.4 Ablations

| # | Question | Result |
|---|---|---|
| A1 | Does the two-branch design earn its complexity? | PENDING (3 seeds) |
| A2 | CDC `theta` ∈ {0, 0.3, 0.7, 1.0} — does central difference help? | PENDING |
| A3 | DWT vs FFT-only vs raw-pixel second branch | PENDING |
| A4 | Keep LL vs drop LL | PENDING |
| A5 | With / without compression augmentation | PENDING |
| A6 | Auxiliary loss `lambda` ∈ {0, 0.3, 1.0} | PENDING |
| A7 | Tight crop vs 1.4× expanded crop | PENDING |

```bash
bash scripts/run_ablations.sh
```

### 7.5 Fairness

**Scope, stated before the numbers:** neither CelebA-Spoof nor DFDC ships ethnicity
annotations, so this repository **cannot** produce a rigorous ethnicity breakdown and
does not pretend to. What is sliced is what the data genuinely labels — CelebA's `Male`
and `Young` attributes, giving gender and age brackets. **DFDC rows are `unknown`**, so
the slice covers the CelebA-Spoof half of the corpus only. This is a real fairness
result over a narrower axis, not a proxy for an ethnicity result.

| Group | n | APCER % | BPCER % | ACER % |
|---|---|---|---|---|
| PENDING | | | | |

Max inter-group ACER spread: **PENDING** percentage points. Groups below 50 samples are
flagged `underpowered` and excluded from the spread.

If CASIA-SURF CeFA access arrives, the real ethnicity slice runs there and *that* is the
version to report.

### 7.6 Robustness to degradation

ACER vs JPEG quality {95, 75, 50, 30}, with and without compression augmentation. The
gap between the two curves is the value of the augmentation, made visible.

→ `results/figures/robustness_curve.png` — PENDING

### 7.7 Deployment

| | FP32 | INT8 |
|---|---|---|
| Model size | **6.28 MB** ✅ verified | **2.17 MB** ✅ verified |
| Export parity vs PyTorch | **1.2e-07** ✅ verified | — |
| CPU latency, 1 thread (mean / p95) | PENDING | PENDING |
| CPU latency, 4 threads (mean / p95) | PENDING | PENDING |
| ACER | PENDING | PENDING |
| Accuracy cost | — | PENDING pp |

Size and parity are architectural properties and are already measured. Latency must be
re-measured on the target machine — the figures from the development laptop (an Intel
Iris Xe, CPU-only) are not representative, and INT8 there was *slower* than FP32 at 4
threads because QDQ quantize/dequantize overhead dominates on a model this small. That
is a real effect worth checking for on your target hardware rather than assuming INT8
is always faster.

**Opset deviation, stated rather than glossed.** The spec asks for opset 17. `torch >=
2.9` routes `torch.onnx.export` through the dynamo exporter, which has no opset-17
implementations for some operators in this graph: it emits opset 18, attempts a
down-conversion to 17, fails, and keeps 18 — while still reporting success. Rather than
claim a version that was not produced, the default is now 18 and `src/export.py`
verifies and logs the opset actually written to disk. ONNX Runtime ≥ 1.15 supports 18,
so this only matters if your deployment target pins an older runtime.

```bash
python -m src.export --config configs/protocol_p1.yaml --checkpoint <ckpt>
```

## 8. The source confound — stated, not hidden

**With the CelebA-Spoof + DFDC build set, attack family and source dataset are perfectly
correlated**: every physical attack is CelebA-Spoof, every digital attack is DFDC. P3-a
is therefore simultaneously a cross-family *and* a cross-dataset test. A drop in
performance could be caused by either. **This cannot be fully disentangled with these
two corpora, and this repository does not claim to have done so.**

Four mitigations are implemented:

1. **Live samples are drawn from BOTH sources**, roughly balanced. If all live images
   came from one corpus, "live" itself would become a source cue and the task would
   collapse.
2. **Aggressive normalisation.** Identical face detector, identical 5-point alignment,
   identical 1.4× expansion, identical 224×224 resize, identical lossless PNG re-encode
   — for every image regardless of origin. CelebA-Spoof ships its own bounding boxes and
   they are **deliberately not used**: running the *same* detector over both corpora
   matters more than using a tighter box.
3. **A source-classifier probe** (`src/data/source_probe.py`), run before any headline
   experiment.
4. **Control run P3-d** — same family, same source, held-out identities. The gap between
   P3-d and P3-a upper-bounds the combined family + source effect, and P3-d confirms the
   model works at all when nothing shifts.

### Source probe — how to read it

The probe reports **two** numbers, because the naive version of this check is partly
self-answering:

| Probe | What it measures |
|---|---|
| **All images** | Contaminated upper bound. Attack families are source-exclusive, so a probe can win by recognising the *attack artifact* rather than the corpus |
| **Bona fide only** ← the one that matters | Live images exist in both corpora and carry no attack artifact, so whatever separates them is exactly the residual **capture-pipeline signature** that mitigation 2 is trying to erase |

| | Result |
|---|---|
| Bona-fide-only balanced accuracy | **PENDING** (chance = 50%) |
| All-images balanced accuracy | **PENDING** |

Interpretation, fixed in advance rather than chosen after seeing the number:

- **≥ 95%** → the shortcut is available; P3 is largely uninterpretable; fix
  normalisation and re-run. `source_probe.py` **exits non-zero** and
  `run_all_protocols.sh` stops.
- **≤ 60%** → sources are near-indistinguishable after preprocessing; the source
  explanation for a cross-family gap is weak and the family explanation more plausible.
- **in between** → partial separability; the P3 gap cannot be attributed to family
  alone; lean on the P3-d control.

The correct phrasing for whatever comes out is *"consistent with the cross-family
blindness hypothesis, with the source confound stated and bounded"* — **not** *"proves"*.

## 9. Avoiding the ways this goes silently wrong

Each of these produces a great-looking, worthless result. Each has a guard, and each
guard has a test that checks the guard can actually fire.

| # | Failure | Guard | Test |
|---|---|---|---|
| 1 | Identity / video leakage across splits | Splits partition `identity_id`; video→identity uniqueness asserted at build time | `tests/test_splits.py` (incl. deliberately injected leakage) |
| 2 | Threshold tuned on test | `evaluate_scores()` requires a threshold and cannot fit one; val filter derived from train filter | `tests/test_metrics.py`, `tests/test_splits.py` |
| 3 | Accuracy reported on imbalanced data | Absent from `metrics.py` entirely | `tests/test_metrics.py` (AST scan) |
| 4 | Class-conditional augmentation | `build_transforms()` takes no label; `__getitem__` has no conditional | `tests/test_augmentation.py` (signature + AST + permutation test) |
| 5 | JPEG-cached frames | Crops cached as PNG | — |
| 6 | Augmentation applied after the frequency transform | DWT runs inside `forward()`, on the augmented tensor | `tests/test_augmentation.py` |
| 7 | Model memorises identities | LL subband dropped | ablation A4 |
| 8 | **Dataset shortcut** | Four mitigations in §8 | `source_probe.py`, gate |
| 9 | Tight crop discards border evidence | 1.4× expansion | ablation A7 |

**Three bugs this discipline actually caught during development**, all of which would
have quietly corrupted results:

- **albumentations ≥ 2.0 ignores `random.seed` and `np.random.seed`.** It keeps a
  private RNG per `Compose`. Seeding globally is not enough — two identically-seeded
  runs diverge, so no training run or ablation comparison would have been reproducible.
  Fixed by threading the seed into `Compose(seed=…)` and re-seeding per DataLoader
  worker (otherwise all workers replay the same augmentation stream).
- **The ONNX exporter writes weights to a sidecar `.onnx.data` file.** Measuring only
  the `.onnx` stub reported the model as 0.55 MB instead of 6.28 MB — an 11× understatement
  of a stated deliverable, which also made INT8 look *larger* than FP32. Fixed by
  consolidating to a single self-contained file and measuring both parts.
- **`--set` overrides were being silently discarded.** With argparse `nargs="*"`, a
  second `--set` flag *replaces* the first rather than extending it, so
  `run_ablations.sh` — which appends its own `--set $EXTRA` — threw away every override
  the ablation had just set. The first CDC-θ sweep returned **four byte-identical rows**
  (all silently running the default θ=0.7); it looked like "θ doesn't matter", which
  would have been reported as a finding. Fixed with `action="extend"` on every CLI, and
  caught only because identical results across a swept parameter are implausible enough
  to check. **If a sweep gives suspiciously identical rows, verify the parameter is
  actually reaching the model before drawing a conclusion.**

## 10. Repository layout

```
spectralive/
├── README.md              this file
├── requirements.txt
├── demo.py                one image -> LIVE/ATTACK + confidence + predicted family
├── configs/               base.yaml + one per protocol; nothing is hardcoded
├── data/
│   ├── manifest.csv       one row per cached crop (see src/data/schema.py)
│   └── splits/            {protocol}_{split}.json — identity lists + row filters
├── src/
│   ├── data/
│   │   ├── schema.py           the manifest contract
│   │   ├── extract_frames.py   video/image -> aligned crops + manifest
│   │   ├── build_splits.py     identity- and video-disjoint splits, all protocols
│   │   ├── source_probe.py     dataset-shortcut gate  <- RUN BEFORE EXPERIMENTS
│   │   ├── dataset.py          torch Dataset + loaders
│   │   ├── transforms.py       augmentation (sec 5.2)
│   │   └── make_synthetic.py   smoke-test corpus  <- NEVER for results
│   ├── models/
│   │   ├── cdc.py              CDConv2d
│   │   ├── spatial_branch.py   CDC-MobileNetV3-Small
│   │   ├── frequency_branch.py DWT-as-conv + per-level CNN stems
│   │   └── spectralive.py      fusion + heads + EfficientNet-B0 baseline
│   ├── train.py                best-on-val-ACER checkpointing
│   ├── evaluate.py             val-fitted thresholds -> test
│   ├── metrics.py              APCER/BPCER/ACER/HTER/AUC/TPR@FAR  (no accuracy)
│   ├── interpret.py            Grad-CAM, subband energy, failure gallery, fairness
│   └── export.py               ONNX + INT8 + latency benchmark
├── scripts/
│   ├── run_all_protocols.sh    every protocol, gates first
│   ├── run_ablations.sh        A1-A7
│   └── smoke_e2e.sh            full pipeline check on synthetic data, no GPU needed
├── tests/                      131 tests + 1 optional (skipped without pytorch_wavelets)
├── results/                    REAL tables and figures land here
└── results_smoke/              synthetic pipeline-check outputs (gitignored)
    models_smoke/               ... kept strictly separate so the two can never be confused
```

## 11. Reproducing every table

### 0. Install and verify the pipeline (no data or GPU needed)

```bash
pip install -r requirements.txt
```

Linux / macOS / Colab / Kaggle:

```bash
bash scripts/smoke_e2e.sh
```

Windows (PowerShell) — use this one locally:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\smoke_e2e.ps1"
```

> On Windows, `bash` may resolve to **WSL**, which is a separate Linux install with its
> own Python that will not have this project's dependencies. The PowerShell script uses
> the interpreter that actually has them, and refuses to start if packages are missing.

This fabricates a small synthetic corpus and runs **every** stage — manifest, splits,
leakage tests, source probe, baseline, training, evaluation, robustness, Grad-CAM,
ONNX + INT8 — in about 13 minutes on a laptop CPU, no GPU or dataset required.

**Its numbers are not results.** Everything it writes goes to `results_smoke/` and
`models_smoke/`, never to `results/`, so synthetic figures cannot be mistaken for real
ones. The generator prints a warning to the same effect on every run.

### Running on Kaggle (the practical route)

DFDC is hosted on Kaggle and Kaggle gives free GPU time, so the raw corpora never need
to touch a local disk. Two ready-to-run notebooks are in `notebooks/`:

| Notebook | Does |
|---|---|
| `01_extract_crops_kaggle.ipynb` | Auto-detects the attached corpora, extracts aligned crops, sanity-checks the manifest and drop rates, displays sample crops |
| `02_run_experiments_kaggle.ipynb` | Builds splits, runs the leakage and source-probe **gates**, then the full protocol sweep and ablations |

Import them via Kaggle → New Notebook → File → Import Notebook. Save notebook 1's output
as a Dataset and attach it to notebook 2, so extraction only ever runs once.

Note: the DFDC competition input provides `train_sample_videos/` (~400 clips), not the
full 50-part training set. That is enough to get real numbers end to end; for the target
scale in §5, attach a mirror of `dfdc_train_part_00..07` or upload those parts yourself.

### 1. Extract crops from the real corpora

```bash
python -m src.data.extract_frames --source celeba_spoof --root /data/CelebA_Spoof --celeba-annotations /data/CelebA_Spoof/metas/intra_test/train_label.txt
```

```bash
python -m src.data.extract_frames --source dfdc --root /data/dfdc --parts 0 1 2 3 4 5 6 7
```

Inspect 20 crops from each source by eye before going further, and read
`data/extraction_report.json` — a differential face-detection drop rate between sources
is itself a source cue and belongs in this README.

### 2. Build splits and check for leakage

```bash
python -m src.data.build_splits --config configs/base.yaml --protocol all
```

```bash
python -m pytest tests/ -q
```

### 3. Run the source-shortcut gate — before any headline experiment

```bash
python -m src.data.source_probe --config configs/protocol_p1.yaml --epochs 3
```

### 4. Everything else

```bash
bash scripts/run_all_protocols.sh
```

```bash
bash scripts/run_ablations.sh
```

Use `EXTRA="--set data.subset_fraction=0.2"` for a fast pass over 20% of identities.

### 5. Try a single image

```bash
python demo.py --image selfie.jpg --checkpoint models/checkpoints/p1_both_seed1337.pt --thresholds results/predictions/p1_both_seed1337_thresholds.json
```

## 12. Limitations

Read this section before quoting any number from this repository.

1. **Single frame only.** No temporal modelling, no motion, no blink. This is a
   deliberate scope choice (it is what production passive SDKs ship) but multi-frame
   evidence is genuinely informative and is not used.
2. **Pixel layer only.** No device attestation, no virtual-camera driver enumeration, no
   cryptographic frame signing. An injection attacker who defeats the session layer is
   not stopped by this model, and the session layer is where that fight is actually won.
3. **Physical and digital attacks come from different corpora**, so attack family and
   source dataset are perfectly correlated and identity-consistency across families is
   **not** guaranteed. §8 bounds this with the P3-d control and the source probe, but
   does not eliminate it. UniAttackData would.
4. **DFDC identity grouping is an approximation.** DFDC has no actor ID field, so each
   fake clip is grouped with the real clip it was derived from (`metadata.json`'s
   `original`). One actor appears across several originals, so **some identity leakage
   across splits remains possible**. Clustering real clips by ArcFace embedding and
   splitting on cluster ID would be a genuine improvement.
5. **DFDC ships no per-clip manipulation-technique labels**, so all digital attacks
   collapse to one generic `attack_type` unless a mapping is supplied. The P2 per-type
   breakdown is therefore **coarse on the digital side** — informative for physical
   attacks, nearly vacuous for digital ones.
6. **The fairness slice covers gender and age, not ethnicity**, and only over the
   CelebA-Spoof half of the corpus (§7.5). Do not read it as an ethnicity result.
7. **CelebA-Spoof annotation indices are taken from the official repository
   documentation and are not independently verified** against a download. They live in
   `src/data/schema.py` and should be checked before per-type APCER is trusted.
8. **The generators are a fixed 2020-era snapshot.** Both corpora predate diffusion
   models. Real attacks evolve continuously; a detector that generalises across a fixed
   benchmark's generators may still fail on next year's. This is why §5 insists on an
   unseen-generator test set, and why any claim here is about *these* generators.
9. **Face detection failures are dropped, not recovered.** Frames with no detected face
   are discarded rather than centre-cropped. This is the right call — an undetected face
   is usually degenerate — but it means the evaluation set is conditioned on
   detectability, and a differential drop rate between sources is a bias that must be
   reported.
10. **Thresholds are fitted on a validation split from the same distribution as
    training.** In a real deployment the operating point drifts and needs periodic
    recalibration against live traffic.

## 13. References

- Zhang et al., *CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich
  Annotations*, ECCV 2020.
- Dolhansky et al., *The DeepFake Detection Challenge (DFDC) Dataset*, 2020.
- Yu et al., *Searching Central Difference Convolutional Networks for Face
  Anti-Spoofing*, CVPR 2020.
- ISO/IEC 30107-3, *Biometric presentation attack detection — Part 3: Testing and
  reporting*.
