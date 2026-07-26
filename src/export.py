"""Deployment: ONNX export, INT8 static quantisation, CPU latency benchmark (sec 10).

Produces ``models/spectralive_fp32.onnx``, ``models/spectralive_int8.onnx`` and
``results/deployment.csv``.

Four things are checked, in this order, because a later one is meaningless if an
earlier one fails:

  1. EXPORT PARITY -- max |PyTorch - ONNXRuntime| over 100 samples must be < 1e-4.
     This is why the DWT is a frozen strided convolution rather than pytorch_wavelets:
     it exports cleanly and quantises with the rest of the graph. The same check runs
     on an untrained model at stage 3c so an export wall is hit early, not at the end.
  2. STATIC INT8 QUANTISATION over ~500 calibration images. Static, not dynamic:
     static quantises activations too, which is where the real latency win lives on a
     conv-heavy model.
  3. LATENCY -- 200 warmup + 1000 timed single-image runs, mean AND p95, at 1 and 4
     threads. p95 matters: a KYC flow is judged on its slow requests.
  4. ACCURACY COST -- ACER for FP32 and INT8 on the same test set, stated plainly in
     percentage points.

Usage::

    python -m src.export --config configs/protocol_p1.yaml \\
        --checkpoint models/checkpoints/p1_both_seed1337.pt
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import onnxruntime as ort
import torch

from src import metrics as M
from src.data.dataset import make_dataset, make_loader
from src.evaluate import fit_thresholds, load_checkpoint, predict
from src.models.spectralive import LogitWrapper
from src.utils import (
    add_override_argument,
    append_result_row,
    file_size_mb,
    get_device,
    get_logger,
    load_config,
    resolve_path,
    set_seed,
    write_json,
)

LOGGER = get_logger()

INPUT_NAME = "image"
OUTPUT_NAME = "attack_probability"
PARITY_TOLERANCE = 1e-4

# The spec asks for opset 17; torch's dynamo exporter cannot emit it for this graph and
# silently produces 18 (see export_fp32). Requesting 18 avoids a noisy failed
# down-conversion, and the opset actually written is verified after export either way.
DEFAULT_OPSET = 18


# --------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------
def onnx_size_mb(path: Path) -> float:
    """On-disk size of an ONNX model INCLUDING any external weight file.

    torch>=2.6's dynamo exporter writes weights to a sibling ``<name>.onnx.data`` by
    default. Reporting only the ``.onnx`` stub understates the real model size by an
    order of magnitude and makes the INT8 artifact look *larger* than FP32. Size is a
    stated deliverable (sec 10), so it is measured over everything that must ship.
    """
    path = Path(path)
    total = path.stat().st_size if path.exists() else 0
    external = path.with_suffix(path.suffix + ".data")
    if external.exists():
        total += external.stat().st_size
    return total / (1024 * 1024)


def consolidate_onnx(path: Path) -> Path:
    """Fold any external weight file back into a single self-contained .onnx.

    Two reasons this matters rather than being cosmetic:
      * the deployed artifact should be one file, and its size should be the number
        reported in the README;
      * ``quant_pre_process`` and the static quantiser are markedly happier with a
        self-contained graph.
    """
    import onnx

    path = Path(path)
    external = path.with_suffix(path.suffix + ".data")
    if not external.exists():
        return path

    model = onnx.load(str(path), load_external_data=True)
    onnx.save(model, str(path), save_as_external_data=False)
    external.unlink(missing_ok=True)
    return path


def actual_opset(path: Path) -> int:
    """Opset version actually present in a saved model (may differ from the request)."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    for entry in model.opset_import:
        if entry.domain in ("", "ai.onnx"):
            return int(entry.version)
    return -1


def export_fp32(
    model: torch.nn.Module,
    out_path: Path,
    image_size: int = 224,
    opset: int = DEFAULT_OPSET,
) -> Path:
    """Export the attack-probability head with a dynamic batch axis.

    OPSET NOTE. The spec asks for opset 17. torch >= 2.9 routes export through the
    dynamo exporter, which has no opset-17 implementations for some operators in this
    graph; it emits opset 18, attempts a down-conversion, fails, and keeps 18 -- while
    still reporting success. Rather than claim a version we did not produce, the default
    here is 18 and the opset actually written to disk is verified and logged.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = LogitWrapper(model, apply_sigmoid=True).eval().cpu()
    dummy = torch.randn(1, 3, image_size, image_size)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(out_path),
            opset_version=opset,
            input_names=[INPUT_NAME],
            output_names=[OUTPUT_NAME],
            dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
        )
    consolidate_onnx(out_path)
    written = actual_opset(out_path)
    if written != opset:
        LOGGER.warning(
            "Requested opset %d but the exporter wrote opset %d. Reporting the opset "
            "actually produced.",
            opset,
            written,
        )
    LOGGER.info(
        "FP32 ONNX -> %s (%.2f MB, self-contained, opset %d)",
        out_path,
        onnx_size_mb(out_path),
        written,
    )
    return out_path


def check_parity(
    model: torch.nn.Module,
    onnx_path: Path,
    loader,
    n_samples: int = 100,
    image_size: int = 224,
) -> float:
    """Max absolute difference between PyTorch and ONNX Runtime outputs."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    wrapper = LogitWrapper(model, apply_sigmoid=True).eval().cpu()

    collected, deltas = 0, []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].cpu()
            torch_out = wrapper(images).numpy()
            onnx_out = session.run(None, {INPUT_NAME: images.numpy()})[0]
            deltas.append(np.abs(torch_out - onnx_out.reshape(torch_out.shape)).max())
            collected += len(images)
            if collected >= n_samples:
                break

    worst = float(max(deltas)) if deltas else float("nan")
    verdict = "OK" if worst < PARITY_TOLERANCE else "FAILED"
    LOGGER.info(
        "export parity over %d samples: max |torch - onnx| = %.3e (< %.0e? %s)",
        collected, worst, PARITY_TOLERANCE, verdict,
    )
    if worst >= PARITY_TOLERANCE:
        raise RuntimeError(
            f"ONNX parity check failed: {worst:.3e} >= {PARITY_TOLERANCE}. "
            "Do not ship or benchmark this graph."
        )
    return worst


# --------------------------------------------------------------------------------------
# Quantisation
# --------------------------------------------------------------------------------------
class CalibrationReader:
    """Feeds ~500 training images to the static quantiser.

    Training images, not test: calibration is part of building the model, and using
    test data here would leak the evaluation set into the deployed artifact.
    """

    def __init__(self, loader, n_samples: int = 500) -> None:
        self.batches: list[dict[str, np.ndarray]] = []
        collected = 0
        for batch in loader:
            images = batch["image"].numpy()
            self.batches.append({INPUT_NAME: images})
            collected += len(images)
            if collected >= n_samples:
                break
        self.n_samples = collected
        self._iter: Iterator | None = None

    def get_next(self):
        if self._iter is None:
            self._iter = iter(self.batches)
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = None


def quantize_int8(fp32_path: Path, int8_path: Path, reader: CalibrationReader) -> Path:
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    # Pre-processing folds BatchNorm into the preceding Conv and runs shape inference.
    # Without it the per-channel quantiser trips over rank-1 BN weights. ONNX Runtime's
    # symbolic shape inference chokes on some dynamo-exported graphs, so retry with it
    # disabled before giving up -- the BN folding is the part that actually matters.
    prepared = fp32_path.with_name(fp32_path.stem + "_prepared.onnx")
    source = fp32_path
    for skip_symbolic in (False, True):
        try:
            quant_pre_process(
                str(fp32_path), str(prepared), skip_symbolic_shape=skip_symbolic
            )
            source = consolidate_onnx(prepared)
            LOGGER.info(
                "quant_pre_process OK (skip_symbolic_shape=%s)", skip_symbolic
            )
            break
        except Exception as exc:
            LOGGER.warning(
                "quant_pre_process failed with skip_symbolic_shape=%s (%s: %s)",
                skip_symbolic,
                type(exc).__name__,
                exc or "no message",
            )
    if source is fp32_path:
        LOGGER.warning(
            "Quantising the un-preprocessed graph: BatchNorm is not folded, so the "
            "INT8 model may be slightly worse than it needs to be."
        )

    quantize_static(
        model_input=str(source),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    consolidate_onnx(int8_path)
    prepared.unlink(missing_ok=True)
    prepared.with_suffix(prepared.suffix + ".data").unlink(missing_ok=True)
    LOGGER.info("INT8 ONNX -> %s (%.2f MB)", int8_path, onnx_size_mb(int8_path))
    return int8_path


# --------------------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------------------
def benchmark(
    onnx_path: Path,
    threads: int,
    image_size: int = 224,
    warmup: int = 200,
    runs: int = 1000,
) -> dict:
    """Single-image CPU latency: mean and p95, at a fixed thread count."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
    )

    sample = {INPUT_NAME: np.random.randn(1, 3, image_size, image_size).astype(np.float32)}
    for _ in range(warmup):
        session.run(None, sample)

    timings = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        started = time.perf_counter()
        session.run(None, sample)
        timings[i] = (time.perf_counter() - started) * 1000.0

    return {
        f"latency_mean_ms_{threads}t": round(float(timings.mean()), 3),
        f"latency_p95_ms_{threads}t": round(float(np.percentile(timings, 95)), 3),
        f"latency_p50_ms_{threads}t": round(float(np.median(timings)), 3),
    }


# --------------------------------------------------------------------------------------
# ONNX-side scoring, so the accuracy cost is measured on the deployed artifact
# --------------------------------------------------------------------------------------
def onnx_scores(onnx_path: Path, loader) -> np.ndarray:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    scores = [
        session.run(None, {INPUT_NAME: batch["image"].numpy()})[0].reshape(-1)
        for batch in loader
    ]
    return np.concatenate(scores)


def acer_from_scores(scores: np.ndarray, reference, threshold: float) -> M.PadMetrics:
    return M.evaluate_scores(
        scores, reference.labels, reference.attack_types, threshold, criterion="eer"
    )


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
def run(cfg: dict, checkpoint: Path, calib_samples: int = 500, runs: int = 1000) -> dict:
    set_seed(int(cfg.get("seed", 1337)))
    protocol = cfg["protocol"]
    image_size = int(cfg.get("data", {}).get("image_size", 224))
    models_dir = resolve_path(cfg, "models_dir")
    results_dir = resolve_path(cfg, "results_dir")

    model, _ = load_checkpoint(checkpoint, cfg, torch.device("cpu"))

    train_loader = make_loader(cfg, make_dataset(cfg, "train", protocol=protocol))
    val_loader = make_loader(cfg, make_dataset(cfg, "val", protocol=protocol))
    test_loader = make_loader(cfg, make_dataset(cfg, "test", protocol=protocol))

    # 1. Export + parity
    fp32_path = export_fp32(model, models_dir / "spectralive_fp32.onnx", image_size)
    parity = check_parity(model, fp32_path, test_loader, 100, image_size)

    # 2. Static INT8
    reader = CalibrationReader(train_loader, calib_samples)
    LOGGER.info("calibrating INT8 on %d training images", reader.n_samples)
    int8_path = quantize_int8(fp32_path, models_dir / "spectralive_int8.onnx", reader)

    # 3. Accuracy cost, measured on the deployed graphs. The threshold is fitted on
    #    validation using the FP32 graph and then applied frozen to both, exactly as a
    #    deployment would: you do not get to re-tune after quantising.
    device = get_device(prefer_cuda=False)
    val_preds = predict(model, val_loader, device)
    test_preds = predict(model, test_loader, device)
    threshold = fit_thresholds(val_preds)["eer"]

    fp32_metrics = acer_from_scores(onnx_scores(fp32_path, test_loader), test_preds, threshold)
    int8_metrics = acer_from_scores(onnx_scores(int8_path, test_loader), test_preds, threshold)
    delta_acer = (int8_metrics.acer - fp32_metrics.acer) * 100

    # 4. Latency
    rows = []
    for name, path, metrics in (
        ("fp32", fp32_path, fp32_metrics),
        ("int8", int8_path, int8_metrics),
    ):
        row = {
            "protocol": protocol,
            "precision": name,
            "model_path": str(path),
            "size_mb": round(onnx_size_mb(path), 3),
            "acer": round(metrics.acer * 100, 4),
            "apcer_mean": round(metrics.apcer_mean * 100, 4),
            "bpcer": round(metrics.bpcer * 100, 4),
            "auc": round(metrics.auc, 6),
            "threshold": round(threshold, 6),
            "opset": actual_opset(path),
            "parity_max_abs_diff": f"{parity:.3e}" if name == "fp32" else "",
            "acer_delta_vs_fp32_pp": 0.0 if name == "fp32" else round(delta_acer, 4),
            "calibration_samples": reader.n_samples if name == "int8" else "",
            "n_test": len(test_preds),
            "timed_runs": runs,
        }
        for threads in (1, 4):
            row.update(benchmark(path, threads, image_size, runs=runs))
        append_result_row(results_dir / "deployment.csv", row)
        rows.append(row)

        LOGGER.info(
            "%-4s | %5.2f MB | ACER %6.2f%% | 1 thread %6.2f ms (p95 %6.2f) | "
            "4 threads %6.2f ms (p95 %6.2f)",
            name.upper(),
            row["size_mb"],
            row["acer"],
            row["latency_mean_ms_1t"],
            row["latency_p95_ms_1t"],
            row["latency_mean_ms_4t"],
            row["latency_p95_ms_4t"],
        )

    LOGGER.info(
        "INT8 accuracy cost: %+.2f percentage points of ACER, for a %.1fx smaller "
        "model (%.2f MB -> %.2f MB).",
        delta_acer,
        rows[0]["size_mb"] / max(rows[1]["size_mb"], 1e-6),
        rows[0]["size_mb"],
        rows[1]["size_mb"],
    )
    write_json({"rows": rows, "parity_max_abs_diff": parity},
               results_dir / "deployment.json")
    return {"rows": rows, "parity": parity}


def smoke_test(cfg: dict) -> None:
    """Stage 3c gate: export an UNTRAINED model and run it in ONNX Runtime.

    Run this before investing in training. A late export failure would invalidate the
    architecture after everything else is finished.
    """
    from src.models.spectralive import build_model

    image_size = int(cfg.get("data", {}).get("image_size", 224))
    model = build_model(cfg).eval()
    path = resolve_path(cfg, "models_dir") / "_smoke_untrained.onnx"
    export_fp32(model, path, image_size)

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    sample = np.random.randn(2, 3, image_size, image_size).astype(np.float32)
    onnx_out = session.run(None, {INPUT_NAME: sample})[0].reshape(-1)
    with torch.no_grad():
        torch_out = LogitWrapper(model)(torch.from_numpy(sample)).numpy().reshape(-1)

    worst = float(np.abs(onnx_out - torch_out).max())
    LOGGER.info("stage 3c smoke test: max |torch - onnx| = %.3e", worst)
    if worst >= PARITY_TOLERANCE:
        raise RuntimeError(f"Untrained-model export parity failed: {worst:.3e}")
    # Dynamic batch axis must genuinely be dynamic.
    session.run(None, {INPUT_NAME: np.random.randn(5, 3, image_size, image_size).astype(np.float32)})
    size = onnx_size_mb(path)
    del session
    path.unlink(missing_ok=True)
    path.with_suffix(path.suffix + ".data").unlink(missing_ok=True)
    LOGGER.info(
        "stage 3c PASSED: DWT-as-conv exports and runs with a dynamic batch axis "
        "(%.2f MB FP32)",
        size,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/protocol_p1.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Stage 3c: export an untrained model; no checkpoint or data needed.",
    )
    parser.add_argument("--calib-samples", type=int, default=500)
    parser.add_argument("--runs", type=int, default=1000)
    add_override_argument(parser)
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    if args.smoke_test:
        smoke_test(cfg)
        return 0
    if not args.checkpoint:
        parser.error("--checkpoint is required unless --smoke-test is given")
    run(cfg, Path(args.checkpoint), args.calib_samples, args.runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
