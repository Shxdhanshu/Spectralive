"""ISO/IEC 30107-3 presentation-attack-detection metrics.

CONVENTIONS (fixed once, used everywhere; do not change without updating the README)
------------------------------------------------------------------------------------
* ``label``  : 1 = attack (presentation or injection), 0 = bona fide / live.
* ``score``  : the model's estimated P(attack), in [0, 1]. Higher = more suspicious.
* ``decision``: predict ATTACK when ``score >= threshold``.

Under that convention the ISO vocabulary maps onto the confusion matrix as:

    APCER  = P(score <  threshold | attack)     attack wrongly ACCEPTED as live
    BPCER  = P(score >= threshold | live)       genuine user wrongly REJECTED
    ACER   = (mean-APCER + BPCER) / 2
    HTER   = (pooled-APCER + BPCER) / 2         at the EER threshold
    AUC    = ranking quality, attack as the positive class

APCER is defined *per attack type*; the ISO convention reports the maximum over types
because a system is only as strong as its weakest attack. We report the max AND the
mean, plus the sample count per type, because max-APCER is dominated by whichever
attack type has the fewest samples and is consequently very noisy. ACER is computed
from mean-APCER -- stated explicitly here and in the README.

"TPR @ FAR = 1%" is read with attack as the positive class: the fraction of attacks
caught while falsely rejecting at most 1% of genuine users. That makes it numerically
identical to (1 - pooled-APCER) evaluated at the BPCER=1% threshold, which is the
production-realistic operating point.

There is deliberately NO accuracy function in this module (failure mode 3, sec 12).
The classes are heavily imbalanced; accuracy would be meaningless and its presence
would invite someone to quote it.

THRESHOLDS ARE FITTED ON VALIDATION ONLY. The fitting functions are named
``fit_*_threshold`` and every call site passes validation scores. ``evaluate_scores``
takes a threshold as a required argument and cannot derive one, which makes fitting on
test structurally impossible rather than merely discouraged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score

# Label constants, so call sites never hardcode 0/1.
LIVE = 0
ATTACK = 1

# attack_type value used for bona-fide rows.
LIVE_TYPE = "live"


# --------------------------------------------------------------------------------------
# Threshold fitting -- VALIDATION ONLY
# --------------------------------------------------------------------------------------
def fit_eer_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Threshold at which pooled APCER equals BPCER (the Equal Error Rate point).

    Args:
        scores: P(attack) for each **validation** sample.
        labels: 1 = attack, 0 = live.

    Returns:
        The EER threshold. Apply it frozen to test.
    """
    scores, labels = _as_arrays(scores, labels)
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=ATTACK)
    # fpr = BPCER (live called attack); 1 - tpr = APCER (attack called live).
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    thr = float(thresholds[idx])
    # roc_curve prepends an +inf threshold; clamp so the returned value is usable.
    return float(np.clip(thr, 0.0, 1.0)) if np.isfinite(thr) else 1.0


def fit_bpcer_threshold(
    scores: np.ndarray, labels: np.ndarray, target_bpcer: float = 0.01
) -> float:
    """Lowest threshold whose BPCER on **validation** is <= ``target_bpcer``.

    BPCER(t) = mean(live >= t) decreases monotonically as t rises, so the *lowest*
    qualifying threshold is the one that catches the most attacks subject to the
    constraint. This is the production-realistic operating point: tune the system to
    reject at most 1% of genuine users, then see how many attacks still get through.

    Exact construction: at most ``k = floor(target * n_live)`` live scores may sit at
    or above the threshold, so t must be just above the (k+1)-th largest live score.
    """
    scores, labels = _as_arrays(scores, labels)
    live = scores[labels == LIVE]
    if live.size == 0:
        raise ValueError("Cannot fit a BPCER threshold without any bona-fide samples.")
    if not 0.0 <= target_bpcer <= 1.0:
        raise ValueError(f"target_bpcer must be in [0, 1], got {target_bpcer}.")

    n = live.size
    k = int(np.floor(target_bpcer * n))
    if k >= n:
        # Every bona-fide sample may be rejected; the lowest possible threshold wins.
        return 0.0
    descending = np.sort(live)[::-1]
    return float(np.nextafter(descending[k], np.inf))


def fit_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    criterion: str,
    bpcer_target: float = 0.01,
) -> float:
    """Dispatch to a named fitting criterion. ``criterion`` in {'eer', 'bpcer1'}."""
    if criterion == "eer":
        return fit_eer_threshold(scores, labels)
    if criterion in ("bpcer1", "bpcer"):
        return fit_bpcer_threshold(scores, labels, bpcer_target)
    raise ValueError(f"Unknown threshold criterion: {criterion!r}")


# --------------------------------------------------------------------------------------
# Core metrics
# --------------------------------------------------------------------------------------
@dataclass
class PadMetrics:
    """Threshold-dependent and threshold-free PAD metrics for one evaluation."""

    threshold: float
    criterion: str
    apcer_mean: float
    apcer_max: float
    apcer_max_type: str
    apcer_pooled: float
    bpcer: float
    acer: float
    hter: float
    auc: float
    tpr_at_far: dict[float, float] = field(default_factory=dict)
    n_live: int = 0
    n_attack: int = 0
    per_type: list[dict] = field(default_factory=list)

    def to_row(self) -> dict:
        """Flatten to a single CSV row."""
        row = {
            "criterion": self.criterion,
            "threshold": round(self.threshold, 6),
            "apcer_mean": _pct(self.apcer_mean),
            "apcer_max": _pct(self.apcer_max),
            "apcer_max_type": self.apcer_max_type,
            "apcer_pooled": _pct(self.apcer_pooled),
            "bpcer": _pct(self.bpcer),
            "acer": _pct(self.acer),
            "hter": _pct(self.hter),
            "auc": round(self.auc, 6),
            "n_live": self.n_live,
            "n_attack": self.n_attack,
        }
        for far, tpr in self.tpr_at_far.items():
            row[f"tpr_at_far_{_far_key(far)}"] = _pct(tpr)
        return row


def evaluate_scores(
    scores: np.ndarray,
    labels: np.ndarray,
    attack_types: Sequence[str],
    threshold: float,
    criterion: str = "custom",
    far_targets: Sequence[float] = (0.01, 0.001),
) -> PadMetrics:
    """Compute every reported metric at a **given** threshold.

    The threshold is a required argument on purpose: this function cannot fit one, so
    it cannot accidentally be fitted on the test set (failure mode 2, sec 12).

    Args:
        scores: P(attack), shape (N,).
        labels: 1 = attack, 0 = live, shape (N,).
        attack_types: Per-sample attack type string; ``'live'`` for bona-fide rows.
            APCER is broken down over the distinct non-live values.
        threshold: Decision threshold, fitted on validation.
        criterion: Name of the fitting criterion, carried into the result row.
        far_targets: FAR operating points for TPR@FAR. These are threshold-free
            (swept over the ROC), not evaluated at ``threshold``.
    """
    scores, labels = _as_arrays(scores, labels)
    attack_types = np.asarray(attack_types, dtype=object)
    if len(attack_types) != len(scores):
        raise ValueError("attack_types must align with scores/labels.")

    live_mask = labels == LIVE
    attack_mask = ~live_mask
    n_live, n_attack = int(live_mask.sum()), int(attack_mask.sum())
    if n_live == 0 or n_attack == 0:
        raise ValueError(
            f"Need both classes to evaluate (live={n_live}, attack={n_attack})."
        )

    # BPCER: bona-fide presentations rejected.
    bpcer = float(np.mean(scores[live_mask] >= threshold))

    # APCER per attack type: attacks accepted as live.
    per_type: list[dict] = []
    for atype in sorted({str(t) for t in attack_types[attack_mask]}):
        mask = attack_mask & (attack_types == atype)
        apcer_t = float(np.mean(scores[mask] < threshold))
        per_type.append(
            {"attack_type": atype, "n": int(mask.sum()), "apcer": _pct(apcer_t)}
        )

    apcer_values = np.array([d["apcer"] / 100.0 for d in per_type], dtype=float)
    apcer_mean = float(apcer_values.mean()) if apcer_values.size else float("nan")
    max_idx = int(np.argmax(apcer_values)) if apcer_values.size else -1
    apcer_max = float(apcer_values[max_idx]) if max_idx >= 0 else float("nan")
    apcer_max_type = per_type[max_idx]["attack_type"] if max_idx >= 0 else "n/a"

    # Pooled APCER ignores the type breakdown -- this is the one that pairs with
    # BPCER to form HTER, and the one TPR@FAR complements.
    apcer_pooled = float(np.mean(scores[attack_mask] < threshold))

    acer = (apcer_mean + bpcer) / 2.0
    hter = (apcer_pooled + bpcer) / 2.0
    auc = float(roc_auc_score(labels, scores))

    tpr_at_far = {
        float(far): tpr_at_far_target(scores, labels, float(far)) for far in far_targets
    }

    return PadMetrics(
        threshold=float(threshold),
        criterion=criterion,
        apcer_mean=apcer_mean,
        apcer_max=apcer_max,
        apcer_max_type=apcer_max_type,
        apcer_pooled=apcer_pooled,
        bpcer=bpcer,
        acer=acer,
        hter=hter,
        auc=auc,
        tpr_at_far=tpr_at_far,
        n_live=n_live,
        n_attack=n_attack,
        per_type=per_type,
    )


def tpr_at_far_target(
    scores: np.ndarray, labels: np.ndarray, far_target: float
) -> float:
    """Attack detection rate when at most ``far_target`` of live users are rejected.

    FAR here is the false-alarm rate on bona-fide samples (== BPCER); TPR is the
    fraction of attacks correctly flagged.
    """
    scores, labels = _as_arrays(scores, labels)
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=ATTACK)
    eligible = fpr <= far_target
    if not eligible.any():
        return 0.0
    return float(np.max(tpr[eligible]))


def equal_error_rate(scores: np.ndarray, labels: np.ndarray) -> float:
    """EER value itself (not the threshold). Useful for reporting and for tests."""
    scores, labels = _as_arrays(scores, labels)
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=ATTACK)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


# --------------------------------------------------------------------------------------
# Curve data (consumed by src/interpret.py)
# --------------------------------------------------------------------------------------
def roc_points(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(FPR, TPR) with attack as the positive class."""
    scores, labels = _as_arrays(scores, labels)
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=ATTACK)
    return fpr, tpr


def det_points(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(BPCER, APCER) -- the DET curve axes used in the biometrics literature."""
    scores, labels = _as_arrays(scores, labels)
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=ATTACK)
    return fpr, 1.0 - tpr


def confusion_counts(
    scores: np.ndarray, labels: np.ndarray, threshold: float
) -> dict[str, int]:
    """Raw confusion counts at a threshold. Counts, not rates -- see module docstring
    for why no accuracy is derived from them."""
    scores, labels = _as_arrays(scores, labels)
    pred_attack = scores >= threshold
    is_attack = labels == ATTACK
    return {
        "attack_detected": int(np.sum(pred_attack & is_attack)),
        "attack_accepted_as_live": int(np.sum(~pred_attack & is_attack)),
        "live_accepted": int(np.sum(~pred_attack & ~is_attack)),
        "live_rejected": int(np.sum(pred_attack & ~is_attack)),
    }


# --------------------------------------------------------------------------------------
# Grouped / sliced evaluation (fairness, sec 7.5)
# --------------------------------------------------------------------------------------
def evaluate_by_group(
    scores: np.ndarray,
    labels: np.ndarray,
    attack_types: Sequence[str],
    groups: Sequence[str],
    threshold: float,
    min_group_size: int = 50,
) -> tuple[list[dict], dict]:
    """Per-demographic-group APCER/BPCER plus the max inter-group spread.

    Args:
        min_group_size: Groups smaller than this are still reported but flagged
            ``underpowered``, so a reader can see which numbers are supported by
            enough data.

    Returns:
        (per-group rows, spread summary in percentage points).
    """
    scores, labels = _as_arrays(scores, labels)
    groups = np.asarray(groups, dtype=object)
    attack_types = np.asarray(attack_types, dtype=object)

    rows: list[dict] = []
    for group in sorted({str(g) for g in groups}):
        mask = groups == group
        g_labels = labels[mask]
        n_live = int(np.sum(g_labels == LIVE))
        n_attack = int(np.sum(g_labels == ATTACK))
        row = {
            "group": group,
            "n_total": int(mask.sum()),
            "n_live": n_live,
            "n_attack": n_attack,
            "underpowered": bool(mask.sum() < min_group_size),
        }
        row["apcer"] = (
            _pct(float(np.mean(scores[mask][g_labels == ATTACK] < threshold)))
            if n_attack
            else float("nan")
        )
        row["bpcer"] = (
            _pct(float(np.mean(scores[mask][g_labels == LIVE] >= threshold)))
            if n_live
            else float("nan")
        )
        if n_live and n_attack:
            row["acer"] = round((row["apcer"] + row["bpcer"]) / 2.0, 4)
        else:
            row["acer"] = float("nan")
        rows.append(row)

    def _spread(key: str) -> float:
        vals = [r[key] for r in rows if not np.isnan(r[key]) and not r["underpowered"]]
        return round(max(vals) - min(vals), 4) if len(vals) >= 2 else float("nan")

    summary = {
        "n_groups": len(rows),
        "n_groups_powered": sum(1 for r in rows if not r["underpowered"]),
        "apcer_spread_pp": _spread("apcer"),
        "bpcer_spread_pp": _spread("bpcer"),
        "acer_spread_pp": _spread("acer"),
    }
    return rows, summary


# --------------------------------------------------------------------------------------
# Internals
# --------------------------------------------------------------------------------------
def _as_arrays(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels).ravel().astype(int)
    if scores.shape != labels.shape:
        raise ValueError(f"scores {scores.shape} and labels {labels.shape} disagree.")
    bad = set(np.unique(labels)) - {LIVE, ATTACK}
    if bad:
        raise ValueError(f"labels must be 0 (live) or 1 (attack); found {sorted(bad)}.")
    return scores, labels


def _pct(x: float) -> float:
    """Rates are reported as percentages throughout, rounded to 4 dp."""
    return round(float(x) * 100.0, 4)


def _far_key(far: float) -> str:
    return f"{far:g}".replace(".", "p")
