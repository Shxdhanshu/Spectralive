"""Metric correctness on known inputs with hand-computed expected values.

Spec stage 3: "test_metrics.py passes on synthetic inputs".

The worked example used throughout:

    live   scores: 0.10  0.20  0.30  0.40                 (label 0, type 'live')
    attack scores: 0.60  0.70                             (label 1, type 'print')
                   0.35  0.90                             (label 1, type 'replay')

At threshold 0.5:
    BPCER          = #{live >= 0.5} / 4         = 0/4  = 0.00
    APCER[print]   = #{print < 0.5} / 2         = 0/2  = 0.00
    APCER[replay]  = #{replay < 0.5} / 2        = 1/2  = 0.50
    APCER mean     = (0.00 + 0.50) / 2                 = 0.25
    APCER max      = 0.50   (replay)
    APCER pooled   = #{attack < 0.5} / 4        = 1/4  = 0.25
    ACER           = (0.25 + 0.00) / 2                 = 0.125
    HTER           = (0.25 + 0.00) / 2                 = 0.125
    AUC            = 15 concordant of 16 pairs         = 0.9375
"""

from __future__ import annotations

import ast
import inspect
import re

import numpy as np
import pytest

from src import metrics as M


LIVE_SCORES = [0.10, 0.20, 0.30, 0.40]
PRINT_SCORES = [0.60, 0.70]
REPLAY_SCORES = [0.35, 0.90]

SCORES = np.array(LIVE_SCORES + PRINT_SCORES + REPLAY_SCORES)
LABELS = np.array([0, 0, 0, 0, 1, 1, 1, 1])
TYPES = ["live"] * 4 + ["print"] * 2 + ["replay"] * 2


# --------------------------------------------------------------------------------------
# Core metric values
# --------------------------------------------------------------------------------------
def test_worked_example_at_threshold_0p5():
    m = M.evaluate_scores(SCORES, LABELS, TYPES, threshold=0.5, criterion="manual")

    assert m.bpcer == pytest.approx(0.0)
    assert m.apcer_mean == pytest.approx(0.25)
    assert m.apcer_max == pytest.approx(0.50)
    assert m.apcer_max_type == "replay"
    assert m.apcer_pooled == pytest.approx(0.25)
    assert m.acer == pytest.approx(0.125)
    assert m.hter == pytest.approx(0.125)
    assert m.auc == pytest.approx(0.9375)
    assert (m.n_live, m.n_attack) == (4, 4)


def test_per_type_breakdown_carries_sample_counts():
    """Per-type APCER is useless without its n -- max-APCER is dominated by the
    rarest type, so a reader must be able to see which numbers are supported."""
    m = M.evaluate_scores(SCORES, LABELS, TYPES, threshold=0.5)
    by_type = {d["attack_type"]: d for d in m.per_type}

    assert set(by_type) == {"print", "replay"}
    assert by_type["print"]["n"] == 2 and by_type["print"]["apcer"] == pytest.approx(0.0)
    assert by_type["replay"]["n"] == 2 and by_type["replay"]["apcer"] == pytest.approx(50.0)


def test_acer_uses_mean_apcer_not_max():
    """Stated explicitly in the spec: ACER = (mean-APCER + BPCER) / 2."""
    m = M.evaluate_scores(SCORES, LABELS, TYPES, threshold=0.5)
    assert m.acer == pytest.approx((m.apcer_mean + m.bpcer) / 2)
    assert m.acer != pytest.approx((m.apcer_max + m.bpcer) / 2)


def test_hter_uses_pooled_apcer():
    m = M.evaluate_scores(SCORES, LABELS, TYPES, threshold=0.5)
    assert m.hter == pytest.approx((m.apcer_pooled + m.bpcer) / 2)


def test_perfect_separation_gives_zero_error():
    scores = np.array([0.0, 0.1, 0.9, 1.0])
    labels = np.array([0, 0, 1, 1])
    types = ["live", "live", "print", "print"]
    m = M.evaluate_scores(scores, labels, types, threshold=0.5)
    assert m.apcer_mean == 0.0 and m.bpcer == 0.0 and m.acer == 0.0
    assert m.auc == pytest.approx(1.0)


def test_rates_are_directional():
    """Threshold 0 accepts nothing (BPCER=1, APCER=0); threshold 1.01 accepts
    everything (BPCER=0, APCER=1). Catches an inverted comparison."""
    lo = M.evaluate_scores(SCORES, LABELS, TYPES, threshold=0.0)
    hi = M.evaluate_scores(SCORES, LABELS, TYPES, threshold=1.01)
    assert lo.bpcer == pytest.approx(1.0) and lo.apcer_pooled == pytest.approx(0.0)
    assert hi.bpcer == pytest.approx(0.0) and hi.apcer_pooled == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# Threshold fitting
# --------------------------------------------------------------------------------------
def test_eer_threshold_matches_hand_computation():
    """At t=0.40: BPCER = #{0.40 >= 0.40}/4 = 0.25 and APCER = #{0.35 < 0.40}/4 = 0.25."""
    thr = M.fit_eer_threshold(SCORES, LABELS)
    assert thr == pytest.approx(0.40)
    assert M.equal_error_rate(SCORES, LABELS) == pytest.approx(0.25)

    m = M.evaluate_scores(SCORES, LABELS, TYPES, threshold=thr, criterion="eer")
    assert m.bpcer == pytest.approx(m.apcer_pooled)


def test_bpcer_threshold_is_the_lowest_that_meets_the_budget():
    """Lowest t with BPCER <= 25% is just above 0.30 (leaving exactly one live
    sample, 0.40, rejected). A higher t would also satisfy the budget but would
    needlessly let more attacks through."""
    thr = M.fit_bpcer_threshold(SCORES, LABELS, target_bpcer=0.25)
    assert 0.30 < thr <= 0.3000001
    m = M.evaluate_scores(SCORES, LABELS, TYPES, threshold=thr)
    assert m.bpcer == pytest.approx(0.25)
    # ... and nothing lower would: dropping just below 0.30 rejects two live samples.
    worse = M.evaluate_scores(SCORES, LABELS, TYPES, threshold=0.2999999)
    assert worse.bpcer > 0.25


def test_bpcer_threshold_budget_is_never_exceeded():
    rng = np.random.default_rng(0)
    for target in (0.001, 0.01, 0.05, 0.10):
        scores = np.concatenate([rng.beta(2, 5, 500), rng.beta(5, 2, 500)])
        labels = np.array([0] * 500 + [1] * 500)
        thr = M.fit_bpcer_threshold(scores, labels, target_bpcer=target)
        bpcer = float(np.mean(scores[labels == 0] >= thr))
        assert bpcer <= target + 1e-12


def test_fit_threshold_dispatch_and_unknown_criterion():
    assert M.fit_threshold(SCORES, LABELS, "eer") == pytest.approx(
        M.fit_eer_threshold(SCORES, LABELS)
    )
    assert M.fit_threshold(SCORES, LABELS, "bpcer1", bpcer_target=0.25) == pytest.approx(
        M.fit_bpcer_threshold(SCORES, LABELS, 0.25)
    )
    with pytest.raises(ValueError):
        M.fit_threshold(SCORES, LABELS, "whatever-looks-best-on-test")


def test_evaluate_scores_cannot_fit_its_own_threshold():
    """Failure mode 2 (sec 12): fitting a threshold on test must be structurally
    impossible, not merely discouraged. evaluate_scores has no fitting code path and
    refuses to run without an explicit threshold."""
    sig = inspect.signature(M.evaluate_scores)
    assert sig.parameters["threshold"].default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        M.evaluate_scores(SCORES, LABELS, TYPES)  # type: ignore[call-arg]


# --------------------------------------------------------------------------------------
# TPR @ FAR
# --------------------------------------------------------------------------------------
def test_tpr_at_far():
    """FAR = fraction of LIVE users falsely rejected; TPR = fraction of attacks caught.

    At FAR <= 25% the threshold may sit at 0.35, catching all four attacks -> 1.00.
    At FAR <= 1% no live sample may be rejected, so t > 0.40 and only the three
    attacks above 0.40 are caught -> 0.75.
    """
    assert M.tpr_at_far_target(SCORES, LABELS, 0.25) == pytest.approx(1.0)
    assert M.tpr_at_far_target(SCORES, LABELS, 0.01) == pytest.approx(0.75)


def test_tpr_at_far_appears_in_the_row():
    m = M.evaluate_scores(
        SCORES, LABELS, TYPES, threshold=0.5, far_targets=(0.01, 0.001)
    )
    row = m.to_row()
    assert row["tpr_at_far_0p01"] == pytest.approx(75.0)
    assert row["tpr_at_far_0p001"] == pytest.approx(75.0)


# --------------------------------------------------------------------------------------
# Guard rails
# --------------------------------------------------------------------------------------
def test_accuracy_is_absent_from_the_module():
    """Failure mode 3 (sec 12): 'Accuracy is not in metrics.py. At all.'

    Checked against executable code with docstrings stripped, so the module may
    still *explain* why accuracy is absent without tripping the guard.
    """
    tree = ast.parse(inspect.getsource(M))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(
                body[0].value, ast.Constant
            ) and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]

    code = ast.unparse(tree)
    assert not re.search(r"\baccuracy\b", code, flags=re.IGNORECASE), (
        "accuracy must not be computed in metrics.py"
    )
    assert not hasattr(M, "accuracy")

    row = M.evaluate_scores(SCORES, LABELS, TYPES, threshold=0.5).to_row()
    assert not any("acc" in k.lower() and k != "acer" for k in row)


def test_bad_labels_rejected():
    with pytest.raises(ValueError):
        M.evaluate_scores(SCORES, np.array([0, 1, 2, 0, 1, 1, 1, 1]), TYPES, 0.5)
    with pytest.raises(ValueError):
        M.evaluate_scores(SCORES[:4], LABELS, TYPES, 0.5)


def test_single_class_rejected():
    """Evaluating on one class silently produces nonsense; refuse instead."""
    with pytest.raises(ValueError):
        M.evaluate_scores(
            np.array([0.1, 0.2]), np.array([1, 1]), ["print", "print"], 0.5
        )


def test_confusion_counts_sum_to_n():
    counts = M.confusion_counts(SCORES, LABELS, 0.5)
    assert sum(counts.values()) == len(SCORES)
    assert counts["attack_accepted_as_live"] == 1  # the 0.35 replay sample
    assert counts["live_rejected"] == 0


# --------------------------------------------------------------------------------------
# Fairness slicing
# --------------------------------------------------------------------------------------
def test_evaluate_by_group_reports_spread_and_flags_small_groups():
    groups = ["A", "A", "B", "B", "A", "A", "B", "B"]
    rows, summary = M.evaluate_by_group(
        SCORES, LABELS, TYPES, groups, threshold=0.5, min_group_size=2
    )
    by_group = {r["group"]: r for r in rows}
    # Group A attacks are 0.60/0.70 -> both caught -> APCER 0.
    assert by_group["A"]["apcer"] == pytest.approx(0.0)
    # Group B attacks are 0.35/0.90 -> one slips through -> APCER 50%.
    assert by_group["B"]["apcer"] == pytest.approx(50.0)
    assert summary["apcer_spread_pp"] == pytest.approx(50.0)
    assert summary["n_groups"] == 2

    _, tiny = M.evaluate_by_group(
        SCORES, LABELS, TYPES, groups, threshold=0.5, min_group_size=1000
    )
    assert tiny["n_groups_powered"] == 0
    assert np.isnan(tiny["apcer_spread_pp"])


def test_curves_are_monotone_and_paired():
    fpr, tpr = M.roc_points(SCORES, LABELS)
    assert np.all(np.diff(fpr) >= 0) and np.all(np.diff(tpr) >= 0)
    bpcer, apcer = M.det_points(SCORES, LABELS)
    assert np.all(np.diff(apcer) <= 0)
    assert len(bpcer) == len(apcer) == len(fpr)
