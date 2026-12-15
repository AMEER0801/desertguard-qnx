#!/usr/bin/env python3
"""
DesertGuard-QNX -- edge-AI risk model training and C99 export (Phase 1).

Reads ml/dubai_av_telemetry.csv, trains two models on the 8-feature
contract (5 raw + 3 engineered rolling features):

  1. Fault-vs-normal risk model
     StandardScaler -> LogisticRegression (recall-weighted) wrapped in
     CalibratedClassifierCV (Platt sigmoid, 5-fold, ensemble=False).
     The Platt parameters are folded back into the linear layer so the
     exported header stays a single dot product + sigmoid.

  2. Root-cause classifier
     StandardScaler -> multinomial LogisticRegression over the four
     regimes (NORMAL / SANDSTORM / THERMAL / FREEZE).

Outputs:
  * stdout metrics (accuracy, precision, recall, F1, ROC-AUC)
  * ml/metrics.json
  * qnx/include/ai_risk_model.h (auto-generated C99 arrays + inline scorer)

The exported scorer is verified twice: against scikit-learn in numpy and
against a compiled C smoke test (gcc) using four held-out vectors.

Usage:
    python3 ml/train_and_export.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20260401
TEST_SIZE = 0.20

FEATURES = [
    "lidar_drop_pct",
    "cam_dust_glare",
    "soc_temp_c",
    "perception_latency_ms",
    "imu_drift_deg_s",
    "dT_dt",
    "dLidar_dt",
    "latency_jitter_ms",
]

REGIME_NAMES = {
    0: "NORMAL",
    1: "SANDSTORM_LIDAR_DROP",
    2: "THERMAL_THROTTLE_50C",
    3: "PERCEPTION_FREEZE",
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _fmt(x: float) -> str:
    """Shortest round-trip decimal literal for a C double."""
    return repr(float(x))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _platt_parameters(calibrator) -> tuple[float, float]:
    """Recover Platt A, B without relying on sklearn internals.

    The sigmoid calibrator maps a decision score t to
    p = 1 / (1 + exp(-(A*t + B))). Probing three scores and taking the
    logit gives A and B directly, regardless of the internal sign
    convention used by the installed scikit-learn version.
    """
    probe = np.array([-1.0, 0.0, 1.0])
    p = np.asarray(calibrator.predict(probe), dtype=float).reshape(-1)
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    logit = np.log(p / (1.0 - p))
    a = (logit[2] - logit[0]) / 2.0
    b = logit[1]
    return float(a), float(b)


def _confusion(cm: np.ndarray) -> list[list[int]]:
    return [[int(v) for v in row] for row in cm]


def _top_driver_counts(top: np.ndarray, mask: np.ndarray) -> dict[str, int]:
    counts = {name: 0 for name in FEATURES}
    counts["NONE"] = 0
    for idx in top[mask]:
        idx = int(idx)
        counts[FEATURES[idx] if idx >= 0 else "NONE"] += 1
    return counts


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train(df: pd.DataFrame):
    X = df[FEATURES].to_numpy(dtype=np.float64)
    y_regime = df["regime"].to_numpy(dtype=int)
    y_fault = (y_regime != 0).astype(int)

    X_tr, X_te, yr_tr, yr_te = train_test_split(
        X, y_regime, test_size=TEST_SIZE, random_state=SEED, stratify=y_regime
    )
    yf_tr = (yr_tr != 0).astype(int)
    yf_te = (yr_te != 0).astype(int)

    # ---- 1. fault-vs-normal risk model --------------------------------
    risk_base = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.02,  # strong L2 keeps hazard weights monotone
                    class_weight={0: 1.0, 1: 2.5},  # recall-first for faults
                    max_iter=5000,
                    solver="lbfgs",
                    random_state=SEED,
                ),
            ),
        ]
    )
    risk = CalibratedClassifierCV(
        risk_base, method="sigmoid", cv=5, ensemble=False
    )
    risk.fit(X_tr, yf_tr)

    cc = risk.calibrated_classifiers_[0]
    scaler = cc.estimator.named_steps["scaler"]
    clf = cc.estimator.named_steps["clf"]
    calibrator = cc.calibrators[0]

    a_platt, b_platt = _platt_parameters(calibrator)
    means = scaler.mean_.astype(float)
    stds = scaler.scale_.astype(float)
    weights = (a_platt * clf.coef_[0]).astype(float)
    bias = float(a_platt * clf.intercept_[0] + b_platt)

    p_te = risk.predict_proba(X_te)[:, 1]
    z_te = (X_te - means) / stds
    p_export = _sigmoid(z_te @ weights + bias)
    max_err = float(np.max(np.abs(p_export - p_te)))
    if max_err > 1e-9:
        raise AssertionError(f"C export mismatch vs sklearn: {max_err:.3e}")

    y_hat = (p_te >= 0.5).astype(int)
    acc = accuracy_score(yf_te, y_hat)
    prec = precision_score(yf_te, y_hat, zero_division=0)
    rec = recall_score(yf_te, y_hat, zero_division=0)
    f1 = f1_score(yf_te, y_hat, zero_division=0)
    auc = roc_auc_score(yf_te, p_te)

    # Recall-first operating threshold: maximize recall while keeping
    # precision >= 0.95 (a safety supervisor prefers false alarms to misses).
    best_thr, best_recall = 0.5, rec
    for thr in np.linspace(0.05, 0.95, 181):
        yh = (p_te >= thr).astype(int)
        r = recall_score(yf_te, yh, zero_division=0)
        pr = precision_score(yf_te, yh, zero_division=0)
        if pr >= 0.95 and r > best_recall:
            best_thr, best_recall = float(thr), float(r)
    y_op = (p_te >= best_thr).astype(int)
    op_rec = recall_score(yf_te, y_op, zero_division=0)
    op_prec = precision_score(yf_te, y_op, zero_division=0)

    # ---- 2. root-cause classifier -------------------------------------
    root_cause = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    class_weight="balanced",
                    max_iter=8000,
                    random_state=SEED,
                ),
            ),
        ]
    )
    root_cause.fit(X_tr, yr_tr)
    pred_rc = root_cause.predict(X_te)
    rc_acc = accuracy_score(yr_te, pred_rc)
    rc_f1 = f1_score(yr_te, pred_rc, average="macro")
    rc_report = classification_report(
        yr_te,
        pred_rc,
        labels=[0, 1, 2, 3],
        target_names=[REGIME_NAMES[i] for i in range(4)],
        output_dict=True,
        zero_division=0,
    )
    rc_per_class = {
        REGIME_NAMES[i]: float(rc_report[REGIME_NAMES[i]]["f1-score"])
        for i in range(4)
    }

    # ---- explainability -----------------------------------------------
    contrib = z_te * weights
    top_idx = np.where(
        contrib.max(axis=1) > 0.0, contrib.argmax(axis=1), -1
    ).astype(int)
    top_all = _top_driver_counts(top_idx, np.ones(len(top_idx), dtype=bool))
    top_fault = _top_driver_counts(top_idx, yf_te.astype(bool))

    return {
        "n_samples": int(len(df)),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "regime_counts": {
            REGIME_NAMES[k]: int(v)
            for k, v in df["regime"].value_counts().sort_index().items()
        },
        "risk": {
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "roc_auc": float(auc),
            "operating_threshold": best_thr,
            "recall_at_threshold": float(op_rec),
            "precision_at_threshold": float(op_prec),
            "confusion_matrix": _confusion(confusion_matrix(yf_te, y_hat)),
            "max_export_probability_error": max_err,
        },
        "root_cause": {
            "accuracy": float(rc_acc),
            "macro_f1": float(rc_f1),
            "per_class_f1": rc_per_class,
            "confusion_matrix": _confusion(confusion_matrix(yr_te, pred_rc)),
        },
        "explainability": {
            "top_driver_test": top_all,
            "top_driver_faults": top_fault,
        },
        "arrays": {
            "means": means.tolist(),
            "stds": stds.tolist(),
            "weights": weights.tolist(),
            "bias": bias,
        },
        "verify": {
            "X_te": X_te,
            "p_te": p_te,
            "top_idx": top_idx,
            "yr_te": yr_te,
        },
    }


# --------------------------------------------------------------------------
# C header generation
# --------------------------------------------------------------------------
def render_header(result: dict, csv_sha: str, generated_at: str) -> str:
    arrays = result["arrays"]
    risk = result["risk"]
    lines = [
        "/*",
        " * ai_risk_model.h -- auto-generated by ml/train_and_export.py, DO NOT EDIT.",
        " *",
        " * DesertGuard-QNX Phase 1 edge-AI risk model.",
        f" * Generated : {generated_at}",
        f" * Dataset   : ml/dubai_av_telemetry.csv (sha256 {csv_sha})",
        " *",
        " * Model: Platt-calibrated logistic regression, fault (regime != 0)",
        " *        vs normal. The Platt sigmoid is folded into the linear layer,",
        " *        so inference is a single standardized dot product + sigmoid:",
        " *",
        " *            p(fault) = 1 / (1 + exp(-(w . z + b)))",
        " *            z_i      = (x_i - mean_i) / std_i",
        " *",
        " * Pure C99, no external ML runtime, no dynamic allocation.",
        " */",
        "#ifndef AI_RISK_MODEL_H",
        "#define AI_RISK_MODEL_H",
        "",
        "#include <math.h>",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
        '#define AI_RISK_MODEL_VERSION "1.0.0"',
        "#define AI_RISK_FEATURE_COUNT 8",
        "",
        "/* Recall-first operating threshold selected on the 20 % holdout. */",
        f"#define AI_RISK_OPERATING_THRESHOLD {_fmt(risk['operating_threshold'])}",
        "",
        "/* Feature order -- must match sensor_frame_t in telemetry_contract.h. */",
        "static const char *const ai_risk_feature_names[AI_RISK_FEATURE_COUNT] = {",
    ]
    for name in FEATURES:
        lines.append(f'    "{name}",')
    lines += [
        "};",
        "",
        f"/* Standardization means (test accuracy {risk['accuracy']:.4f}, "
        f"recall {risk['recall']:.4f}). */",
        "static const double ai_risk_means[AI_RISK_FEATURE_COUNT] = {",
    ]
    for v in arrays["means"]:
        lines.append(f"    {_fmt(v)},")
    lines += [
        "};",
        "",
        "/* Standardization standard deviations. */",
        "static const double ai_risk_stds[AI_RISK_FEATURE_COUNT] = {",
    ]
    for v in arrays["stds"]:
        lines.append(f"    {_fmt(v)},")
    lines += [
        "};",
        "",
        "/* Folded linear weights (Platt A * logistic coefficients). */",
        "static const double ai_risk_weights[AI_RISK_FEATURE_COUNT] = {",
    ]
    for v in arrays["weights"]:
        lines.append(f"    {_fmt(v)},")
    lines += [
        "};",
        "",
        "/* Folded bias (Platt A * intercept + Platt B). */",
        f"static const double ai_risk_bias = {_fmt(arrays['bias'])};",
        "",
        "static inline double ai_risk_sigmoid(double x)",
        "{",
        "    if (x >= 40.0) {",
        "        return 1.0;",
        "    }",
        "    if (x <= -40.0) {",
        "        return 0.0;",
        "    }",
        "    return 1.0 / (1.0 + exp(-x));",
        "}",
        "",
        "/*",
        " * compute_risk_score -- zero-dependency C99 inference.",
        " *",
        " * feat            : 8 raw features in the order above; no scaling needed.",
        " * top_driver_idx  : optional explainability output; receives the index",
        " *                   of the feature with the largest positive contribution",
        " *                   to the fault logit, or -1 when no feature contributes",
        " *                   positively (normal driving). May be NULL.",
        " *",
        " * Returns P(fault) in [0.0, 1.0]. Non-finite input fails safe to 1.0.",
        " */",
        "static inline double compute_risk_score(",
        "    const double feat[AI_RISK_FEATURE_COUNT], int *top_driver_idx)",
        "{",
        "    double logit = ai_risk_bias;",
        "    double best_contrib = 0.0;",
        "    int best_idx = -1;",
        "    int i;",
        "",
        "    for (i = 0; i < AI_RISK_FEATURE_COUNT; ++i) {",
        "        double z;",
        "        double contrib;",
        "",
        "        if (!isfinite(feat[i])) {",
        "            if (top_driver_idx != 0) {",
        "                *top_driver_idx = i;",
        "            }",
        "            return 1.0;",
        "        }",
        "        z = (feat[i] - ai_risk_means[i]) / ai_risk_stds[i];",
        "        contrib = ai_risk_weights[i] * z;",
        "        logit += contrib;",
        "        if (contrib > best_contrib) {",
        "            best_contrib = contrib;",
        "            best_idx = i;",
        "        }",
        "    }",
        "",
        "    if (top_driver_idx != 0) {",
        "        *top_driver_idx = best_idx;",
        "    }",
        "    return ai_risk_sigmoid(logit);",
        "}",
        "",
        "#ifdef __cplusplus",
        "}",
        "#endif",
        "",
        "#endif /* AI_RISK_MODEL_H */",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# C smoke test
# --------------------------------------------------------------------------
def run_c_smoke_test(root: Path, header_path: Path, result: dict) -> dict:
    """Compile a tiny C program against both headers and compare to sklearn."""
    verify = result["verify"]
    means = np.asarray(result["arrays"]["means"], dtype=float)
    stds = np.asarray(result["arrays"]["stds"], dtype=float)
    vectors = []
    expected_p = []
    expected_top = []
    expected_regime = []
    for regime_id in range(4):
        idxs = np.where(verify["yr_te"] == regime_id)[0]
        # Most representative sample: closest to the class centroid in
        # standardized feature space.
        z = (verify["X_te"][idxs] - means) / stds
        centroid = z.mean(axis=0)
        idx = int(idxs[np.argmin(np.linalg.norm(z - centroid, axis=1))])
        vectors.append(verify["X_te"][idx])
        expected_p.append(float(verify["p_te"][idx]))
        expected_top.append(int(verify["top_idx"][idx]))
        expected_regime.append(regime_id)

    src_path = root / "scripts" / "verify_ai_risk.c"
    rows = ",\n".join(
        "        {" + ", ".join(_fmt(v) for v in vec) + "}" for vec in vectors
    )
    src = f"""/* Auto-generated by ml/train_and_export.py -- C export smoke test. */
#include <stdio.h>

#include "telemetry_contract.h"
#include "ai_risk_model.h"

int main(void)
{{
    static const double vectors[4][AI_RISK_FEATURE_COUNT] = {{
{rows}
    }};
    static const int regime[4] = {{0, 1, 2, 3}};
    int k;

    for (k = 0; k < 4; ++k) {{
        int top = -1;
        double p = compute_risk_score(vectors[k], &top);
        printf("%d %.17g %d %s\\n", regime[k], p, top,
               top >= 0 ? ai_risk_feature_names[top] : "NONE");
    }}
    return 0;
}}
"""
    src_path.write_text(src, encoding="utf-8")

    binary = Path("/tmp/verify_ai_risk")
    cmd = [
        "gcc",
        "-std=gnu99",
        "-O2",
        "-Wall",
        "-Wextra",
        "-I",
        str(root / "qnx" / "include"),
        str(src_path),
        "-o",
        str(binary),
        "-lm",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    out = subprocess.run([str(binary)], check=True, capture_output=True, text=True).stdout

    max_err = 0.0
    for line, exp_p, exp_top in zip(out.strip().splitlines(), expected_p, expected_top):
        parts = line.split()
        got_p = float(parts[1])
        got_top = int(parts[2])
        max_err = max(max_err, abs(got_p - exp_p))
        if got_top != exp_top:
            raise AssertionError(f"top driver mismatch: C={got_top} sklearn={exp_top}")
    if max_err > 1e-9:
        raise AssertionError(f"C smoke test probability mismatch: {max_err:.3e}")

    return {"vectors": len(vectors), "max_probability_error": max_err}


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ml_dir = Path(__file__).resolve().parent
    csv_path = ml_dir / "dubai_av_telemetry.csv"
    header_path = root / "qnx" / "include" / "ai_risk_model.h"
    metrics_path = ml_dir / "metrics.json"

    if not csv_path.exists():
        raise SystemExit(
            f"dataset not found: {csv_path}\nrun ml/generate_dubai_telemetry.py first"
        )

    df = pd.read_csv(csv_path)
    result = train(df)

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()[:16]
    header_text = render_header(result, csv_sha, generated_at)
    header_path.write_text(header_text, encoding="utf-8")

    smoke = run_c_smoke_test(root, header_path, result)

    payload = {
        "generated_at_utc": generated_at,
        "dataset": {
            "path": "ml/dubai_av_telemetry.csv",
            "sha256_16": csv_sha,
            "n_samples": result["n_samples"],
            "n_features": len(FEATURES),
            "regime_counts": result["regime_counts"],
        },
        "split": {"train": result["n_train"], "test": result["n_test"]},
        "risk_model": {
            "type": "Platt-calibrated LogisticRegression (fault vs normal)",
            **result["risk"],
        },
        "root_cause_model": {
            "type": "Multinomial LogisticRegression (4-class)",
            **result["root_cause"],
        },
        "explainability": result["explainability"],
        "export": {
            "header": "qnx/include/ai_risk_model.h",
            "c_smoke_test": smoke,
        },
    }
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # ---- console report ------------------------------------------------
    r = result["risk"]
    rc = result["root_cause"]
    print("=" * 72)
    print("DesertGuard-QNX | Phase 1 training and C99 export")
    print("=" * 72)
    print(f"dataset  : {csv_path.name} ({result['n_samples']} samples, "
          f"{len(FEATURES)} features)")
    print(f"split    : train {result['n_train']} / test {result['n_test']} "
          f"(stratified by regime)")
    print()
    print("[1] Fault-vs-normal risk model (Platt-calibrated LogisticRegression)")
    print(f"    accuracy  : {r['accuracy']:.4f}")
    print(f"    precision : {r['precision']:.4f}")
    print(f"    recall    : {r['recall']:.4f}")
    print(f"    f1        : {r['f1']:.4f}")
    print(f"    roc_auc   : {r['roc_auc']:.6f}")
    print(f"    confusion : {r['confusion_matrix']}")
    print(f"    recall-first threshold {r['operating_threshold']:.3f}: "
          f"recall {r['recall_at_threshold']:.4f}, "
          f"precision {r['precision_at_threshold']:.4f}")
    print()
    print("[2] Root-cause classifier (4-class multinomial)")
    print(f"    accuracy  : {rc['accuracy']:.4f}")
    print(f"    macro f1  : {rc['macro_f1']:.4f}")
    for name, score in rc["per_class_f1"].items():
        print(f"    f1 {name:<24}: {score:.4f}")
    print(f"    confusion : {rc['confusion_matrix']}")
    print()
    print("[3] C99 export")
    print(f"    header    : {header_path.relative_to(root)}")
    print(f"    sklearn   : max |p_C - p_sklearn| = "
          f"{r['max_export_probability_error']:.3e}")
    print(f"    gcc smoke : {smoke['vectors']}/4 vectors matched "
          f"(max error {smoke['max_probability_error']:.3e})")
    print(f"    metrics   : {metrics_path.relative_to(root)}")
    print("=" * 72)


if __name__ == "__main__":
    main()
