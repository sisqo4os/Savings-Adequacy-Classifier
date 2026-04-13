#!/usr/bin/env python3
# =========================================================
# Model  110: Savings Adequacy Classifier
# Domain : Finance & Crypto
# File   : savings_adequacy_classifier.onnx
# Output : savings_adequacy_score
# =========================================================
# Assesses whether an individual's savings rate and retirement preparation are adequate.
#
# Input features (shape [1, 5]):
#   [0] savings_rate_inv               — 1 - savings_pct_income / 20
#   [1] emergency_fund_inv             — 1 - months_of_expenses_saved / 6
#   [2] debt_to_income                 — Monthly debt payments / income
#   [3] retirement_gap                 — Years to retirement / 40
#   [4] investment_diversification_inv — 1 - diversification_score
#
# Score < 0.5 → ADEQUATE ✅
# Score ≥ 0.5 → INADEQUATE ⚠️
#
# Run : py run_savings_adequacy_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "savings_adequacy_classifier.onnx")

print(f"\nLoading savings_adequacy_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "INADEQUATE ⚠️" if score >= 0.5 else "ADEQUATE ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Savings Adequacy Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Disciplined saver", "values": [0.1, 0.0, 0.1, 0.5, 0.1], "expected": "ADEQUATE"},
    {"label": "Under-saver high debt", "values": [0.9, 0.9, 0.8, 0.2, 0.8], "expected": "INADEQUATE"},
    {"label": "Middle saver", "values": [0.5, 0.5, 0.4, 0.4, 0.5], "expected": "INADEQUATE"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: savings_rate_inv, emergency_fund_inv, debt_to_income, retirement_gap, investment_diversification_inv\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
