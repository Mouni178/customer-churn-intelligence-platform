import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULT_DIR = PROJECT_ROOT / "artifacts" / "evaluation"

logistic = pd.read_csv(
    RESULT_DIR / "logistic_regression_metrics.csv"
)

decision_tree = pd.read_csv(
    RESULT_DIR / "decision_tree_metrics.csv"
)

comparison = pd.concat(
    [logistic, decision_tree],
    ignore_index=True
)

print("\n========== MODEL COMPARISON ==========")

print(comparison.to_string(index=False))

comparison.to_csv(
    RESULT_DIR / "model_comparison.csv",
    index=False
)

print("\nComparison saved successfully!")