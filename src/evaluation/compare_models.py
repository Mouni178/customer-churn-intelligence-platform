import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = PROJECT_ROOT / "artifacts" / "evaluation"

metric_files = [
    "logistic_regression_metrics.csv",
    "decision_tree_metrics.csv",
    "random_forest_metrics.csv",
    "xgboost_metrics.csv"
]

results = []

for filename in metric_files:
    file_path = RESULT_DIR / filename
    df = pd.read_csv(file_path)
    results.append(df)

comparison = pd.concat(results, ignore_index=True)

comparison = comparison.sort_values(
    by="f1_score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========\n")
print(comparison.to_string(index=False))

comparison.to_csv(
    RESULT_DIR / "model_comparison.csv",
    index=False
)

melted = comparison.melt(
    id_vars="model",
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(12, 7))

sns.barplot(
    data=melted,
    x="Metric",
    y="Score",
    hue="model"
)

plt.title("Machine Learning Model Performance Comparison")
plt.xlabel("Evaluation Metrics")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "model_performance_comparison.png",
    dpi=300
)

plt.close()

print("\nComparison CSV and chart saved successfully!")
