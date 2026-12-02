"""Draw the learning curve from results/metrics/learning_curve.json (no GPU needed).

  python scripts/plot_curve.py
"""

from skillspan_nlp import analysis, io

if __name__ == "__main__":
    res = io.results_dir()
    rows = io.read_json(res / "metrics" / "learning_curve.json")
    # LLM reference lines are added once the LLM results exist
    analysis.plot_learning_curve(rows, {}, res / "figures" / "learning_curve.png")
    print(analysis.learning_curve_table(rows).round(3).to_string(index=False))
