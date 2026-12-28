"""Cost per 1,000 job ads and the headline figure, from results/metrics/timing.json (CPU only).

  python scripts/run_cost.py --units-per-hour 2.73   # L4, Colab "View resources", 2026-12-03

--units-per-hour: the compute units per hour Colab showed for the runtime used for timing.
Writes results/metrics/cost.json and results/figures/size_cost_f1.png.
"""

import argparse

from skillspan_nlp import analysis, io
from skillspan_nlp.cost import cost_per_1k_ads, sents_per_ad
from skillspan_nlp.data import load_split

# Colab's own signup page showed no pay-as-you-go price to us in Italy (2026-12-29), so this is the
# euro price, tax included, that a published article read on that page from Portugal on 2026-12-25.
# (US list price: 9.99 USD.) Prices differ by region; the ratios between methods do not depend on it.
PRICE = {"price_per_unit": 11.38 / 100, "currency": "EUR",
         "offer": "Pay As You Go, 100 compute units for 11.38 EUR (Portugal, tax included)",
         "url": "https://fastero.com/blog/colab-compute-units", "price_date": "2026-12-25",
         "accessed": "2026-12-29"}

# method in timing.json -> (display name, name in significance.json, parameters, approach)
# Parameters: fine-tuned checkpoints counted from model.safetensors; others from the Hugging Face
# safetensors metadata. The 10-shot runs also use MiniLM (22.7M) to choose the examples.
MODELS = {
    "bert": ("BERT", "BERT", 107_723_525, "fine-tuned"),
    "jobbert": ("JobBERT", "JobBERT", 107_723_525, "fine-tuned"),
    "gliner": ("GLiNER2.5", "GLiNER2.5", 193_581_591, "zero-shot small"),
    "qwen_k0": ("Qwen3-4B 0-shot", "Qwen3-4B (0-shot)", 4_022_468_096, "general LLM"),
    "qwen_k10": ("Qwen3-4B 10-shot", "Qwen3-4B (10-shot)", 4_022_468_096, "general LLM"),
    "nuextract_k10": ("NuExtract3 10-shot", "NuExtract3 (10-shot)", 4_539_265_536, "specialist LLM"),
}
CPU_METHODS = {"dictionary": "Dictionary", "crf": "CRF"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units-per-hour", type=float, required=True)
    a = ap.parse_args()

    res = io.results_dir()
    timing = io.read_json(res / "metrics" / "timing.json")
    f1 = {m: s["f1"] for m, s in io.read_json(res / "metrics" / "significance.json")["scores"].items()}
    per_ad = sents_per_ad(load_split("test"))

    out, rows = {}, []
    for method, t in timing.items():
        name, sig_name, params, approach = MODELS.get(method, (CPU_METHODS.get(method, method), None, None, "cpu"))
        entry = {**t, "display": name, "params": params, "approach": approach,
                 "strict_f1_test": f1.get(sig_name or name),
                 "seconds_per_1k_ads": 1000 * per_ad / t["sent_per_s"]}
        if approach != "cpu":  # GPU methods: rented GPU time
            entry["cost_per_1k_ads"] = cost_per_1k_ads(t["sent_per_s"], per_ad, a.units_per_hour,
                                                       PRICE["price_per_unit"])
            rows.append({"method": name, "params": params, "f1": entry["strict_f1_test"],
                         "cost": entry["cost_per_1k_ads"], "approach": approach,
                         "label": f"{name} (€{entry['cost_per_1k_ads']:.3f})",
                         "offset": (8, -14) if method == "nuextract_k10" else (7, 4)})
        out[method] = entry

    io.write_json(res / "metrics" / "cost.json", {"sents_per_ad": per_ad, "units_per_hour": a.units_per_hour,
                                                  **PRICE, "methods": out})
    refs = {"CRF (CPU)": f1["CRF"]} if "CRF" in f1 else None
    analysis.plot_size_cost_f1(rows, res / "figures" / "size_cost_f1.png", references=refs)
    for m, e in out.items():
        cost = f"{e['cost_per_1k_ads']:.3f} {PRICE['currency']}" if "cost_per_1k_ads" in e else "CPU"
        print(f"{e['display']:20s} {e['sent_per_s']:9.1f} sent/s  {e['seconds_per_1k_ads'] / 60:7.1f} min per 1k ads  "
              f"cost {cost}  F1 {e['strict_f1_test']}")


if __name__ == "__main__":
    main()
