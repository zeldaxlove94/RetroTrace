"""Recompute scalar summaries from frozen counts; never run models or modify results."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [100 * (center - half), 100 * (center + half)]


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n)


def main():
    source = json.loads((ROOT / "results/frozen_aggregate_results.json").read_text(encoding="utf-8"))
    report = {"source": "frozen counts only; no new experiment", "fixed500": {}}
    cohort = source["fixed500"]
    for key, value in cohort.items():
        if key == "targets":
            continue
        report["fixed500"][key] = {"coverage_percent": 100 * value["successes"] / cohort["targets"],
                                  "wilson_95_percent": wilson(value["successes"], cohort["targets"]),
                                  "requests": value["requests"]}
    report["unadjusted_search_p"] = {k: exact_mcnemar(*v) for k, v in source["paired_search_discordances"].items()}
    raw = {k: exact_mcnemar(*v) for k, v in source["paired_component_discordances"].items()}
    ordered = sorted(raw, key=raw.get)
    adjusted, running = {}, 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * raw[key]))
        adjusted[key] = running
    report["component_raw_p"] = raw
    report["component_holm_p"] = adjusted
    assert math.isclose(raw["dual_vs_product"], 0.150675, rel_tol=1e-5)
    assert math.isclose(adjusted["dual_vs_edit"], 5.334e-28, rel_tol=1e-3)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
