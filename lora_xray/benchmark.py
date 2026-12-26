"""Recompute the published statistics from anonymized per-adapter measurements."""

import csv
from importlib.resources import files
from math import isfinite
from statistics import mean, pstdev


def ranks(values):
    """One-based average ranks, including ties."""
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for index in order[i:j]:
            result[index] = (i + j + 1) / 2
        i = j
    return result


def spearman(x, y):
    from statistics import correlation

    return correlation(ranks(x), ranks(y))


def auc(scores, labels):
    """Probability that a positive outranks a negative. Ties get half credit."""
    pos = [x for x, y in zip(scores, labels, strict=True) if y]
    neg = [x for x, y in zip(scores, labels, strict=True) if not y]
    if not pos or not neg:
        raise ValueError("AUC requires both classes")
    return mean((a > b) + 0.5 * (a == b) for a in pos for b in neg)


def threshold(scores, labels):
    """Maximize Youden's J on the development set. Prefer the higher cutoff on ties."""
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("Threshold selection requires both classes")

    def objective(cut):
        # Integer scaling avoids rounding differences near tied J scores.
        return sum(
            negatives if label else -positives
            for score, label in zip(scores, labels, strict=True)
            if score >= cut
        )

    return max(sorted(set(scores), reverse=True), key=objective)


def measurements():
    groups = {"dev": [], "holdout": []}
    ids = set()
    with files("lora_xray").joinpath("measurements.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            group = groups[row.pop("split")]
            key = row.pop("id")
            numeric = {k: float(v) for k, v in row.items()}
            if key in ids or not all(map(isfinite, numeric.values())):
                raise ValueError(f"Invalid record {key}")
            ids.add(key)
            group.append(numeric)
    return groups


def prompt_proxy(rows):
    """Within-cohort z-scores reproduce the historical proxy, including rounding."""
    columns = []
    for name in ("tower_loss", "margin_drop", "clip_drop"):
        values = [r[name] for r in rows]
        mu, sd = mean(values), pstdev(values)
        columns.append([(v - mu) / sd if sd else 0.0 for v in values])
    return [round(mean(triple), 4) for triple in zip(*columns, strict=True)]


def report():
    groups = measurements()
    cut = threshold([r["low"] for r in groups["dev"]], [r["drift"] > 0.5 for r in groups["dev"]])
    result = {"dev_low_cutoff": cut}
    for name, rows in groups.items():
        drift = [r["drift"] for r in rows]
        labels = [v > 0.5 for v in drift]
        proxy = prompt_proxy(rows)
        if proxy != [r["prompt_proxy"] for r in rows]:
            raise ValueError("Composite differs from archived measurements")
        stats = {"n": len(rows), "high_drift": sum(labels)}
        for key in ("low", "total"):
            x = [r[key] for r in rows]
            stats[key] = {
                "rho_drift": round(spearman(x, drift), 4),
                "rho_prompt_proxy": round(spearman(x, proxy), 4),
                "auc_drift": round(auc(x, labels), 4),
            }
        stats["low_confusion"] = {
            "tp": sum(r["low"] >= cut and y for r, y in zip(rows, labels)),
            "tn": sum(r["low"] < cut and not y for r, y in zip(rows, labels)),
            "fp": sum(r["low"] >= cut and not y for r, y in zip(rows, labels)),
            "fn": sum(r["low"] < cut and y for r, y in zip(rows, labels)),
        }
        stats["archived_mean_seconds"] = round(mean(r["seconds"] for r in rows), 4)
        result[name] = stats
    return result
