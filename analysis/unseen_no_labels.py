"""Anchored against the baselines at a left-out hospital without any label from it (A), and whether a hospital
that joins helps the others (B). From the committed result.json files; intervals by bootstrap over the classes. Section
A takes seeds 0 to 2 of every arm, with FedAvg, FedProx and SCAFFOLD as the base algorithm. Its first blocks are seed
by seed, its last block averages each (hospital, class) pair over the seeds that score it. Section B is seed 0.

    python3 code/analysis/unseen_no_labels.py > results/unseen_no_labels.txt
"""
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parents[2] / "results" / "runs"
SOURCES = ["cpsc_2018", "cpsc_2018_extra", "ptb-xl", "georgia", "chapman_shaoxing", "ningbo"]
ARMS = ["fedavg_anchored", "fedavg_masked", "fedavg_negative", "fedavg_fedmlp", "fedprox_anchored", "fedprox_masked",
        "scaffold_anchored", "scaffold_masked"]
COMPARISONS = [("fedavg_anchored", "fedavg_masked"), ("fedavg_anchored", "fedavg_negative"),
               ("fedavg_anchored", "fedavg_fedmlp"), ("fedprox_anchored", "fedprox_masked"),
               ("scaffold_anchored", "scaffold_masked")]
SEEDS = [0, 1, 2]
GROUPS = ["all", "one or two other hospitals hold >=80%", "one", "rest", "rare<500 elsewhere"]
rng = np.random.default_rng(0)


def load(name, seed):
    return json.loads((RUNS / f"pn_{name}_r200_a40_s{seed}" / "result.json").read_text())


def diagnosis(run):
    return (run["test_diagnosis"] or run["test"])["per_pair"]


def boot(rows):
    """95% interval of the mean of (class, value) rows, resampling classes."""
    classes = sorted({c for c, _ in rows})
    by_class = {c: [v for cc, v in rows if cc == c] for c in classes}
    means = [np.mean(np.concatenate([by_class[c] for c in rng.choice(classes, len(classes))])) for _ in range(4000)]
    return np.percentile(means, [2.5, 97.5])


def positives_elsewhere(seed, left_out, cls):
    """Test positives of the class at each other hospital that writes it down, largest first."""
    per_pair = diagnosis(full["fedavg_masked", seed])
    return sorted((v["positives"] for k, v in per_pair.items() if k.split("/")[1] == cls and
                   k.split("/")[0] != left_out), reverse=True)


def differences(anchored, base, key, seed):
    """{(hospital, class): (anchored minus base, groups the pair belongs to)} for one seed."""
    out = {}
    for s in SOURCES:
        x = held[anchored, s, seed]["holdout"]["raw"]["per_pair"]
        y = held[base, s, seed]["holdout"]["raw"]["per_pair"]
        for k in x:
            if k not in y or x[k][key] is None or y[k][key] is None:
                continue
            c = k.split("/")[1]
            o = positives_elsewhere(seed, s, c)
            if sum(o) == 0:
                continue
            groups = {"all"}
            if o[0] / sum(o) >= .8:
                groups.add("one")
            groups.add(GROUPS[1] if sum(o[:2]) / sum(o) >= .8 else "rest")
            if sum(o) < 500:
                groups.add("rare<500 elsewhere")
            out[s, c] = (x[k][key] - y[k][key], groups)
    return out


def report(diff):
    hospitals = [np.mean([d for (h, _), (d, _) in diff.items() if h == s]) for s in SOURCES]
    print("   per hospital", np.round(hospitals, 3), "better at", sum(h > 0 for h in hospitals), "of 6")
    for g in GROUPS:
        rows = [(c, d) for (_, c), (d, groups) in diff.items() if g in groups]
        print("   %-40s n %3d mean %+.4f [%+.3f,%+.3f] up %d" % (g, len(rows), np.mean([v for _, v in rows]),
                                                              *boot(rows), sum(v > 0 for _, v in rows)))


full = {(a, k): load(a, k) for a in ARMS for k in (0, 1, 2)}
held = {(a, s, k): load(f"{a}_ho-{s}", k) for a in ARMS for s in SOURCES for k in (0, 1, 2)}

print("A. left-out hospital, no labels: anchored minus baseline")
for key in ("auprc", "auroc"):
    for anchored, base in COMPARISONS:
        per_seed = {seed: differences(anchored, base, key, seed) for seed in SEEDS}
        for seed, diff in per_seed.items():
            print(key, anchored, "minus", base, "seed", seed)
            report(diff)
        if len(per_seed) > 1:
            pooled = {}
            for pair in sorted(set().union(*per_seed.values())):
                have = [d[pair] for d in per_seed.values() if pair in d]
                pooled[pair] = (np.mean([v for v, _ in have]), have[0][1])
            print(key, anchored, "minus", base, "mean of seeds", *per_seed,
                  "(groups of the first seed that scores the pair)")
            report(pooled)

print("B. participation: hospital t score with s in minus s out (diagnosis and observed AUPRC), seed 0")
for view in ("diag", "obs"):
    gain = {}
    for a in ARMS:
        rows, mat = [], np.full((6, 6), np.nan)
        for i, s in enumerate(SOURCES):
            f, h = ((diagnosis(full[a, 0]), diagnosis(held[a, s, 0])) if view == "diag" else
                    (full[a, 0]["test"]["per_pair"], held[a, s, 0]["test"]["per_pair"]))
            for j, t in enumerate(SOURCES):
                if t == s:
                    continue
                v = [(k, f[k]["auprc"] - h[k]["auprc"]) for k in h if k.startswith(t + "/") and k in f and
                     f[k]["auprc"] is not None and h[k]["auprc"] is not None]
                mat[i, j] = np.mean([x for _, x in v])
                rows += [(k.split("/")[1], x) for k, x in v]
                gain.update({(a, s, k): x for k, x in v})
        print(view, a, "mean %+.4f [%+.4f,%+.4f] n %d" % (np.mean([x for _, x in rows]), *boot(rows), len(rows)),
              "hospital joins that help others", int((np.nanmean(mat, 1) > 0).sum()), "of 6",
              np.round(np.nanmean(mat, 1), 4))
    for an, b in COMPARISONS:
        r = [(k.split("/")[1], gain[an, s, k] - gain[b, s, k]) for (a, s, k) in gain
             if a == an and (b, s, k) in gain]
        print("  ", an, "minus", b, "%+.4f [%+.4f,%+.4f]" % (np.mean([v for _, v in r]), *boot(r)))
