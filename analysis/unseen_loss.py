"""How much a hospital loses when it is left out of training (RQ1): the diagnosis AUPRC of each source in training and
left out, without any of its labels, for every arm, mean over seeds 0 to 2 on the pairs scored in both. From the
committed results/runs/pn_*_a40_*/result.json files; no training and no GPU. Run from the project folder:

    python3 code/analysis/unseen_loss.py

It prints the table and writes it to results/unseen_loss.txt.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs"
HELD_SEEDS = (0, 1, 2)
SOURCES = ["cpsc_2018", "cpsc_2018_extra", "ptb-xl", "georgia", "chapman_shaoxing", "ningbo"]
ARMS = ["fedavg_anchored", "fedavg_masked", "fedavg_negative", "fedavg_fedmlp", "fedprox_anchored", "fedprox_masked",
        "scaffold_anchored", "scaffold_masked"]
out = []


def say(text=""):
    print(text)
    out.append(text)


def load(name):
    return json.loads((RUNS / name / "result.json").read_text())


def main():
    held_seeds = {(a, k): [load(f"pn_{a}_ho-{s}_r200_a40_s{k}")["holdout"] for s in SOURCES]
                  for a in ARMS for k in HELD_SEEDS}
    say("Diagnosis AUPRC of a source in training and left out without its labels, mean over seeds 0 to 2, on the pairs")
    say("scored in both")
    for a in ARMS:
        say(f"   {a}")
        rows, means = [], []
        for i, s in enumerate(SOURCES):
            m3, ks = [], None
            for k in HELD_SEEDS:
                run = load(f"pn_{a}_r200_a40_s{k}")
                ins = (run["test_diagnosis"] or run["test"])["per_pair"]
                h = held_seeds[a, k][i]["raw"]["per_pair"]
                ks = [q for q, v in h.items() if v["auprc"] is not None and ins.get(q, {}).get("auprc") is not None]
                m3.append([np.mean([ins[q]["auprc"] for q in ks]), np.mean([h[q]["auprc"] for q in ks])])
                if k == 0:
                    for q in ks:
                        c = q.split("/")[1]
                        other = sum(v["positives"] for r, v in ins.items()
                                    if r.endswith("/" + c) and not r.startswith(s + "/"))
                        rows.append((other, ins[q]["auprc"] - h[q]["auprc"]))
            m = np.mean(m3, axis=0)
            means.append(m)
            say(f"     {s:17s} pairs {len(ks):2d}  in training {m[0]:.3f}  held out {m[1]:.3f}  "
                f"loss {m[0] - m[1]:+.3f}")
        mm = np.mean(means, axis=0)
        say(f"     mean              in training {mm[0]:.3f}  held out {mm[1]:.3f}  loss {mm[0] - mm[1]:+.3f}")
        if a == "fedavg_anchored":
            n, loss = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
            for name, mk in [("< 100", n < 100), ("100 to 499", (n >= 100) & (n < 500)), (">= 500", n >= 500)]:
                say(f"     seed 0, test positives at the other sources {name:10s} pairs {mk.sum():2d}  mean loss "
                    f"{loss[mk].mean():.3f}  share of the whole loss {loss[mk].sum() / loss.sum():.2f}")
    (ROOT / "results" / "unseen_loss.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
