"""Federated multi-label training on the PhysioNet/CinC 2021 sources, one client per source.

Every source is split by patient into training (70%), validation (10%) and test (20%) with a seeded split.
A source's vocabulary is the set of scored classes with at least one positive in its training part.

Label handling (--labels):
- negative: binary cross-entropy on every class; a class outside the source's vocabulary counts as negative.
- masked: binary cross-entropy only on the classes in the source's vocabulary (the vocabulary is given, as in
  FedMLP's setting).
- fedmlp: FedMLP, warm-up for --warmup rounds and pseudo-labels after it (fedskew/partial_labels.py).
- anchored: the per-source annotation model of fedskew/partial_labels.py plus the masked loss on p, the annotation
  model trained with Adam (--annot-lr) next to the shared model's SGD step and kept on its client. The source's
  validation and test scores are its observed probabilities a * p; the result also reports the diagnosis
  probabilities p (test_diagnosis).

Algorithms: fedavg, fedprox, scaffold, with the same SGD step and FedAvg aggregation as fedskew.algorithms.

Evaluation: the global model on every source's test part, scored only on the classes in that source's vocabulary,
since a class the source does not annotate has no ground truth there. Per (source, class): AUROC and AUPRC;
summaries: the mean over all scored (source, class) pairs and the mean over classes of their pooled AUROC.

--holdout SRC leaves one source out of training, and its test part is scored with the diagnosis probabilities p,
with no label of that source (holdout.raw).

scores.npz holds the diagnosis probabilities p, the source's own probabilities and the labels of every validation and
test recording, and for --holdout also the probabilities and labels of the left-out source's test recordings.

    python -m fedskew.train_pn2021 --algo fedavg --labels negative --seed 0 --out results/runs/<name>
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import algorithms, partial_labels
from .metrics import auprc, auroc
from .models import ECGResNet, device, seed_everything
from .paths import CACHE_DIR

DEFAULT_SOURCES = ("cpsc_2018", "cpsc_2018_extra", "ptb-xl", "georgia", "chapman_shaoxing", "ningbo")


def patient_split(patient, seed, fracs=(0.7, 0.1, 0.2)):
    """Training, validation and test indices with every patient in exactly one part."""
    rng = np.random.default_rng(seed)
    pats = rng.permutation(np.unique(patient))
    a = int(fracs[0] * len(pats))
    b = a + int(fracs[1] * len(pats))
    parts = (pats[:a], pats[a:b], pats[b:])
    return [np.flatnonzero(np.isin(patient, p)) for p in parts]


@torch.no_grad()
def scores(model, idx, signals, dev, bs=512):
    """Sigmoid scores of the recordings `idx`, in the order of `idx`."""
    model.eval()
    out = []
    for s in range(0, len(idx), bs):
        x = torch.from_numpy(signals[idx[s:s + bs]].astype(np.float32) / 1000.0).to(dev)
        out.append(torch.sigmoid(model(x)).cpu().numpy())
    return np.concatenate(out)


def own_scores(model, idx, signals, dev, head):
    """The source's own probabilities of the recordings `idx`: p without a head, a * p for an annotation model
    (W, b)."""
    if head is None:
        return scores(model, idx, signals, dev)
    pr = torch.from_numpy(scores(model, idx, signals, dev)).to(dev)
    return partial_labels.observed(pr, *head).cpu().numpy()


def detached(head):
    """A copy of an annotation model's parameters without gradient."""
    return tuple(v.detach().clone() for v in head)


def evaluate(model, parts, y, vocab, signals, classes, names, dev, which, heads=None):
    """heads, when given, holds each source's annotation model, and the source is scored by it."""
    per_pair, pooled_y, pooled_s = {}, {c: [] for c in classes}, {c: [] for c in classes}
    for s, (src, sp) in enumerate(parts.items()):
        idx = np.sort(sp[which])
        sc = own_scores(model, idx, signals, dev, heads[s] if heads is not None else None)
        for k, c in enumerate(classes):
            if not vocab[s, k]:
                continue
            a, p = auroc(y[idx, k], sc[:, k]), auprc(y[idx, k], sc[:, k])
            per_pair[f"{src}/{names[k]}"] = {"auroc": a, "auprc": p, "positives": int(y[idx, k].sum())}
            pooled_y[c].append(y[idx, k])
            pooled_s[c].append(sc[:, k])
    pair_auroc = [v["auroc"] for v in per_pair.values() if v["auroc"] is not None]
    pair_auprc = [v["auprc"] for v in per_pair.values() if v["auprc"] is not None]
    pooled = {}
    for k, c in enumerate(classes):
        if pooled_y[c]:
            pooled[names[k]] = auroc(np.concatenate(pooled_y[c]), np.concatenate(pooled_s[c]))
    pooled_vals = [v for v in pooled.values() if v is not None]
    return {"per_pair": per_pair, "pooled_auroc": pooled,
            "mean_pair_auroc": float(np.mean(pair_auroc)) if pair_auroc else None,
            "mean_pair_auprc": float(np.mean(pair_auprc)) if pair_auprc else None,
            "mean_class_auroc": float(np.mean(pooled_vals)) if pooled_vals else None}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=("fedavg", "fedprox", "scaffold"), required=True)
    p.add_argument("--labels", choices=("negative", "masked", "fedmlp", "anchored"), default="negative")
    p.add_argument("--annot-lr", type=float, default=1e-2, help="anchored: Adam step of the annotation models")
    p.add_argument("--holdout", default=None, help="a source left out of training and scored without its labels")
    p.add_argument("--warmup", type=int, default=20, help="fedmlp: rounds before stage 2")
    p.add_argument("--sources", default=",".join(DEFAULT_SOURCES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--local-steps", type=int, default=100)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--wd", type=float, default=1e-5)
    p.add_argument("--mu", type=float, default=0.01)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.holdout is not None and args.holdout not in args.sources.split(","):
        p.error("--holdout must be one of --sources")

    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed + 1)
    dev = device()
    meta = np.load(CACHE_DIR / "pn2021_meta.npz")
    signals = np.load(CACHE_DIR / "pn2021_signals.npy", mmap_mode="r")
    signals = np.ascontiguousarray(signals)  # the whole cache in memory, about 2 GB
    y, source, patient = meta["y"], meta["source"], meta["patient"]
    all_sources = list(meta["sources"])
    names = list(meta["classes"])
    classes = list(range(y.shape[1]))
    use = args.sources.split(",")

    parts = {src: patient_split(patient[source == all_sources.index(src)], args.seed) for src in use}
    parts = {src: [np.flatnonzero(source == all_sources.index(src))[i] for i in sp] for src, sp in parts.items()}
    held = None
    if args.holdout is not None:
        held = parts.pop(args.holdout)
        use = [s for s in use if s != args.holdout]
    vocab = np.stack([y[parts[src][0]].any(axis=0) for src in use])

    clients = [(parts[src][0], vocab[s]) for s, src in enumerate(use)]

    k = y.shape[1]
    global_model = ECGResNet(k).to(dev)
    local_model = ECGResNet(k).to(dev)
    c_global = algorithms.zeros_like_params(global_model)
    c_locals = [algorithms.zeros_like_params(global_model) for _ in clients]
    cfg = {"lr": args.lr, "wd": args.wd, "mu": args.mu}
    yt = [torch.from_numpy(y[tr]).to(dev).float() for tr, _ in clients]
    active = [torch.from_numpy(voc).to(dev) for _, voc in clients]
    tags = [torch.full((len(tr), k), -1, dtype=torch.int8, device=dev) for tr, _ in clients]
    log_odds = []
    for t in yt:
        pi = t.mean(0).clamp(partial_labels.EPS, 1 - partial_labels.EPS)
        log_odds.append((pi / (1 - pi)).log())
    heads = [partial_labels.annotation_init(k, dev) for _ in clients] if args.labels == "anchored" else None
    head_opts = [torch.optim.Adam(h, lr=args.annot_lr) for h in heads] if heads else None

    args.out.mkdir(parents=True, exist_ok=True)
    history, best, best_state, best_round, best_heads = [], -1.0, None, 0, None
    t0 = time.time()
    for rnd in range(1, args.rounds + 1):
        states, weights, dcs = [], [], []
        stage2 = args.labels == "fedmlp" and rnd > args.warmup
        if stage2:
            fp = [partial_labels.features_and_probs(global_model, tr, signals, dev) for tr, _ in clients]
            protos = partial_labels.aggregate_prototypes(
                [partial_labels.local_prototypes(f, yt[i], clients[i][1]) for i, (f, _) in enumerate(fp)])
            degree = partial_labels.aggregate_degree(
                [partial_labels.learning_degree(pr, clients[i][1]) for i, (_, pr) in enumerate(fp)],
                [len(tr) for tr, _ in clients])
            for i, (f, _) in enumerate(fp):
                t = tags[i].cpu().numpy()
                partial_labels.tag_missing(t, f, clients[i][1], protos, degree)
                tags[i] = torch.from_numpy(t).to(dev)
            del fp
        for i, (tr, voc) in enumerate(clients):
            local_model.load_state_dict(global_model.state_dict())
            g_params = [q.detach().clone() for q in global_model.parameters()]
            opt = torch.optim.SGD(local_model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
            mask = torch.from_numpy(voc if args.labels == "masked" else np.ones(k, bool)).to(dev).float()
            local_model.train()
            for _ in range(args.local_steps):
                pos = np.sort(rng.choice(len(tr), size=min(args.bs, len(tr)), replace=False))
                b = tr[pos]
                xb = torch.from_numpy(signals[b].astype(np.float32) / 1000.0).to(dev)
                yb = torch.from_numpy(y[b]).to(dev).float()
                logits = local_model(xb)
                if args.labels == "fedmlp":
                    teacher = None
                    if stage2:
                        with torch.no_grad():
                            global_model.eval()
                            teacher = torch.sigmoid(global_model(xb))
                    loss = partial_labels.fedmlp_loss(logits, yb, active[i], log_odds[i],
                                                      tags[i][torch.from_numpy(pos).to(dev)], teacher, stage2)
                elif args.labels == "anchored":
                    loss = partial_labels.anchored_loss(logits, yb, *heads[i], active[i])
                else:
                    bce = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
                    loss = (bce * mask).sum() / (mask.sum() * len(b))
                if args.algo == "fedprox":
                    loss = loss + 0.5 * cfg["mu"] * sum(((q - g) ** 2).sum()
                                                        for q, g in zip(local_model.parameters(), g_params))
                opt.zero_grad()
                if heads:
                    head_opts[i].zero_grad()
                loss.backward()
                if args.algo == "scaffold":
                    for q, c, ci in zip(local_model.parameters(), c_global, c_locals[i]):
                        q.grad += c - ci
                opt.step()
                if heads:
                    head_opts[i].step()
            if args.algo == "scaffold":
                new_c = [ci - c + (g - q.detach()) / (args.local_steps * cfg["lr"])
                         for q, g, c, ci in zip(local_model.parameters(), g_params, c_global, c_locals[i])]
                dcs.append([a - b_ for a, b_ in zip(new_c, c_locals[i])])
                c_locals[i] = new_c
            states.append({n: t.detach().clone() for n, t in local_model.state_dict().items()})
            weights.append(len(tr))
        algorithms.aggregate(global_model, states, weights)
        if dcs:
            c_global = [c + sum(d[j] for d in dcs) / len(clients) for j, c in enumerate(c_global)]
        if rnd % args.eval_every == 0 or rnd == args.rounds:
            val = evaluate(global_model, parts, y, vocab, signals, classes, names, dev, 1, heads)
            history.append({"round": rnd, "val_mean_pair_auroc": val["mean_pair_auroc"],
                            "seconds": time.time() - t0})
            print(json.dumps(history[-1]), flush=True)
            if val["mean_pair_auroc"] is not None and val["mean_pair_auroc"] > best:
                best, best_round = val["mean_pair_auroc"], rnd
                best_state = {n: t.detach().clone() for n, t in global_model.state_dict().items()}
                best_heads = [detached(h) for h in heads] if heads else None

    global_model.load_state_dict(best_state)
    test = evaluate(global_model, parts, y, vocab, signals, classes, names, dev, 2, best_heads)
    test_diagnosis = evaluate(global_model, parts, y, vocab, signals, classes, names, dev, 2) if heads else None
    saved = {"classes": np.array(names), "sources": np.array(use)}
    for s, src in enumerate(use):
        for part, which in (("val", 1), ("test", 2)):
            idx = np.sort(parts[src][which])
            saved[f"{src}/{part}/idx"], saved[f"{src}/{part}/y"] = idx, y[idx]
            saved[f"{src}/{part}/p"] = scores(global_model, idx, signals, dev)
            if heads:
                saved[f"{src}/{part}/own"] = own_scores(global_model, idx, signals, dev, best_heads[s])
    holdout = None
    if held is not None:
        hvoc = y[held[0]].any(axis=0)[None]
        idx = np.sort(held[2])
        saved["held/test/idx"], saved["held/test/y"] = idx, y[idx]
        saved["held/test/p"] = scores(global_model, idx, signals, dev)
        holdout = {"source": args.holdout,
                   "raw": evaluate(global_model, {args.holdout: held}, y, hvoc, signals, classes, names, dev, 2)}
    np.savez_compressed(args.out / "scores.npz", **saved)
    result = {"args": {a: (str(v) if isinstance(v, Path) else v) for a, v in vars(args).items()},
              "sources": use, "classes": names, "vocabulary": vocab.astype(int).tolist(),
              "best_round": best_round, "test": test, "history": history,
              "test_diagnosis": test_diagnosis, "holdout": holdout,
              "annotation_models": [{"W": h[0].cpu().numpy().round(3).tolist(),
                                     "b": h[1].cpu().numpy().round(3).tolist()} for h in best_heads]
              if best_heads else None,
              "fedmlp_tags": [{"tagged_0": int((t == 0).sum()), "tagged_1": int((t == 1).sum())} for t in tags]
              if args.labels == "fedmlp" else None,
              "seconds": time.time() - t0, "device": str(dev)}
    (args.out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({"test_mean_pair_auroc": test["mean_pair_auroc"], "test_mean_pair_auprc": test["mean_pair_auprc"],
                      "seconds": result["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
