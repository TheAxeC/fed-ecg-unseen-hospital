"""Label handling for sources that annotate different subsets of the diagnoses.

fedmlp: FedMLP (Sun et al., MICCAI 2024, arXiv 2406.18995), with the client's annotated classes taken as the
classes with at least one positive in its training part. Stage 1 (warm-up): binary cross-entropy on the annotated
classes only, with the multi-label logit adjustment of their Eq. 3 (the logit shifted by log(pi_1 / pi_0), the local
positive rate). Stage 2: for every class the client does not annotate, recordings are tagged permanently as 0 or 1
by Z = cos(P0_c, F) - cos(P1_c, F) against the averaged negative and positive prototypes of the clients that do
annotate the class (Eqs. 5 to 9), with the self-adaptive ratios tau_0 = d_c * T0 and tau_1 = d_c * T1 (Eq. 10); the
tagged entries join the adjusted cross-entropy, and the untagged ones get a mean squared error to the global model's
probabilities (Sec. 2.4). Differences from the paper: no data augmentation (theirs is image augmentation), and the
prototypes and learning degrees come from the received global model at the start of each round instead of from the
local model after its training.

anchored: each source has its own annotation model, kept on the client and never aggregated. A recording is
observed positive for class c with probability a_sc(q) * p_c(x), where p is the shared model's diagnosis
probability and a_sc(q) = sigmoid(sum over j != c of W_cj q_j + b_c) is the source's probability of writing c down,
a function of the shared model's probabilities q of the other classes (detached). A source that annotates c only
when nothing else is present gets negative weights W_cj; a source that never annotates c drives b_c down. The
annotation loss is the binary cross-entropy of y against a * p over every class. The anchored loss adds the masked
binary cross-entropy of y against p over the classes the source annotates (those with a positive in its training
part, known on the client only), so p stays a calibrated diagnosis where the source's labels are trusted and the
annotation model explains only how the source writes labels down.
"""
import numpy as np
import torch
import torch.nn.functional as F

EPS = 1e-6
FEDMLP_L, FEDMLP_R = 0.3, 0.7
FEDMLP_T0, FEDMLP_T1 = 0.005, 0.01


@torch.no_grad()
def features_and_probs(model, idx, signals, dev, bs=512):
    """Penultimate features and sigmoid probabilities of the recordings idx, in the order of idx."""
    model.eval()
    features, probs = [], []
    for s in range(0, len(idx), bs):
        x = torch.from_numpy(signals[idx[s:s + bs]].astype(np.float32) / 1000.0).to(dev)
        f = model.features(x)
        features.append(f)
        probs.append(torch.sigmoid(model.head(f)))
    return torch.cat(features), torch.cat(probs)


def local_prototypes(feat, y, active):
    """Negative and positive mean feature per annotated class; None for a class without such samples."""
    out = {}
    for c in np.flatnonzero(active):
        pos = y[:, c] > 0
        if pos.any() and (~pos).any():
            out[int(c)] = (feat[~pos].mean(0), feat[pos].mean(0))
    return out


def learning_degree(prob, active):
    """Share of the client's samples whose probability is below L or above R, per annotated class (Eq. 10)."""
    confident = ((prob < FEDMLP_L) | (prob > FEDMLP_R)).float().mean(0)
    return {int(c): float(confident[c]) for c in np.flatnonzero(active)}


def aggregate_prototypes(client_protos):
    """Unweighted mean over the clients that annotate each class (Eq. 6)."""
    out = {}
    for c in set().union(*[p.keys() for p in client_protos]):
        held = [p[c] for p in client_protos if c in p]
        out[c] = (sum(h[0] for h in held) / len(held), sum(h[1] for h in held) / len(held))
    return out


def aggregate_degree(client_degrees, sizes):
    """Data-size weighted mean over the clients that annotate each class (Eq. 10)."""
    out = {}
    for c in set().union(*[d.keys() for d in client_degrees]):
        w = [(sizes[i], d[c]) for i, d in enumerate(client_degrees) if c in d]
        out[c] = sum(a * b for a, b in w) / sum(a for a, _ in w)
    return out


def tag_missing(tags, feat, active, protos, degree):
    """Tag more of the untagged entries of every class the client does not annotate (Eqs. 7 to 9). tags is an
    (n, k) int8 array with -1 for untagged; changed in place."""
    for c in np.flatnonzero(~active):
        c = int(c)
        if c not in protos:
            continue
        free = np.flatnonzero(tags[:, c] < 0)
        if len(free) == 0:
            continue
        p0, p1 = protos[c]
        f = feat[free]
        z = (F.cosine_similarity(f, p0[None], dim=1) - F.cosine_similarity(f, p1[None], dim=1)).cpu().numpy()
        d = degree.get(c, 0.0)
        for sign, ratio, value in ((1, d * FEDMLP_T0, 0), (-1, d * FEDMLP_T1, 1)):
            side = np.flatnonzero(sign * z > 0) if sign < 0 else np.flatnonzero(z >= 0)
            n = int(round(ratio * len(side)))
            if n > 0:
                top = side[np.argsort(-sign * z[side], kind="mergesort")[:n]]
                tags[free[top], c] = value
    return tags


def fedmlp_loss(logits, y, active, log_odds, tags, teacher_prob, stage2):
    """Weighted-partial-class loss on the annotated (and, in stage 2, pseudo-tagged) entries, plus in stage 2 the
    mean squared error to the teacher on the untagged missing entries; both divided by the number of classes."""
    n, k = y.shape
    act = active[None].expand(n, k)
    target = y.clone()
    hard = act.clone()
    if stage2:
        tagged = (tags >= 0) & ~act
        hard = hard | tagged
        target = torch.where(tagged, tags.clamp_min(0).float(), target)
    adjusted = logits + torch.where(act, log_odds[None].expand(n, k), torch.zeros_like(logits))
    bce = F.binary_cross_entropy_with_logits(adjusted, target, reduction="none")
    loss = (bce * hard).sum() / (n * k)
    if stage2:
        soft = ~hard
        loss = loss + (((torch.sigmoid(logits) - teacher_prob) ** 2) * soft).sum() / (n * k)
    return loss


ANNOT_BIAS0 = 3.0  # initial b_c: a starts near 0.95, close to absent-as-negative


def annotation_init(k, dev):
    """Weights and bias of a fresh annotation model, as leaf tensors that take gradients."""
    W = torch.zeros(k, k, device=dev, requires_grad=True)
    b = torch.full((k,), ANNOT_BIAS0, device=dev, requires_grad=True)
    return W, b


def annotation_rate(prob, W, b):
    """a_c = sigmoid(sum over j != c of W_cj q_j + b_c), with q the detached probabilities."""
    off = 1 - torch.eye(W.shape[0], device=W.device)
    return torch.sigmoid(prob.detach() @ (W * off).T + b)


def annotation_loss(logits, y, W, b):
    """Binary cross-entropy of y against a(q) * p over every entry."""
    p = torch.sigmoid(logits)
    q = (annotation_rate(p, W, b) * p).clamp(EPS, 1 - EPS)
    return -(y * q.log() + (1 - y) * (1 - q).log()).mean()


def anchored_loss(logits, y, W, b, active):
    """Masked binary cross-entropy of y against p on the annotated classes plus the annotation loss."""
    mask = active.float()[None].expand_as(y)
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    masked = (bce * mask).sum() / mask.sum().clamp_min(1.0)
    return masked + annotation_loss(logits, y, W, b)


def observed(prob, W, b):
    """Probability that the source writes each class down, a(q) * p, from fixed diagnosis probabilities."""
    with torch.no_grad():
        return annotation_rate(prob, W, b) * prob
