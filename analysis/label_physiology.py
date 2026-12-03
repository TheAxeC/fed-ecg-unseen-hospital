"""Do sources write the same measured ECG under different labels? Heart rate, rhythm and axis against the labels.

No model and no training. A random sample of at most 3000 recordings per source (the PhysioNet 2021 cache) is measured:
heart rate and RR irregularity from lead II, and the frontal QRS axis from the net QRS area of leads I and aVF in the
median beat. Each table gives, per source, how the recordings in one measured band are labelled. A band that two
sources label differently is a difference in what the label means, or in whether it is written. Run from the
project folder:

    python3 code/analysis/label_physiology.py

It writes results/label_physiology.txt.
"""
import os
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("FLPART_CACHE", Path.home() / "data" / "fed-ecg-unseen-hospital-cache"))
FS, SAMPLE = 100, 3000
SOURCES = ["cpsc_2018", "cpsc_2018_extra", "ptb-xl", "georgia", "chapman_shaoxing", "ningbo"]
B, A = butter(2, [5 / (FS / 2), 20 / (FS / 2)], "band")


def measure(x):
    """Rate (beats per minute), RR irregularity and frontal axis (degrees) of one 12-lead recording, or None."""
    e = np.convolve(filtfilt(B, A, x[1]) ** 2, np.ones(12) / 12, "same")
    pk, _ = find_peaks(e, distance=25, height=0.25 * np.percentile(e, 98))
    if len(pk) < 5:
        return None
    rr = np.diff(pk) / FS
    pk = pk[(pk > 15) & (pk < x.shape[1] - 15)]
    if len(pk) < 3:
        return None
    net = []
    for lead in (0, 5):
        beat = np.median([x[lead, p - 15:p + 15] for p in pk], axis=0)
        net.append((beat[8:22] - np.median(np.r_[beat[:4], beat[-4:]])).sum())
    return 60 / np.median(rr), np.abs(np.diff(rr)).mean() / rr.mean(), np.degrees(np.arctan2(net[1], net[0]))


def main():
    meta = np.load(CACHE / "pn2021_meta.npz")
    sig = np.load(CACHE / "pn2021_signals.npy", mmap_mode="r")
    y, source = meta["y"].astype(bool), meta["source"]
    names, all_sources = list(meta["classes"]), list(meta["sources"])
    col = {c: i for i, c in enumerate(names)}
    rng, out, data = np.random.default_rng(0), [], {}
    for s in SOURCES:
        ix = np.flatnonzero(source == all_sources.index(s))
        ix = np.sort(rng.choice(ix, min(SAMPLE, len(ix)), replace=False))
        m = [(i, measure(np.asarray(sig[i], float))) for i in ix]
        m = [(i, v) for i, v in m if v is not None]
        data[s] = (np.array([v for _, v in m]), y[[i for i, _ in m]])
    bands = [
        ("regular, rate below 50", lambda f: (f[:, 0] < 50) & (f[:, 1] < 0.06), ["SB", "Brady", "NSR", "SA"]),
        ("regular, rate 50 to 59", lambda f: (f[:, 0] >= 50) & (f[:, 0] < 60) & (f[:, 1] < 0.06), ["SB", "Brady", "NSR", "SA"]),
        ("regular, rate 60 to 99", lambda f: (f[:, 0] >= 60) & (f[:, 0] < 100) & (f[:, 1] < 0.06), ["NSR", "SA", "SB", "AFL"]),
        ("regular, rate 100 or more", lambda f: (f[:, 0] >= 100) & (f[:, 1] < 0.06), ["STach", "NSR", "AFL"]),
        ("mildly irregular 0.06 to 0.12, rate 50 to 99", lambda f: (f[:, 0] >= 50) & (f[:, 0] < 100) & (f[:, 1] >= 0.06) & (f[:, 1] < 0.12), ["SA", "NSR", "SB", "AF"]),
        ("very irregular, above 0.20", lambda f: f[:, 1] > 0.20, ["AF", "AFL", "PAC|SVPB", "PVC|VPB", "SA"]),
        ("axis below -30", lambda f: (f[:, 2] < -30) & (f[:, 2] > -90), ["LAD", "LAnFB"]),
        ("axis above 100", lambda f: f[:, 2] > 100, ["RAD"]),
    ]
    for name, rule, labels in bands:
        out.append(name)
        for s in SOURCES:
            f, lab = data[s]
            k = rule(f)
            if k.sum() < 20:
                out.append(f"   {s:17s} {k.sum():4d} recordings, too few")
                continue
            out.append(f"   {s:17s} {k.sum():4d} recordings  " + "  ".join(f"{c} {lab[k, col[c]].mean():.2f}" for c in labels))
    print("\n".join(out))
    (ROOT / "results" / "label_physiology.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
