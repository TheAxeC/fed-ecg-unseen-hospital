"""Do sources use the same diagnosis code for different rhythms? RR irregularity of recordings by source and label.

No model and no training: it reads a random sample of at most 300 recordings per group from the PhysioNet 2021 cache,
detects R peaks in lead II and reports the mean absolute RR difference over the mean RR interval. AF has no fixed
atrioventricular conduction ratio and gives irregular RR intervals; sinus rhythm gives regular ones; flutter lies
between them. Run from the project folder:

    python3 code/analysis/label_meaning.py

It writes results/label_meaning.txt.
"""
import os
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("FLPART_CACHE", Path.home() / "data" / "fed-ecg-unseen-hospital-cache"))
FS, LEAD, SAMPLE, IRREGULAR = 100, 1, 300, 0.12


def rr_irregularity(x):
    b, a = butter(2, [5 / (FS / 2), 20 / (FS / 2)], "band")
    e = np.convolve(filtfilt(b, a, x) ** 2, np.ones(12) / 12, "same")
    peaks, _ = find_peaks(e, distance=25, height=0.25 * np.percentile(e, 98))
    if len(peaks) < 5:
        return None
    rr = np.diff(peaks) / FS
    return np.abs(np.diff(rr)).mean() / rr.mean(), 60 / np.median(rr)


def main():
    meta = np.load(CACHE / "pn2021_meta.npz")
    sig = np.load(CACHE / "pn2021_signals.npy", mmap_mode="r")
    assert sig.shape[1] == 12, sig.shape
    y, source = meta["y"].astype(bool), meta["source"]
    sources, col = list(meta["sources"]), {c: i for i, c in enumerate(meta["classes"])}
    rng, out = np.random.default_rng(0), []
    groups = [("ningbo", "AFL", None), ("chapman_shaoxing", "AFL", "AF"), ("georgia", "AFL", "AF"),
              ("ptb-xl", "AFL", "AF"), ("chapman_shaoxing", "AF", "AFL"), ("georgia", "AF", "AFL"),
              ("ptb-xl", "AF", "AFL"), ("cpsc_2018", "AF", None), ("ningbo", "NSR", "AFL"),
              ("chapman_shaoxing", "NSR", "AFL")]
    for s, has, without in groups:
        k = (source == sources.index(s)) & y[:, col[has]]
        if without is not None:
            k &= ~y[:, col[without]]
        ix = np.flatnonzero(k)
        ix = np.sort(rng.choice(ix, min(SAMPLE, len(ix)), replace=False))
        f = np.array([v for v in (rr_irregularity(np.asarray(sig[i, LEAD], float)) for i in ix) if v is not None])
        out.append(f"{s:17s} {has:4s} sampled {len(ix):3d} of {k.sum():5d}, scored {len(f):3d}: median irregularity "
                   f"{np.median(f[:, 0]):.3f}, share above {IRREGULAR} {(f[:, 0] > IRREGULAR).mean():.2f}, "
                   f"median rate {np.median(f[:, 1]):.0f}")
        print(out[-1], flush=True)
    (ROOT / "results" / "label_meaning.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
