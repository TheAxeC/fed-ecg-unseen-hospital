"""PhysioNet/CinC Challenge 2021 training set to a 12-lead cache with one row per recording and its source.

Each recording is converted to microvolts, resampled to 100 Hz and cut or zero-padded to its first 10 s. Labels
are the challenge's 26 scored classes: the 30 scored SNOMED-CT codes with the four equivalence pairs of the
challenge's `weights.csv` merged (CLBBB with LBBB, CRBBB with RBBB, PAC with SVPB, PVC with VPB). The cache keeps
the source of every recording, so the sources can be used as natural clients, and a patient id where one is
known: PTB-XL recordings carry the patient id of the PTB-XL 1.0.1 table (fetched by fetch_data.sh); every other recording is its own patient id, since the
challenge headers carry none.

    python -m fedskew.physionet2021     # writes $FLPART_CACHE (default ~/data/fed-ecg-unseen-hospital-cache)/pn2021_{signals.npy,meta.npz}
"""
import csv
import json
from pathlib import Path

import numpy as np

from .paths import CACHE_DIR, PN2021_DIR

FS_OUT = 100
SECONDS = 10
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
SOURCES = ("cpsc_2018", "cpsc_2018_extra", "st_petersburg_incart", "ptb", "ptb-xl",
           "georgia", "chapman_shaoxing", "ningbo")


def scored_classes(eval_dir=None):
    """The 26 scored classes as tuples of SNOMED-CT codes, in the column order of `weights.csv`."""
    eval_dir = eval_dir or PN2021_DIR / "evaluation-2021"
    with open(eval_dir / "weights.csv") as f:
        header = next(csv.reader(f))[1:]
    return [tuple(col.split("|")) for col in header]


def class_names(classes, eval_dir=None):
    """Abbreviations of the classes, equivalent codes joined by '|', from `dx_mapping_scored.csv`."""
    eval_dir = eval_dir or PN2021_DIR / "evaluation-2021"
    with open(eval_dir / "dx_mapping_scored.csv") as f:
        abbrev = {r["SNOMEDCTCode"]: r["Abbreviation"] for r in csv.DictReader(f)}
    return ["|".join(abbrev[c] for c in group) for group in classes]


def label_vector(dx_codes, classes):
    """Multi-hot vector over the scored classes for a recording's list of SNOMED-CT codes."""
    codes = set(dx_codes)
    return np.array([any(c in codes for c in group) for group in classes], dtype=bool)


def read_header(path):
    """Fields of a challenge .hea file: signal file, sampling rate, length, lead names, gains, Dx codes, age and
    sex. The signal file is taken from the header's signal lines, since it does not always share the header's name
    (ningbo/g13/S23074.hea points to JS23074.mat)."""
    lines = Path(path).read_text().strip().splitlines()
    name, n_leads, fs, n_samples = lines[0].split()[:4]
    leads, gains, files = [], [], set()
    for line in lines[1:1 + int(n_leads)]:
        parts = line.split()
        files.add(parts[0])
        gains.append(float(parts[2].split("/")[0].split("(")[0]))
        leads.append(parts[-1])
    if len(files) != 1:
        raise ValueError(f"{path}: the leads point to {len(files)} signal files")
    meta = {"record": name, "data_file": files.pop(), "fs": float(fs), "n_samples": int(n_samples), "leads": leads, "gains": gains,
            "dx": [], "age": np.nan, "sex": ""}
    for line in lines[1 + int(n_leads):]:
        key, _, value = line.lstrip("#").strip().partition(":")
        value = value.strip()
        if key == "Dx":
            meta["dx"] = [v.strip() for v in value.split(",") if v.strip()]
        elif key == "Age":
            try:
                meta["age"] = float(value)
            except ValueError:
                pass
        elif key == "Sex":
            meta["sex"] = value
    return meta


def load_signal(hea_path, meta):
    """The recording in microvolts, leads in LEADS order, resampled to FS_OUT and fixed to SECONDS seconds."""
    from fractions import Fraction

    from scipy.io import loadmat
    from scipy.signal import resample_poly

    val = loadmat(str(Path(hea_path).parent / meta["data_file"]))["val"].astype(np.float32)
    order = [meta["leads"].index(lead) for lead in LEADS]
    x = val[order] / np.array(meta["gains"], dtype=np.float32)[order, None] * 1000.0
    ratio = Fraction(FS_OUT, int(round(meta["fs"])))
    x = resample_poly(x, ratio.numerator, ratio.denominator, axis=1)
    n = FS_OUT * SECONDS
    out = np.zeros((len(LEADS), n), dtype=np.float32)
    keep = min(n, x.shape[1])
    out[:, :keep] = x[:, :keep]
    return out, keep


def ptbxl_patients(pn_dir=PN2021_DIR):
    """PTB-XL ecg_id to patient_id from the PTB-XL 1.0.1 table, the version the challenge's PTB-XL part was taken
    from; challenge record HR00001 is ecg_id 1."""
    path = pn_dir / "ptbxl-1.0.1" / "ptbxl_database.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: PTB-XL patient ids are needed to keep a PTB-XL patient's "
                                "recordings together (run bash code/fetch_data.sh challenge2021)")
    with open(path) as f:
        return {int(r["ecg_id"]): int(float(r["patient_id"])) for r in csv.DictReader(f)}


def build_cache(pn_dir=PN2021_DIR, out_dir=CACHE_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = scored_classes(pn_dir / "evaluation-2021")
    headers = sorted((pn_dir / "training").glob("*/*/*.hea"))
    src_of = {h: h.parts[-3] for h in headers}
    unknown = sorted(set(src_of.values()) - set(SOURCES))
    if unknown:
        raise ValueError(f"unexpected source folders {unknown}")
    ptbxl = ptbxl_patients(pn_dir)

    n = FS_OUT * SECONDS
    signals = np.lib.format.open_memmap(out_dir / "pn2021_signals.npy", mode="w+", dtype=np.int16,
                                        shape=(len(headers), len(LEADS), n))
    y = np.zeros((len(headers), len(classes)), dtype=bool)
    source = np.zeros(len(headers), dtype=np.int8)
    patient = np.zeros(len(headers), dtype=np.int64)
    valid_len = np.zeros(len(headers), dtype=np.int16)
    age = np.full(len(headers), np.nan, dtype=np.float32)
    sex = np.zeros(len(headers), dtype=np.int8)  # 0 unknown, 1 female, 2 male
    record, all_dx = [], []
    for i, h in enumerate(headers):
        meta = read_header(h)
        x, keep = load_signal(h, meta)
        signals[i] = np.clip(np.round(x), -32768, 32767).astype(np.int16)
        valid_len[i] = keep
        y[i] = label_vector(meta["dx"], classes)
        source[i] = SOURCES.index(src_of[h])
        if src_of[h] == "ptb-xl":
            patient[i] = 10_000_000 + ptbxl[int(meta["record"][2:])]
        else:
            patient[i] = 20_000_000 + i
        age[i] = meta["age"]
        sex[i] = {"female": 1, "male": 2}.get(meta["sex"].lower(), 0)
        record.append(meta["record"])
        all_dx.append(",".join(meta["dx"]))
        if i % 5000 == 0:
            print(f"{i}/{len(headers)}", flush=True)
    signals.flush()
    names = class_names(classes, pn_dir / "evaluation-2021")
    np.savez(out_dir / "pn2021_meta.npz", y=y, source=source, patient=patient, valid_len=valid_len, age=age,
             sex=sex, record=np.array(record), dx=np.array(all_dx), classes=np.array(names),
             sources=np.array(SOURCES), fs=FS_OUT)
    return summarize(y, source, patient, names)


def summarize(y, source, patient, names):
    """Recordings, patients and positive counts per class for every source."""
    summary = {"classes": names, "per_source": {}}
    for s, name in enumerate(SOURCES):
        m = source == s
        summary["per_source"][name] = {
            "recordings": int(m.sum()),
            "patients": int(len(np.unique(patient[m]))),
            "positives": {c: int(y[m, k].sum()) for k, c in enumerate(names)},
            "classes_used": int((y[m].sum(axis=0) > 0).sum()),
        }
    return summary


if __name__ == "__main__":
    from .paths import RESULTS_DIR

    summary = build_cache()
    (RESULTS_DIR / "data").mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "data" / "pn2021_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: (v["recordings"], v["patients"], v["classes_used"])
                      for k, v in summary["per_source"].items()}, indent=1))
