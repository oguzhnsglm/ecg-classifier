import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io, signal
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

try:
    import wfdb  # opsiyonel
    WFDB_AVAILABLE = True
except ImportError:  # wfdb yoksa fallback mat okuma kullan?lacak
    WFDB_AVAILABLE = False

ROOT_DIR = Path("a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0/a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0").resolve()
PROCESSED_DIR = ROOT_DIR / "processed"
PROCESSED_DIR.mkdir(exist_ok=True)

LABEL_MAPPING = {0: "Normal", 1: "Arrhythmias", 2: "Conduction_Blocks"}

BASE_CONFIG = {
    "target_seconds": 10,
    "target_fs": 500,  # dataset 500 Hz; farkl?ysa resample edilir
    "crop_mode": "start",  # start | center
    "bandpass": (0.5, 40.0),
    "notch": 50.0,  # None yaparak kapat?labilir
    "normalization": "zscore",  # zscore | robust | none
    "drop_unknown": False,  # True olursa e?le?meyen label'lar at?l?r
    "max_records": None,  # None -> t?m kay?tlar; ?rnek/dene i?in say? verilebilir
    "resample": True,
    "memmap_chunk": 256,
    "out_dir": None,  # None -> PROCESSED_DIR; ascii/short yol vermek i?in override et
}


def load_condition_table(csv_path: Path):
    df = pd.read_csv(csv_path)
    rename_map = {"Acronym Name": "acronym", "Full Name": "full_name", "Snomed_CT": "snomed"}
    df = df.rename(columns=rename_map)
    for col in ("acronym", "full_name"):
        if col not in df:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    df["snomed"] = pd.to_numeric(df.get("snomed"), errors="coerce").astype("Int64")
    df = df.dropna(subset=["snomed"]).copy()
    df["snomed"] = df["snomed"].astype(int)
    df["search_text"] = (df["acronym"].str.lower() + " " + df["full_name"].str.lower())
    lookup = df.set_index("snomed")["acronym"].to_dict()
    return df, lookup


def build_code_sets(condition_df: pd.DataFrame):
    block_keywords = [
        "avb",
        "atrioventricular block",
        "bundle branch block",
        "lbbb",
        "rbbb",
        "irbbb",
        "fascicular block",
        "hemiblock",
        "intraventricular conduction delay",
        "ivcd",
    ]
    arr_keywords = [
        "afib",
        "afl",
        "atrial fibrillation",
        "atrial flutter",
        "svt",
        "supraventricular tachycardia",
        "vt",
        "ventricular tachycardia",
        "vf",
        "ventricular fibrillation",
        "premature",
        "pac",
        "pvc",
        "vpb",
        "bradycardia",
        "tachycardia",
        "sinus bradycardia",
        "sinus tachycardia",
    ]

    def flag(row, keywords):
        text = row["search_text"]
        return any(kw in text for kw in keywords)

    df = condition_df.copy()
    df["is_block"] = df.apply(lambda r: flag(r, block_keywords), axis=1)
    df["is_arrhythmia"] = df.apply(lambda r: flag(r, arr_keywords), axis=1)

    block_set = set(df.loc[df["is_block"], "snomed"].tolist())
    arr_set = set(df.loc[df["is_arrhythmia"], "snomed"].tolist())

    report = {
        "block_count": len(block_set),
        "arrhythmia_count": len(arr_set),
        "block_examples": df.loc[df["is_block"], ["snomed", "acronym"]].head(10).to_dict("records"),
        "arrhythmia_examples": df.loc[df["is_arrhythmia"], ["snomed", "acronym"]].head(10).to_dict("records"),
    }
    return arr_set, block_set, report


def assign_upper_label(dx_codes, arr_set, block_set, drop_unknown=False):
    codes = set(dx_codes)
    if codes & block_set:
        return 2, None
    if codes & arr_set:
        return 1, None
    if codes:
        return (0 if not drop_unknown else None), (None if not drop_unknown else "unknown_category")
    return (0 if not drop_unknown else None), (None if not drop_unknown else "no_dx")



def find_records(root: Path):
    wfdb_root = root / "WFDBRecords"
    return sorted([p.with_suffix("") for p in wfdb_root.rglob("*.hea")])


def parse_header(hea_path: Path):
    dx_codes = []
    lead_names = []
    fs = None
    n_leads = None
    n_samples = None
    dx_pattern = re.compile(r"#\s*Dx\s*:\s*(.*)", re.IGNORECASE)

    with hea_path.open() as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            if idx == 0:
                parts = line.split()
                if len(parts) >= 2:
                    n_leads = int(parts[1])
                if len(parts) >= 3:
                    try:
                        fs = float(parts[2])
                    except ValueError:
                        fs = None
                if len(parts) >= 4:
                    try:
                        n_samples = int(parts[3])
                    except ValueError:
                        n_samples = None
                continue
            if line.startswith("#"):
                m = dx_pattern.search(line)
                if m:
                    dx_part = m.group(1)
                    dx_codes = [int(tok) for tok in re.split(r"[,\s]+", dx_part) if tok.strip().isdigit()]
                continue
            parts = line.split()
            if parts:
                lead_names.append(parts[-1])

    return {
        "dx_codes": dx_codes,
        "fs": fs,
        "n_leads": n_leads,
        "n_samples": n_samples,
        "lead_names": lead_names,
    }


def read_signal(record_base: Path, header_meta: dict):
    fs = header_meta.get("fs")
    mat_path = record_base.with_suffix(".mat")

    if WFDB_AVAILABLE:
        try:
            out = wfdb.rdsamp(str(record_base))
            if isinstance(out, tuple):  # wfdb >=4 returns (signals, fields)
                sig, fields = out
                if fs is None:
                    fs = fields.get("fs")
            else:  # older wfdb objects
                rec = out
                sig = rec.p_signals if rec.p_signals is not None else rec.d_signals
                if fs is None:
                    fs = getattr(rec, "fs", fs)
            return np.asarray(sig, dtype=np.float32), fs
        except Exception as exc:  # pylint: disable=broad-except
            print(f"[WARN] wfdb okuyamad? {record_base.name}: {exc}")

    try:
        mat = io.loadmat(mat_path)
        key = "val"
        if key not in mat:
            candidates = [k for k in mat.keys() if not k.startswith("__")]
            key = candidates[0]
        sig = np.asarray(mat[key])
        if sig.ndim == 2 and sig.shape[0] == header_meta.get("n_leads"):
            sig = sig.T
        sig = np.asarray(sig, dtype=np.float32)
        return sig, fs
    except Exception as exc:  # pylint: disable=broad-except
        raise RuntimeError(f"{mat_path.name} okunamad?: {exc}")


def standardize_length(sig: np.ndarray, fs: float, target_seconds: float, mode: str = "start"):
    target_len = int(target_seconds * fs)
    if sig.shape[0] > target_len:
        if mode == "center":
            start = (sig.shape[0] - target_len) // 2
        else:
            start = 0
        sig = sig[start : start + target_len]
    elif sig.shape[0] < target_len:
        pad = target_len - sig.shape[0]
        sig = np.pad(sig, ((0, pad), (0, 0)), mode="constant")
    return sig


def preprocess_signal(sig: np.ndarray, fs: float, config: dict):
    sig = np.asarray(sig, dtype=np.float32)
    bandpass = config.get("bandpass")
    if bandpass:
        low, high = bandpass
        nyq = 0.5 * fs
        b, a = signal.butter(4, [low / nyq, high / nyq], btype="band")
        sig = signal.filtfilt(b, a, sig, axis=0)

    notch_freq = config.get("notch")
    if notch_freq:
        q = 30.0
        b, a = signal.iirnotch(notch_freq / (0.5 * fs), q)
        sig = signal.filtfilt(b, a, sig, axis=0)

    norm = config.get("normalization", "zscore")
    if norm == "zscore":
        mean = sig.mean(axis=0, keepdims=True)
        std = sig.std(axis=0, keepdims=True) + 1e-6
        sig = (sig - mean) / std
    elif norm == "robust":
        median = np.median(sig, axis=0, keepdims=True)
        iqr = (np.percentile(sig, 75, axis=0, keepdims=True) - np.percentile(sig, 25, axis=0, keepdims=True)) + 1e-6
        sig = (sig - median) / iqr
    return sig.astype(np.float32)



def shrink_memmap(path: Path, new_shape):
    new_shape = tuple(new_shape)
    src = np.lib.format.open_memmap(path, mode="r")
    tmp = path.with_suffix(".tmp.npy")
    dst = np.lib.format.open_memmap(tmp, mode="w+", dtype=src.dtype, shape=new_shape)
    chunk = 64
    for start in range(0, new_shape[0], chunk):
        end = min(new_shape[0], start + chunk)
        dst[start:end] = src[start:end]
    dst.flush()
    Path(path).unlink()
    tmp.rename(path)


def build_dataset(root_dir: Path, config: dict):
    out_dir = Path(config.get("out_dir") or PROCESSED_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    condition_df, condition_lookup = load_condition_table(root_dir / "ConditionNames_SNOMED-CT.csv")
    arr_set, block_set, pattern_report = build_code_sets(condition_df)

    records = find_records(root_dir)
    if config.get("max_records"):
        records = records[: config["max_records"]]

    meta_rows = []
    valid_records = []

    for base in tqdm(records, desc="Header tarama"):
        header = parse_header(base.with_suffix(".hea"))
        label, drop_reason = assign_upper_label(
            header["dx_codes"], arr_set, block_set, drop_unknown=config.get("drop_unknown", False)
        )
        if header.get("n_leads") not in (None, 12):
            drop_reason = drop_reason or "non_12_leads"

        dx_acronyms = [condition_lookup.get(code, "") for code in header["dx_codes"]]
        row = {
            "record_id": base.name,
            "path": str(base),
            "Fs": header.get("fs"),
            "T_raw": header.get("n_samples"),
            "Dx_codes": header["dx_codes"],
            "Dx_acronyms": dx_acronyms,
            "label": label,
            "upper_label": LABEL_MAPPING.get(label) if label is not None else None,
            "drop_reason": drop_reason,
        }
        meta_rows.append(row)
        if drop_reason:
            continue
        valid_records.append((base, header, label, len(meta_rows) - 1))

    if not valid_records:
        raise ValueError("Ge?erli kay?t bulunamad?")

    target_fs = config.get("target_fs") or valid_records[0][1].get("fs")
    target_len = int(config["target_seconds"] * target_fs)

    X_path = out_dir / "X.npy"
    y_path = out_dir / "y.npy"
    mm_X = np.lib.format.open_memmap(X_path, mode="w+", dtype=np.float32, shape=(len(valid_records), target_len, 12))
    mm_y = np.lib.format.open_memmap(y_path, mode="w+", dtype=np.int64, shape=(len(valid_records),))

    write_idx = 0
    for base, header, label, row_idx in tqdm(valid_records, desc="Sinyal y?kleme"):
        try:
            sig, fs_sig = read_signal(base, header)
            if sig is None or sig.ndim != 2:
                raise RuntimeError("sinyal okunamad?")
            if sig.shape[1] != 12 and sig.shape[0] == 12:
                sig = sig.T
            if sig.shape[1] != 12:
                raise RuntimeError(f"unexpected lead count {sig.shape}")

            fs_sig = fs_sig or header.get("fs") or target_fs
            if config.get("resample", True) and fs_sig != target_fs:
                target_samples = int(round(sig.shape[0] * target_fs / fs_sig))
                sig = signal.resample(sig, target_samples, axis=0)
                fs_sig = target_fs

            sig = standardize_length(sig, fs_sig, config["target_seconds"], mode=config.get("crop_mode", "start"))
            sig = preprocess_signal(sig, fs_sig, config)

            mm_X[write_idx] = sig.astype(np.float32)
            mm_y[write_idx] = int(label)
            meta_rows[row_idx].update({"T_aligned": sig.shape[0], "fs_used": fs_sig, "drop_reason": None})
            meta_rows[row_idx]["label"] = int(label)
            meta_rows[row_idx]["upper_label"] = LABEL_MAPPING.get(int(label))
            write_idx += 1
        except Exception as exc:  # pylint: disable=broad-except
            meta_rows[row_idx]["drop_reason"] = f"read_error: {exc}"

    mm_X.flush(); mm_y.flush()
    del mm_X, mm_y

    # shrink if baz? kay?tlar runtime'da d??t?yse
    if write_idx < len(valid_records):
        shrink_memmap(X_path, (write_idx, target_len, 12))
        shrink_memmap(y_path, (write_idx,))

    records_df = pd.DataFrame(meta_rows)
    records_df["Dx_codes_str"] = records_df["Dx_codes"].apply(lambda xs: ",".join(map(str, xs)))
    records_df["Dx_acronyms_str"] = records_df["Dx_acronyms"].apply(lambda xs: ",".join(map(str, xs)))
    records_df.to_csv(out_dir / "records.csv", index=False)

    with open(out_dir / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(LABEL_MAPPING, f, indent=2)
    with open(out_dir / "preprocessing_config.json", "w", encoding="utf-8") as f:
        json.dump({**config, "target_len": target_len, "target_fs": target_fs}, f, indent=2)

    kept_df = records_df[records_df["drop_reason"].isna()].reset_index(drop=True)
    stats = {
        "total": len(records_df),
        "kept": len(kept_df),
        "dropped": len(records_df) - len(kept_df),
        "class_counts": kept_df["label"].value_counts().to_dict(),
    }
    return X_path, y_path, records_df, kept_df, pattern_report, stats


def make_splits(y: np.ndarray, out_dir: Path, seed: int = 42, val_ratio: float = 0.2):
    idx = np.arange(len(y))
    train_idx, val_idx = train_test_split(idx, test_size=val_ratio, random_state=seed, stratify=y)
    np.save(out_dir / "train_idx.npy", train_idx)
    np.save(out_dir / "val_idx.npy", val_idx)
    return train_idx, val_idx


if __name__ == "__main__":
    run_config = {
        **BASE_CONFIG,
        "max_records": 200,
        "drop_unknown": False,
        "out_dir": "D:/ecg_processed_sample",
    }
    print(f"WFDB available? {WFDB_AVAILABLE}")
    X_path, y_path, records_df, kept_df, pattern_report, stats = build_dataset(ROOT_DIR, run_config)

    out_dir_path = Path(run_config.get("out_dir") or PROCESSED_DIR)
    y = np.load(y_path)
    train_idx, val_idx = make_splits(y, out_dir_path, seed=42, val_ratio=0.2)

    class_counts = kept_df["label"].value_counts().reindex([0, 1, 2], fill_value=0)
    print("=== Summary ===")
    print(f"Total records: {stats['total']}, kept: {stats['kept']}, dropped: {stats['dropped']}")
    print(f"X shape: {np.load(X_path, mmap_mode='r').shape}")
    print("Class distribution (0=Normal,1=Arrhythmias,2=Conduction_Blocks):")
    print(class_counts)
    print("Pattern log:", pattern_report)
    print("Sample rows:")
    try:
        display(kept_df.head())
    except NameError:
        print(kept_df.head())
