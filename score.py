"""Score frozen embeddings of active_matter.

Usage: python score.py [--test] team.npz ...

The .npz holds, in the same sample order within each split:
    X_train, X_val, X_test         embeddings, N x d, d <= 1024
    y_train, y_val, y_test         raw labels, N x 2 (alpha, zeta)
    ids_train, ids_val, ids_test   N strings "file:object:t0", from the loader's ds.index
    num_frames                     an integer

One row per sample of the codebase's loader, for all samples of all splits
(12,950 / 1,776 / 1,924 with 4 frames; fewer with more frames).
Prints val MSE, or test MSE with --test (final numbers only), followed by a
receipt line per file to include with your submission.
"""

import argparse
import hashlib
import os
import zipfile
from pathlib import Path

import h5py
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

SPLITS = ("train", "val", "test")
FOLDERS = {"train": "train", "val": "valid", "test": "test"}  # folder names in The Well
MAX_DIM = 1024
PENALTIES = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)  # weight decay of the linear layer
NEIGHBOURS = (5, 10, 20, 50)


def reference(data_dir, num_frames, cache={}):
    """For each split, the expected ids and their labels (alpha, zeta), read from the dataset."""
    if num_frames not in cache:
        ref = {}
        for s in SPLITS:
            labels = {}
            folder = Path(data_dir) / "data" / FOLDERS[s]
            for path in sorted([*folder.rglob("*.h5"), *folder.rglob("*.hdf5")]):  # as the codebase's loader
                with h5py.File(path, "r") as f:
                    field = f["t0_fields"][next(iter(f["t0_fields"]))]
                    n_objects, n_steps = field.shape[:2]
                    label = (float(f["scalars"]["alpha"][()]), float(f["scalars"]["zeta"][()]))
                for o in range(n_objects):
                    for t in range(n_steps - 2 * num_frames + 1):
                        labels[f"{path.name}:{o}:{t}"] = label
            if not labels:
                raise ValueError(f"no {FOLDERS[s]} windows of {num_frames} frames found under {data_dir} "
                             f"(set THE_WELL_DATA_DIR, or pass --data)")
            ref[s] = labels
        cache[num_frames] = ref
    return cache[num_frames]


def check_ids(s, ids, expected):
    seen = set(ids)
    if len(seen) != len(ids):
        raise ValueError(f"ids_{s} has {len(ids) - len(seen)} duplicate samples")
    missing, extra = expected.keys() - seen, seen - expected.keys()
    if missing or extra:
        example = f", e.g. missing {min(missing)}" if missing else f", e.g. unexpected {min(extra)}"
        raise ValueError(f"ids_{s} has {len(ids)} samples, expected all {len(expected)} windows: "
                         f"{len(missing)} missing, {len(extra)} unexpected{example}")


def load(path, data_dir):
    if not Path(path).is_file():
        raise ValueError("file not found")
    if not zipfile.is_zipfile(path):
        raise ValueError("not an .npz file")
    data = np.load(path)
    num_frames = data["num_frames"]
    if num_frames.shape != () or num_frames.dtype.kind not in "iu" or num_frames < 1:
        raise ValueError(f"num_frames must be one positive integer, got {num_frames!r}")
    num_frames = int(num_frames)
    ref = reference(data_dir, num_frames)
    X, y = {}, {}
    for s in SPLITS:
        X[s] = data[f"X_{s}"]  # converted to float64 only after the shape checks
        given = data[f"y_{s}"].astype(np.float64)
        try:
            ids = data[f"ids_{s}"]
        except ValueError:  # saved with dtype object, which needs pickle
            ids = np.empty(0, dtype=object)
        if ids.dtype.kind == "S":  # byte strings, e.g. from h5py
            ids = ids.astype(str)
        if ids.dtype.kind != "U":
            raise ValueError(f"ids_{s} must be an array of strings (np.array of str), got dtype {ids.dtype}")
        ids = ids.tolist()

        if X[s].ndim != 2:
            raise ValueError(f"X_{s} has shape {X[s].shape}, expected N x d")
        if X[s].shape[1] > MAX_DIM:
            raise ValueError(f"{X[s].shape[1]} dimensions, at most {MAX_DIM} allowed")
        if X[s].shape[1] != X["train"].shape[1]:
            raise ValueError(f"X_{s} has shape {X[s].shape}, expected N x {X['train'].shape[1]}")
        X[s] = X[s].astype(np.float64)
        if not np.isfinite(X[s]).all():
            raise ValueError(f"X_{s} contains NaN or inf")
        if len(ids) != len(X[s]) or given.shape != (len(X[s]), 2):
            raise ValueError(f"X_{s}, y_{s} and ids_{s} have shapes {X[s].shape}, {given.shape} and "
                             f"({len(ids)},), expected N x d, N x 2 and (N,)")
        check_ids(s, ids, ref[s])

        y[s] = np.array([ref[s][i] for i in ids])
        wrong = ~np.isclose(given, y[s], rtol=1e-4, atol=1e-4).all(axis=1)
        if wrong.any():
            i = int(np.argmax(wrong))
            raise ValueError(f"y_{s} differs from the dataset's labels in {wrong.sum()} rows, e.g. row {i} "
                             f"({ids[i]}) is {given[i].tolist()}, expected {y[s][i].tolist()} as alpha, zeta: "
                             f"are X, y and ids in the same order?")
    return X, y, num_frames


def standardize(arrays):
    scaler = StandardScaler().fit(arrays["train"])
    return {s: scaler.transform(arrays[s]) for s in SPLITS}


def mse(model, X, y):
    """MSE of each parameter, alpha and zeta."""
    return ((model.predict(X) - y) ** 2).mean(axis=0)


def probe(make_model, settings, X, y, split):
    """Fit one model per setting on train, keep the best on val, score it on `split`."""
    models = {v: make_model(v).fit(X["train"], y["train"]) for v in settings}
    best = min(settings, key=lambda v: mse(models[v], X["val"], y["val"]).mean())
    return best, mse(models[best], X[split], y[split])


def score(path, data_dir, split="val"):
    X, y, num_frames = load(path, data_dir)
    X, y = standardize(X), standardize(y)
    linear = probe(lambda p: Ridge(alpha=p), PENALTIES, X, y, split)
    knn = probe(lambda k: KNeighborsRegressor(n_neighbors=k), NEIGHBOURS, X, y, split)
    return (num_frames, X["train"].shape[1]), linear, knn


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--test", action="store_true", help="print the test MSE (final numbers only)")
    ap.add_argument("--data", default=None, help="active_matter folder (default: $THE_WELL_DATA_DIR/active_matter)")
    args = ap.parse_args()
    data_dir = args.data or Path(os.environ.get("THE_WELL_DATA_DIR", ".")) / "active_matter"
    split = "test" if args.test else "val"

    print(f"MSE on {split}")
    print(f"{'file':<24} {'F':>2} {'linear α':>9} {'linear ζ':>9} {'linear':>7} {'λ':>6}"
          f" {'kNN α':>7} {'kNN ζ':>7} {'kNN':>7} {'k':>3}")
    receipts = []
    for path in args.paths:
        try:
            (frames, d), (penalty, lin), (k, knn) = score(path, data_dir, split)
        except Exception as error:  # report every file, never stop the batch
            message = str(error) if isinstance(error, ValueError) else f"{type(error).__name__}: {error}"
            print(f"{path:<24} invalid: {message}")
            continue
        print(f"{path:<24} {frames:2d} {lin[0]:9.4f} {lin[1]:9.4f} {lin.mean():7.4f} {penalty:6g}"
              f" {knn[0]:7.4f} {knn[1]:7.4f} {knn.mean():7.4f} {k:3d}")
        receipts.append(f"receipt {Path(path).name}  file {fingerprint(path)}  score.py {fingerprint(__file__)}"
                        f"  F {frames}  d {d}  linear {lin.mean():.4f}  kNN {knn.mean():.4f}")
    if args.test:
        print("", *receipts, sep="\n")


if __name__ == "__main__":
    main()
