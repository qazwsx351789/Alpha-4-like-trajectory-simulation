"""Merge the per-task outputs of heom_array.job into one heom_N{N}.npz per N.

python merge_datasets.py ../data_crc ../data_big [--include ../data_strong]

Looks for <src>/N*/task_*/heom_N*.npz, concatenates every array along the sample axis,
and writes <dest>/heom_N{N}.npz (the format train.py reads).  --include adds existing
merged files (e.g. the cloud data_strong set) to the pool.
"""
import argparse, glob, json, os
import numpy as np

PER_SAMPLE_SCALARS = {"tlist", "tlist_rho"}     # identical in every file, kept once


def merge(files, out, slim=False):
    parts = [dict(np.load(f)) for f in files]
    keys = set(parts[0]) - ({"rho", "rho_ss"} if slim else set())
    for p in parts[1:]:
        keys &= set(p)                       # older files may lack newer keys (e.g. t_conv)
    merged = {}
    for k in sorted(keys):
        if k in PER_SAMPLE_SCALARS:
            merged[k] = parts[0][k]
        else:
            merged[k] = np.concatenate([p[k] for p in parts], 0)
    # drop exact duplicate parameter sets (same seed run twice)
    _, keep = np.unique(merged["params"], return_index=True)
    keep = np.sort(keep)
    for k in merged:
        if k not in PER_SAMPLE_SCALARS:
            merged[k] = merged[k][keep]
    np.savez_compressed(out, **merged)
    return len(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dest")
    ap.add_argument("--include", nargs="*", default=[], help="folders with already merged heom_N*.npz")
    ap.add_argument("--slim", action="store_true",
                    help="drop the full density matrices (rho, rho_ss); training only needs the RDMs, ~3x smaller")
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    found = {}
    for f in glob.glob(os.path.join(a.src, "N*", "task_*", "heom_N*.npz")):
        N = int(os.path.basename(f)[6:-4])
        found.setdefault(N, []).append(f)
    for d in a.include:
        for f in glob.glob(os.path.join(d, "heom_N*.npz")):
            N = int(os.path.basename(f)[6:-4])
            found.setdefault(N, []).append(f)
    summary = {}
    for N, files in sorted(found.items()):
        n = merge(sorted(files), os.path.join(a.dest, f"heom_N{N}.npz"), slim=a.slim)
        summary[N] = dict(files=len(files), samples=n)
        print(f"N={N}: {len(files)} files -> {n} samples")
    json.dump(summary, open(os.path.join(a.dest, "merge_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
