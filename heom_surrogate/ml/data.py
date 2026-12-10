"""Load the HEOM npz files into per-sample tensors for the surrogate models.

Per sample:
  glob  (G,)      global parameters (cavity, bath, drive, N)
  site  (N, S)    per-emitter parameters + initial Bloch vector
  pair  (N, N, P) J_ij, Gamma_ij (analytic couplings)
  rdm1  (T, N, 2, 2), rdm2 (T, N, N, 4, 4), ncav (T,), corr (T, N)   targets
"""
import json
import numpy as np
import torch



def featurize(p):
    N = p["N"]
    G = np.asarray(p["Gamma"]); J = np.asarray(p["J"])
    g0 = float(G[0, 0])
    b = p["bath"]
    rwa = float(p.get("frame", "lab") == "rwa")
    ref = 0.0 if rwa else 1.0          # frequencies -> detunings in both frames
    glob = np.array([
        p["w_c"] - ref, np.log(p["kappa"]), p["T"], p["cz"], p["cx"], np.log(b["lam"]), b["gamma"],
        p["Omega"] * 20, p["w_d"] - 1.0, float(p["Omega"] > 0), np.log(g0), N / 4.0, rwa,
    ], np.float32)
    site = np.concatenate([
        np.asarray(p["w"])[:, None] - ref,
        np.asarray(p["gamma_phi"])[:, None] * 50,
        np.asarray(p["g"])[:, None] * 10,
        np.asarray(p["bloch0"]),
    ], 1).astype(np.float32)
    eye = np.eye(N)
    pair = np.stack([J * 30, G * 30, G / g0, eye], -1).astype(np.float32)
    return glob, site, pair


def load(N, root="/mnt/project-files/heom_surrogate/data"):
    z = np.load(f"{root}/heom_N{N}.npz")
    d = {k: z[k] for k in ["params", "rdm1", "rdm2", "ncav", "corr", "tlist"]}   # decompress once
    if "has_ss" in z.files:
        d.update({k: z[k] for k in ["has_ss", "rdm1_ss", "rdm2_ss", "ncav_ss", "corr_ss"]})
        if "t_conv" in z.files:          # t_conv < 0: steady-state propagation did not converge -> not used
            d["has_ss"] = d["has_ss"] & (z["t_conv"] >= 0)
    out = []
    for k in range(len(d["params"])):
        p = json.loads(str(d["params"][k]))
        glob, site, pair = featurize(p)
        out.append(dict(
            N=N, glob=torch.tensor(glob), site=torch.tensor(site), pair=torch.tensor(pair),
            rdm1=torch.tensor(d["rdm1"][k]).to(torch.complex64),
            rdm2=torch.tensor(d["rdm2"][k]).to(torch.complex64),
            ncav=torch.tensor(d["ncav"][k]).float(),
            corr=torch.tensor(d["corr"][k]).to(torch.complex64),
        ))
        out[-1]["ss"] = None
        if "has_ss" in d and d["has_ss"][k]:
            # steady state stored with a time axis of length 1, so the same loss/eval code applies
            out[-1]["ss"] = dict(
                rdm1=torch.tensor(d["rdm1_ss"][k][None]).to(torch.complex64),
                rdm2=torch.tensor(d["rdm2_ss"][k][None]).to(torch.complex64),
                ncav=torch.tensor(np.atleast_1d(d["ncav_ss"][k])).float(),
                corr=torch.tensor(d["corr_ss"][k][None]).to(torch.complex64),
            )
    return out, torch.tensor(d["tlist"]).float()


def collate(samples):
    """All samples in a batch must have the same N."""
    keys = ["glob", "site", "pair", "rdm1", "rdm2", "ncav", "corr"]
    return {k: torch.stack([s[k] for s in samples]) for k in keys}


def collate_ss(samples):
    """Batch of steady states: inputs as usual, targets = steady state (time axis of length 1)."""
    b = {k: torch.stack([s[k] for s in samples]) for k in ["glob", "site", "pair"]}
    b.update({k: torch.stack([s["ss"][k] for s in samples]) for k in ["rdm1", "rdm2", "ncav", "corr"]})
    b["rdm1_t100"] = torch.stack([s["rdm1"][-1:] for s in samples])
    b["rdm2_t100"] = torch.stack([s["rdm2"][-1:] for s in samples])
    return b


def split(samples, frac_val=0.1, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(samples))
    nv = int(len(samples) * frac_val)
    return [samples[i] for i in idx[nv:]], [samples[i] for i in idx[:nv]]


def permute_batch(b, perm):
    """Relabel the sites of a collated batch (site-permutation data augmentation)."""
    o = dict(b)
    o["site"] = b["site"][:, perm]
    o["pair"] = b["pair"][:, perm][:, :, perm]
    o["rdm1"] = b["rdm1"][:, :, perm]
    o["rdm2"] = b["rdm2"][:, :, perm][:, :, :, perm]
    o["corr"] = b["corr"][:, :, perm]
    for k in ["rdm1_t100"]:
        if k in b: o[k] = b[k][:, :, perm]
    if "rdm2_t100" in b: o["rdm2_t100"] = b["rdm2_t100"][:, :, perm][:, :, :, perm]
    return o
