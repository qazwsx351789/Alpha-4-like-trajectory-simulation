"""
Batch generation of a small HEOM dataset.

python make_dataset.py N n_samples out_dir [--steady-frac F] [--seed S] [--workers W]

Parameter sampling (model units, emitter frequency ~ 1):
  emitters   w_i ~ U(0.9, 1.1)
  geometry   random positions in a cube of side 0.5 (wavelengths), k = 2*pi;
             scalar-dipole stand-in for the analytic field-mediated couplings
             Gamma_ij = gamma0 * sin(k r)/(k r),  J_ij = -(gamma0/2) * cos(k r)/(k r)
             (Gamma is positive semi-definite by construction; replace with the
             full dyadic Green's function when Liang's formulas are plugged in)
             gamma0 ~ logU(0.005, 0.05)
  dephasing  gamma_phi_i ~ U(0, 0.02)
  cavity     n_cav = 2, w_c ~ U(0.9, 1.1), g_i ~ U(0, 0.1), kappa ~ logU(0.01, 0.2), RWA (Tavis-Cummings)
  phonons    Drude-Lorentz, lam ~ logU(0.005, 0.1), gamma ~ U(0.2, 1.0), T ~ U(0.15, 1.0),
             cz ~ U(0, 1), cx ~ U(0, 0.5), HEOM depth 3, Pade terminator on.
             Pade terms chosen from T (convergence-tested to ~1e-3 in rho):
             Nk = 1 (T >= 0.4), 2 (0.25 <= T < 0.4), 3 (T < 0.25)
  drive      30% of samples: Omega ~ U(0, 0.05), w_d ~ U(0.9, 1.1) (lab frame, time dependent)
  initial    random product state: each site a Bloch vector with random direction and
             length ~ U(0.5, 1); cavity in vacuum
  time       t = 0..100, 201 points (RDMs / cavity observables at every point,
             full rho stored every 4th point to keep files small)
Quality flag: ok_phys = (min eigenvalue of rho(t) > -1e-3 for all stored t).
Steady states only for undriven samples, for a fraction --steady-frac of them.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, json, time, argparse, warnings
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from heom_datagen import SystemParams, run, reduce_rho, physicality  # noqa: E402

TLIST = np.linspace(0, 100, 201)


def logu(rng, a, b):
    return float(np.exp(rng.uniform(np.log(a), np.log(b))))


def sample_params(N, rng):
    pos = rng.uniform(0, 0.5, (N, 3))
    k = 2 * np.pi
    g0 = logu(rng, 0.005, 0.05)
    J = np.zeros((N, N)); G = np.eye(N) * g0
    for i in range(N):
        for j in range(i + 1, N):
            kr = k * np.linalg.norm(pos[i] - pos[j])
            G[i, j] = G[j, i] = g0 * np.sin(kr) / kr
            J[i, j] = J[j, i] = -0.5 * g0 * np.cos(kr) / kr
    T = float(rng.uniform(0.15, 1.0))
    Nk = 1 if T >= 0.4 else (2 if T >= 0.25 else 3)
    drive = rng.uniform() < 0.3
    bloch = []
    for _ in range(N):
        v = rng.normal(size=3); v /= np.linalg.norm(v)
        bloch.append((v * rng.uniform(0.5, 1.0)).tolist())
    p = SystemParams(
        N=N, w=rng.uniform(0.9, 1.1, N).tolist(), J=J.tolist(), Gamma=G.tolist(),
        gamma_phi=rng.uniform(0, 0.02, N).tolist(),
        n_cav=2, w_c=float(rng.uniform(0.9, 1.1)), g=rng.uniform(0, 0.1, N).tolist(),
        kappa=logu(rng, 0.01, 0.2), rwa_cavity=True,
        T=T, cz=float(rng.uniform(0, 1)), cx=float(rng.uniform(0, 0.5)),
        bath={"type": "drude", "lam": logu(rng, 0.005, 0.1), "gamma": float(rng.uniform(0.2, 1.0)), "Nk": Nk},
        frame="lab", Omega=float(rng.uniform(0, 0.05)) if drive else 0.0, w_d=float(rng.uniform(0.9, 1.1)),
        bloch0=bloch, n0_cav=0,
    )
    return p, pos


def _min_sep_positions(N, side, rmin, rng):
    while True:
        pos = rng.uniform(0, side, (N, 3))
        d = [np.linalg.norm(pos[i] - pos[j]) for i in range(N) for j in range(i + 1, N)]
        if not d or min(d) >= rmin:
            return pos


def sample_params_strong(N, rng):
    """Strong-collective regime (round 2).
    geometry   cube side 0.12 wavelengths, min separation 0.02 -> |J_ij| ~ 1-4 gamma0
               gamma0 ~ logU(0.02, 0.1)
    cavity     n_cav = 3 (up to 2 photons), g_i ~ U(0.05, 0.25), kappa ~ logU(0.02, 0.2)
    phonons    lam ~ logU(0.005, 0.05) (weaker, so collective coherence survives), gamma ~ U(0.2, 1),
               T ~ U(0.15, 1), cz ~ U(0, 1)
    frame      50%: rotating frame (frame='rwa', cx = 0, w_i and w_c are detunings ~ U(-0.1, 0.1),
                    static drive Omega/2 sum sx)  -> no fast oscillation, steady state exists with drive
               50%: lab frame as round 1, cx ~ U(0, 0.5), w_i ~ U(0.95, 1.05)
    drive      40% of samples, Omega ~ U(0, 0.1)
    initial    50% random product Bloch vectors, 50% one random emitter excited, rest ground
    """
    pos = _min_sep_positions(N, 0.12, 0.02, rng)
    k = 2 * np.pi
    g0 = logu(rng, 0.02, 0.1)
    J = np.zeros((N, N)); G = np.eye(N) * g0
    for i in range(N):
        for j in range(i + 1, N):
            kr = k * np.linalg.norm(pos[i] - pos[j])
            G[i, j] = G[j, i] = g0 * np.sin(kr) / kr
            J[i, j] = J[j, i] = -0.5 * g0 * np.cos(kr) / kr
    # HEOM_TMIN raises the lowest temperature (fewer Pade terms -> much less memory); used for N >= 6
    tmin = float(os.environ.get("HEOM_TMIN", 0.15))
    T = float(rng.uniform(tmin, 1.0))
    Nk = 1 if T >= 0.4 else (2 if T >= 0.25 else 3)
    rwa = rng.uniform() < 0.5
    drive = rng.uniform() < 0.4
    if os.environ.get("HEOM_DRIVEN_SS") == "1":
        # steady-state campaign: always a rotating-frame drive, so a non-trivial steady state exists
        rwa, drive = True, True
    if rng.uniform() < 0.5:
        bloch = []
        for _ in range(N):
            v = rng.normal(size=3); v /= np.linalg.norm(v)
            bloch.append((v * rng.uniform(0.5, 1.0)).tolist())
    else:
        e = int(rng.integers(N))
        bloch = [[0, 0, 1] if i == e else [0, 0, -1] for i in range(N)]
    if rwa:
        w = rng.uniform(-0.1, 0.1, N).tolist(); w_c = float(rng.uniform(-0.1, 0.1)); cx = 0.0
    else:
        w = rng.uniform(0.95, 1.05, N).tolist(); w_c = float(rng.uniform(0.95, 1.05)); cx = float(rng.uniform(0, 0.5))
    p = SystemParams(
        N=N, w=w, J=J.tolist(), Gamma=G.tolist(), gamma_phi=rng.uniform(0, 0.02, N).tolist(),
        n_cav=3, w_c=w_c, g=rng.uniform(0.05, 0.25, N).tolist(), kappa=logu(rng, 0.02, 0.2), rwa_cavity=True,
        T=T, cz=float(rng.uniform(0, 1)), cx=cx,
        bath={"type": "drude", "lam": logu(rng, 0.005, 0.05), "gamma": float(rng.uniform(0.2, 1.0)), "Nk": Nk},
        frame="rwa" if rwa else "lab", Omega=float(rng.uniform(0, 0.1)) if drive else 0.0,
        w_d=float(rng.uniform(0.95, 1.05)), bloch0=bloch, n0_cav=0,
    )
    return p, pos


SAMPLERS = {"base": sample_params, "strong": sample_params_strong}


def one(args):
    N, idx, seed, steady_frac = args[:4]
    regime = args[4] if len(args) > 4 else "base"
    rng = np.random.default_rng([seed, N, idx])
    p, pos = SAMPLERS[regime](N, rng)
    want_ss = (p.Omega == 0 or p.frame == "rwa") and (rng.uniform() < steady_frac)
    t0 = time.time()
    try:
        out = run(p, TLIST, max_depth=3, steady=want_ss, verbose=False)
    except Exception as e:  # keep going, record failure
        return dict(idx=idx, ok=False, err=repr(e))
    red = [reduce_rho(s, p) for s in out["states"]]
    res = dict(idx=idx, ok=True, params=json.loads(json.dumps(p.__dict__, default=lambda o: np.asarray(o).tolist())),
               pos=pos, rho=out["states"][::4].astype(np.complex64),
               min_eig=float(min(physicality(r)["min_eig"] for r in out["states"][::4])),
               rdm1=np.stack([r[0] for r in red]).astype(np.complex64),
               rdm2=np.stack([r[1] for r in red]).astype(np.complex64),
               ncav=np.array([r[2] for r in red], np.float32),
               corr=np.stack([r[3] for r in red]).astype(np.complex64),
               phys=physicality(out["states"][-1]), info=out["info"], wall=time.time() - t0, rho_ss=None)
    if out["rho_ss"] is not None:
        a1, a2, an, ac = reduce_rho(out["rho_ss"], p)
        res.update(rho_ss=out["rho_ss"].astype(np.complex64), rdm1_ss=a1, rdm2_ss=a2, ncav_ss=an, corr_ss=ac,
                   phys_ss=physicality(out["rho_ss"]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int); ap.add_argument("n", type=int); ap.add_argument("out")
    ap.add_argument("--steady-frac", type=float, default=1.0)
    ap.add_argument("--cached-only", action="store_true", help="only merge finished checkpoints, run nothing")
    ap.add_argument("--regime", default="base", choices=list(SAMPLERS))
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # resumable: every finished sample is pickled to out/chunks_N{N}/; a restart skips them.
    import pickle
    cdir = os.path.join(a.out, f"chunks_N{a.N}")
    os.makedirs(cdir, exist_ok=True)
    # one pickle per finished sample (imap_unordered: no idle workers waiting on stragglers)
    # older chunked checkpoints (20 samples per file, name = first index) are also accepted
    results = []
    for f in sorted(os.listdir(cdir)):
        if f.endswith(".pkl"):
            obj = pickle.load(open(os.path.join(cdir, f), "rb"))
            for r in (obj if isinstance(obj, list) else [obj]):
                if r["idx"] < a.n:
                    results.append(r)
    have = {r["idx"] for r in results}
    todo = [(a.N, i, a.seed, a.steady_frac, a.regime) for i in range(a.n) if i not in have]
    if a.cached_only:
        todo = []
    t0 = time.time()
    print(f"N={a.N}: {len(have)} cached, {len(todo)} to run", flush=True)
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(one, todo)):
            f = os.path.join(cdir, f"s{r['idx']:06d}.pkl")
            with open(f + ".tmp", "wb") as fh:
                pickle.dump(r, fh)
            os.replace(f + ".tmp", f)
            results.append(r)
            if (k + 1) % 10 == 0:
                print(f"N={a.N} {len(results)}/{a.n} done, {time.time()-t0:.0f}s", flush=True)
    results = sorted([r for r in results if r["ok"]], key=lambda r: r["idx"])
    fails = sum(1 for r in results if not r["ok"]) if a.cached_only else a.n - len(results)
    has_ss = np.array([r["rho_ss"] is not None for r in results])
    nt, d = len(TLIST), results[0]["rho"].shape[1]
    N = a.N
    def ss_stack(key, shape, dtype):
        arr = np.full((len(results),) + shape, np.nan, dtype)
        for i, r in enumerate(results):
            if r["rho_ss"] is not None:
                arr[i] = r[key]
        return arr
    np.savez_compressed(
        os.path.join(a.out, f"heom_N{N}.npz"),
        tlist=TLIST, tlist_rho=TLIST[::4], min_eig=np.array([r["min_eig"] for r in results]),
        ok_phys=np.array([r["min_eig"] > -1e-3 for r in results]), rho=np.stack([r["rho"] for r in results]),
        rdm1=np.stack([r["rdm1"] for r in results]), rdm2=np.stack([r["rdm2"] for r in results]),
        ncav=np.stack([r["ncav"] for r in results]), corr=np.stack([r["corr"] for r in results]),
        pos=np.stack([r["pos"] for r in results]),
        has_ss=has_ss, t_conv=np.array([r["info"]["t_conv"] for r in results]),  # t_conv < 0: steady state not converged
        rho_ss=ss_stack("rho_ss", (d, d), np.complex64),
        rdm1_ss=ss_stack("rdm1_ss", (N, 2, 2), np.complex64), rdm2_ss=ss_stack("rdm2_ss", (N, N, 4, 4), np.complex64),
        ncav_ss=ss_stack("ncav_ss", (), np.float32), corr_ss=ss_stack("corr_ss", (N,), np.complex64),
        params=np.array([json.dumps(r["params"]) for r in results]),
    )
    summary = dict(N=N, n_ok=len(results), n_fail=fails, n_steady=int(has_ss.sum()),
                   wall_total=time.time() - t0, wall_mean=float(np.mean([r["wall"] for r in results])),
                   min_eig_min=float(min(r["min_eig"] for r in results)),
                   n_ok_phys=int(sum(r["min_eig"] > -1e-3 for r in results)),
                   trace_err_max=float(max(abs(r["phys"]["trace"] - 1) for r in results)))
    json.dump(summary, open(os.path.join(a.out, f"summary_N{N}.json"), "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
