"""
HEOM data generator prototype: N two-level emitters + one shared cavity mode
+ local phonon baths (sigma_z and sigma_x coupling) + field-mediated J_ij / Gamma_ij
+ optional drive.  Produces rho(t), steady state, and the 1-/2-site RDMs and
cavity observables that the surrogate model is trained on.

Units: hbar = k_B = 1, every energy/rate in the same (arbitrary) unit.

System Hamiltonian (lab frame, frame="lab"):
    H = sum_i w_i/2 sz_i + w_c a^dag a
        + sum_{i<j} J_ij (sp_i sm_j + h.c.)
        + sum_i g_i (a^dag + a) sx_i            (rwa_cavity=False, Dicke type)
          or sum_i g_i (a^dag sm_i + h.c.)      (rwa_cavity=True, Tavis-Cummings)
        + drive: Omega cos(w_d t) sum_i sx_i    (time dependent)
Rotating frame (frame="rwa"): w_i, w_c are detunings from the drive and the
drive is static, Omega/2 sum_i sx_i.  The sigma_x phonon coupling is not
frame invariant, so frame="rwa" requires cx = 0.

Dissipation (Lindblad, Markovian):
    collective emission  sum_ij Gamma_ij (sm_j rho sp_i - 1/2 {sp_i sm_j, rho})
    pure dephasing       gamma_phi_i D[sz_i]/2
    cavity loss          kappa D[a]
Non-Markovian phonons (HEOM): one independent bath per emitter with spectral
density J_ph(w) (given as a callable or as samples on a grid), temperature T,
coupling operator Q_i = cz * sz_i + cx * sx_i.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from functools import lru_cache

import numpy as np
import qutip as qt
from qutip.core.environment import BosonicEnvironment, DrudeLorentzEnvironment
from qutip.solver.heom import HEOMSolver


# --------------------------------------------------------------------------- params
@dataclass
class SystemParams:
    N: int = 2
    w: list = None                 # emitter frequencies / detunings, length N
    J: list = None                 # N x N real symmetric coherent dipole-dipole coupling
    Gamma: list = None             # N x N real symmetric PSD collective decay matrix
    gamma_phi: list = None         # pure dephasing rates, length N
    # cavity
    n_cav: int = 2                 # Fock truncation (0 means no cavity)
    w_c: float = 1.0
    g: list = None                 # emitter-cavity couplings, length N
    kappa: float = 0.05
    rwa_cavity: bool = True
    # phonons
    T: float = 0.5
    cz: float = 1.0                # sigma_z (dephasing type) weight in Q_i
    cx: float = 0.0                # sigma_x (relaxation type) weight in Q_i
    bath: dict = field(default_factory=lambda: {"type": "drude", "lam": 0.05, "gamma": 0.5, "Nk": 2})
    # drive
    frame: str = "lab"             # "lab" or "rwa"
    Omega: float = 0.0
    w_d: float = 1.0
    # initial state: per-site Bloch vectors (x, y, z), cavity Fock number
    bloch0: list = None
    n0_cav: int = 0

    def fill_defaults(self):
        N = self.N
        if self.w is None: self.w = [1.0] * N
        if self.J is None: self.J = np.zeros((N, N)).tolist()
        if self.Gamma is None: self.Gamma = (0.01 * np.eye(N)).tolist()
        if self.gamma_phi is None: self.gamma_phi = [0.0] * N
        if self.g is None: self.g = [0.05] * N
        if self.bloch0 is None: self.bloch0 = [[0, 0, 1]] + [[0, 0, -1]] * (N - 1)  # site 0 excited
        if self.frame == "rwa" and self.cx != 0:
            raise ValueError("frame='rwa' is incompatible with sigma_x phonon coupling (cx != 0)")
        return self


# --------------------------------------------------------------------------- operators
def _ops(p: SystemParams):
    N, nc = p.N, max(p.n_cav, 1)
    I2 = qt.qeye(2)

    def site(op, i):
        lst = [I2] * N
        lst[i] = op
        return qt.tensor(*lst, qt.qeye(nc))

    sm = [site(qt.destroy(2), i) for i in range(N)]       # |e>=|1>, sigma_- = |0><1|
    sz = [site(qt.sigmaz(), i) for i in range(N)]          # note: qutip sigmaz has |0> as +1
    sz = [-s for s in sz]                                  # flip so sz|e> = +|e>
    sx = [s + s.dag() for s in sm]
    a = qt.tensor(*([I2] * N), qt.destroy(nc))
    return sm, sz, sx, a


def build_hamiltonian(p: SystemParams):
    sm, sz, sx, a = _ops(p)
    N = p.N
    J = np.asarray(p.J)
    H = sum(0.5 * p.w[i] * sz[i] for i in range(N))
    for i in range(N):
        for j in range(i + 1, N):
            if J[i, j] != 0:
                H += J[i, j] * (sm[i].dag() * sm[j] + sm[j].dag() * sm[i])
    if p.n_cav > 0:
        H += p.w_c * a.dag() * a
        for i in range(N):
            if p.rwa_cavity:
                H += p.g[i] * (a.dag() * sm[i] + a * sm[i].dag())
            else:
                H += p.g[i] * (a.dag() + a) * sx[i]
    Sx = sum(sx)
    if p.Omega != 0:
        if p.frame == "rwa":
            H += 0.5 * p.Omega * Sx
        else:
            return qt.QobjEvo([H, [p.Omega * Sx, lambda t: np.cos(p.w_d * t)]]), True
    return H, False


def build_collapse_ops(p: SystemParams):
    sm, sz, sx, a = _ops(p)
    c_ops = []
    G = np.asarray(p.Gamma, dtype=float)
    wk, V = np.linalg.eigh(G)
    for k in range(p.N):
        if wk[k] > 1e-12:
            c_ops.append(np.sqrt(wk[k]) * sum(np.conj(V[j, k]) * sm[j] for j in range(p.N)))
    for i in range(p.N):
        if p.gamma_phi[i] > 0:
            c_ops.append(np.sqrt(p.gamma_phi[i] / 2) * sz[i])
    if p.n_cav > 0 and p.kappa > 0:
        c_ops.append(np.sqrt(p.kappa) * a)
    return c_ops


# --------------------------------------------------------------------------- baths
def _bath_key(b: dict, T: float):
    return json.dumps({**{k: (list(v) if isinstance(v, np.ndarray) else v) for k, v in b.items()}, "T": T},
                      sort_keys=True)


@lru_cache(maxsize=64)
def _exp_env_cached(key: str):
    b = json.loads(key)
    T = b.pop("T")
    if b["type"] == "drude":
        env = DrudeLorentzEnvironment(T=T, lam=b["lam"], gamma=b["gamma"])
        approx, delta = env.approximate("pade", Nk=b.get("Nk", 2), compute_delta=True)
        return approx, float(delta)
    if b["type"] == "data":
        # arbitrary spectral density given as samples J(w) on grid w (w >= 0)
        wgrid = np.asarray(b["w"], float)
        Jw = np.asarray(b["J"], float)
        env = BosonicEnvironment.from_spectral_density(Jw, wlist=wgrid, T=T)
        approx, info = env.approximate("sd", wgrid, Nk=b.get("Nk", 1), Nmax=b.get("Nmax", 4),
                                       target_rmse=b.get("target_rmse", 1e-4))
        return approx, 0.0
    raise ValueError(b["type"])


def build_baths(p: SystemParams):
    """Returns (baths, terminator superoperator or None).  The Pade terminator
    accounts for the neglected Matsubara/Pade tail (Markovian correction);
    without it low-T runs (T/gamma < ~0.3) can diverge."""
    if p.cz == 0 and p.cx == 0:
        return [], None
    from qutip.core.environment import system_terminator
    sm, sz, sx, a = _ops(p)
    env, delta = _exp_env_cached(_bath_key(p.bath, p.T))
    Qs = [p.cz * sz[i] + p.cx * sx[i] for i in range(p.N)]
    term = sum(system_terminator(Q, delta) for Q in Qs) if delta != 0 else None
    return [(env, Q) for Q in Qs], term


# --------------------------------------------------------------------------- initial state
def initial_state(p: SystemParams):
    sites = []
    for (x, y, z) in p.bloch0:
        # basis |0>=ground, |1>=excited; Bloch z=+1 means excited
        sites.append(0.5 * (qt.qeye(2) + x * qt.sigmax() - y * qt.sigmay() - z * qt.sigmaz()))
    nc = max(p.n_cav, 1)
    return qt.tensor(*sites, qt.fock_dm(nc, min(p.n0_cav, nc - 1)))


# --------------------------------------------------------------------------- reduced quantities
def reduce_rho(rho: np.ndarray, p: SystemParams):
    """1-site RDMs (N,2,2), 2-site RDMs for all pairs (N,N,4,4), cavity <n>, <a^dag sm_i>."""
    N, nc = p.N, max(p.n_cav, 1)
    dims = [2] * N + [nc]
    R = qt.Qobj(rho, dims=[dims, dims])
    r1 = np.stack([R.ptrace([i]).full() for i in range(N)])
    r2 = np.zeros((N, N, 4, 4), complex)
    for i in range(N):
        for j in range(i + 1, N):
            r2[i, j] = R.ptrace([i, j]).full()
            # (j,i) ordering = swap of the two qubits
            S = qt.swap(2, 2).full()
            r2[j, i] = S @ r2[i, j] @ S
    sm, sz, sx, a = _ops(p)
    n_c = qt.expect(a.dag() * a, R).real if p.n_cav > 0 else 0.0
    corr = np.array([qt.expect(a.dag() * sm[i], R) for i in range(N)]) if p.n_cav > 0 else np.zeros(N)
    return r1, r2, n_c, corr


def physicality(rho: np.ndarray):
    ev = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    return dict(trace=float(np.trace(rho).real), herm_err=float(np.abs(rho - rho.conj().T).max()),
                min_eig=float(ev.min()))



def heom_steady_state(solver, rho_start, chunk=200.0, tol=1e-6, t_max=3000.0):
    """Steady state by propagating the hierarchy until rho stops changing.
    qutip's built-in steady_state() does a sparse LU of the full hierarchy;
    without MKL PARDISO the fill-in explodes (N=3: 68M nonzeros, ~80 s; N>=4 runs
    out of memory), so propagation is the default here.  If MKL is installed,
    solver.steady_state(use_mkl=True) is worth trying for small N."""
    t, state, prev = 0.0, rho_start, None
    while t < t_max:
        res = solver.run(state, np.linspace(0.0, chunk, 41))
        state = res.final_ado_state
        rho = res.states[-1].full()
        t += chunk
        if prev is not None and np.abs(rho - prev).max() < tol:
            return 0.5 * (rho + rho.conj().T), t
        prev = rho
    return 0.5 * (rho + rho.conj().T), -t       # negative t_conv = not converged within t_max

# --------------------------------------------------------------------------- run
def run(p: SystemParams, tlist, max_depth=3, steady=True, verbose=True):
    p.fill_defaults()
    H, time_dep = build_hamiltonian(p)
    c_ops = build_collapse_ops(p)
    L = qt.liouvillian(H, c_ops)
    baths, term = build_baths(p)
    if term is not None:
        L = L + term
    t0 = time.time()
    if baths:
        solver = HEOMSolver(L, baths, max_depth=max_depth, options={"store_states": True, "store_ados": True, "progress_bar": False})
        n_ados = len(solver.ados.labels)
    else:
        solver, n_ados = None, 1
    t_build = time.time() - t0
    rho0 = initial_state(p)

    t0 = time.time()
    if solver is not None:
        res = solver.run(rho0, tlist)
    else:
        res = qt.mesolve(L, rho0, tlist, options={"store_states": True})
    t_run = time.time() - t0
    states = np.stack([s.full() for s in res.states])

    rho_ss, t_ss, t_conv = None, 0.0, 0.0
    if steady and not time_dep:
        t0 = time.time()
        if solver is not None:
            rho_ss, t_conv = heom_steady_state(solver, rho0)
        else:
            rho_ss, t_conv = qt.steadystate(L).full(), 0.0
        t_ss = time.time() - t0

    info = dict(dim=int(states.shape[1]), n_ados=int(n_ados), t_build=t_build, t_run=t_run, t_steady=t_ss, t_conv=t_conv,
                n_baths=len(baths), n_exponents=(len(baths[0][0].exponents) if baths else 0))
    if verbose:
        print(json.dumps(info))
    return dict(tlist=np.asarray(tlist), states=states, rho_ss=rho_ss, info=info)


def save(out, p: SystemParams, path):
    r1, r2, nc, corr = zip(*[reduce_rho(s, p) for s in out["states"]])
    extra = {}
    if out["rho_ss"] is not None:
        a1, a2, an, ac = reduce_rho(out["rho_ss"], p)
        extra = dict(rho_ss=out["rho_ss"], rdm1_ss=a1, rdm2_ss=a2, ncav_ss=an, corr_ss=ac)
    np.savez_compressed(path, tlist=out["tlist"], rho=out["states"], rdm1=np.stack(r1), rdm2=np.stack(r2),
                        ncav=np.array(nc), corr=np.stack(corr),
                        params=json.dumps(asdict(p), default=lambda o: np.asarray(o).tolist()),
                        info=json.dumps(out["info"]), **extra)
