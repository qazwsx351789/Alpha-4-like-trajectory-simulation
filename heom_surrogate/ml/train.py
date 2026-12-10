"""Train a surrogate on N=2,3 and test size transfer on N=4.

python train.py {pairformer|pairmlp} [--steps 4000] [--out DIR]
"""
import os, sys, json, time, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load, collate, collate_ss, split, permute_batch            # noqa: E402
from model import Surrogate, ptrace_second       # noqa: E402

torch.set_num_threads(4)


def offdiag_mask(N):
    return ~torch.eye(N, dtype=torch.bool)


def losses(pred, b, ti):
    r1, r2, nc, co = pred
    N = r1.shape[2]
    m = offdiag_mask(N)
    t_r1, t_r2 = b["rdm1"][:, ti], b["rdm2"][:, ti]
    l2 = (r2 - t_r2).abs().pow(2)[:, :, m].mean()
    l1 = (r1 - t_r1).abs().pow(2).mean()
    lc = (co - b["corr"][:, ti]).abs().pow(2).mean() * 100
    ln = (nc - b["ncav"][:, ti]).pow(2).mean() * 100
    cons = (ptrace_second(r2)[:, :, m] - r1[:, :, :, None].expand(-1, -1, -1, N, -1, -1)[:, :, m]).abs().pow(2).mean()
    return l2 + l1 + lc + ln + 0.3 * cons, dict(l2=l2.item(), l1=l1.item(), corr=lc.item(), ncav=ln.item(), cons=cons.item())


def trace_dist(a, b):
    ev = torch.linalg.eigvalsh(a - b)
    return 0.5 * ev.abs().sum(-1)


@torch.no_grad()
def evaluate(model, samples, tlist, bs=25):
    out = {k: [] for k in ["td1", "td2", "pop", "ncav_abs", "ncav_ref", "corr_abs", "corr_ref", "td1_frozen", "td2_frozen", "cons", "td2_prod"]}
    for i in range(0, len(samples), bs):
        b = collate(samples[i:i + bs])
        r1, r2, nc, co = model(b["glob"], b["site"], b["pair"], tlist)
        N = r1.shape[2]; m = offdiag_mask(N)
        out["td1"].append(trace_dist(r1, b["rdm1"]).flatten())
        out["td2"].append(trace_dist(r2[:, :, m], b["rdm2"][:, :, m]).flatten())
        out["pop"].append((r1[..., 1, 1].real - b["rdm1"][..., 1, 1].real).abs().flatten())
        out["ncav_abs"].append((nc - b["ncav"]).abs().flatten()); out["ncav_ref"].append(b["ncav"].abs().flatten())
        out["corr_abs"].append((co - b["corr"]).abs().flatten()); out["corr_ref"].append(b["corr"].abs().flatten())
        # reference: "nothing happens" predictor rho(t) = rho(0)
        out["td1_frozen"].append(trace_dist(b["rdm1"][:, :1].expand_as(b["rdm1"]), b["rdm1"]).flatten())
        out["td2_frozen"].append(trace_dist(b["rdm2"][:, :1].expand_as(b["rdm2"])[:, :, m], b["rdm2"][:, :, m]).flatten())
        # reference: exact 1-site RDMs but no correlations, rho_ij = rho_i (x) rho_j
        t1 = b["rdm1"]
        prod = torch.einsum("stiab,stjcd->stijacbd", t1, t1).reshape(b["rdm2"].shape)
        out["td2_prod"].append(trace_dist(prod[:, :, m], b["rdm2"][:, :, m]).flatten())
        out["cons"].append(trace_dist(ptrace_second(r2)[:, :, m],
                                      r1[:, :, :, None].expand(-1, -1, -1, N, -1, -1)[:, :, m]).flatten())
    o = {k: torch.cat(v) for k, v in out.items()}
    return dict(td1=o["td1"].mean().item(), td2=o["td2"].mean().item(), td2_p95=o["td2"].quantile(0.95).item(),
                pop_mae=o["pop"].mean().item(),
                ncav_rel=(o["ncav_abs"].mean() / o["ncav_ref"].mean()).item(),
                corr_rel=(o["corr_abs"].mean() / o["corr_ref"].mean()).item(),
                td1_frozen=o["td1_frozen"].mean().item(), td2_frozen=o["td2_frozen"].mean().item(), td2_product_exact=o["td2_prod"].mean().item(),
                rdm_consistency=o["cons"].mean().item())


@torch.no_grad()
def evaluate_ss(model, samples, bs=25):
    """Steady-state accuracy on samples that have a steady state.
    Reference 'heom_t100': using the HEOM state at the last simulated time t=100 as the steady state."""
    samples = [s for s in samples if s.get("ss") is not None]
    if not samples:
        return {}
    out = {k: [] for k in ["td1", "td2", "pop", "ncav_abs", "ncav_ref", "td2_t100", "td1_t100"]}
    for i in range(0, len(samples), bs):
        b = collate_ss(samples[i:i + bs])
        r1, r2, nc, co = model(b["glob"], b["site"], b["pair"], torch.zeros(1), steady=True)
        N = r1.shape[2]; m = offdiag_mask(N)
        out["td1"].append(trace_dist(r1, b["rdm1"]).flatten())
        out["td2"].append(trace_dist(r2[:, :, m], b["rdm2"][:, :, m]).flatten())
        out["pop"].append((r1[..., 1, 1].real - b["rdm1"][..., 1, 1].real).abs().flatten())
        out["ncav_abs"].append((nc - b["ncav"]).abs().flatten()); out["ncav_ref"].append(b["ncav"].abs().flatten())
        out["td1_t100"].append(trace_dist(b["rdm1_t100"], b["rdm1"]).flatten())
        out["td2_t100"].append(trace_dist(b["rdm2_t100"][:, :, m], b["rdm2"][:, :, m]).flatten())
    o = {k: torch.cat(v) for k, v in out.items()}
    return dict(n=len(samples), td1=o["td1"].mean().item(), td2=o["td2"].mean().item(),
                td2_p95=o["td2"].quantile(0.95).item(), pop_mae=o["pop"].mean().item(),
                ncav_rel=(o["ncav_abs"].mean() / o["ncav_ref"].mean().clamp_min(1e-9)).item(),
                td1_heom_t100=o["td1_t100"].mean().item(), td2_heom_t100=o["td2_t100"].mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind"); ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--nt", type=int, default=24)
    ap.add_argument("--out", default="/mnt/project-files/heom_surrogate/ml/runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="/mnt/project-files/heom_surrogate/data")
    ap.add_argument("--tag", default="")
    ap.add_argument("--ip", action="store_true", help="interaction-picture output (factor out free precession)")
    ap.add_argument("--train-frac", type=float, default=1.0, help="use only this fraction of the training split (learning curve)")
    ap.add_argument("--anchor", action="store_true", help="exact initial state, rho(t) = (1-a) rho0 + a rho_net")
    ap.add_argument("--train-N", default="2,3", help="system sizes used for training (90/10 train/val split)")
    ap.add_argument("--test-N", default="4", help="system sizes used only for testing")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--steady-weight", type=float, default=0.0, help="weight of the steady-state loss (0 = off)")
    ap.add_argument("--init", default="", help="initialize from a saved state_dict (fine-tuning)")
    ap.add_argument("--no-perm", action="store_true", help="disable site-permutation augmentation")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    train_N = [int(x) for x in a.train_N.split(",")]
    test_N = [int(x) for x in a.test_N.split(",")] if a.test_N else []
    tr, va, te = {}, {}, {}
    for N in train_N:
        d, tlist = load(N, a.data)
        t_, v_ = split(d)
        tr[N] = t_[:max(1, int(len(t_) * a.train_frac))]; va[N] = v_
    for N in test_N:
        te[N], tlist = load(N, a.data)
    print("train sizes", {N: len(v) for N, v in tr.items()}, "| test", {N: len(v) for N, v in te.items()}, flush=True)
    model = Surrogate(a.kind, ip=a.ip, anchor=a.anchor)
    if a.init:
        print("init from", a.init, model.load_state_dict(torch.load(a.init), strict=False), flush=True)
    ss_pool = {N: [x for x in v if x.get("ss") is not None] for N, v in tr.items()}
    ss_pool = {N: v for N, v in ss_pool.items() if v}
    print("steady-state train sizes", {N: len(v) for N, v in ss_pool.items()}, flush=True)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=a.steps, pct_start=0.05)
    rng = np.random.default_rng(a.seed)
    log, t0 = [], time.time()
    os.makedirs(a.out, exist_ok=True)
    for step in range(1, a.steps + 1):
        pool = tr[train_N[rng.integers(len(train_N))]]          # equal weight per system size
        b = collate([pool[i] for i in rng.integers(0, len(pool), a.bs)])
        if not a.no_perm:
            b = permute_batch(b, torch.randperm(b["site"].shape[1]))
        ti = torch.tensor(np.sort(rng.choice(len(tlist), a.nt, replace=False)))
        pred = model(b["glob"], b["site"], b["pair"], tlist[ti])
        loss, parts = losses(pred, b, ti)
        if a.steady_weight > 0 and ss_pool:
            Ns = list(ss_pool)
            sp = ss_pool[Ns[rng.integers(len(Ns))]]
            bs_ = collate_ss([sp[i] for i in rng.integers(0, len(sp), a.bs)])
            if not a.no_perm:
                bs_ = permute_batch(bs_, torch.randperm(bs_["site"].shape[1]))
            pss = model(bs_["glob"], bs_["site"], bs_["pair"], torch.zeros(1), steady=True)
            lss, pss_parts = losses(pss, bs_, torch.tensor([0]))
            loss = loss + a.steady_weight * lss
            parts["ss_l2"] = pss_parts["l2"]
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            ev = dict(step=step, wall=time.time() - t0, loss=loss.item(), **parts,
                      **{f"val_N{N}": evaluate(model, v[:200], tlist) for N, v in va.items()},
                      **({f"ss_val_N{N}": evaluate_ss(model, v) for N, v in va.items()} if a.steady_weight > 0 else {}))
            model.train()
            log.append(ev)
            print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in ev.items() if not isinstance(v, dict)}),
                  "| val td2 " + " ".join("N%d %.4f" % (N, ev[f"val_N{N}"]["td2"]) for N in va)
                  + ("| ss td2 " + " ".join("N%d %.4f" % (N, ev[f"ss_val_N{N}"].get("td2", float("nan"))) for N in va) if a.steady_weight > 0 else ""),
                  flush=True)
            torch.save(model.state_dict(), os.path.join(a.out, f"{a.kind}{a.tag}.pt"))
    model.eval()
    final = dict(kind=a.kind, n_params=nparam, steps=a.steps, wall=time.time() - t0, train_sizes={N: len(v) for N, v in tr.items()},
                 **{f"val_N{N}": evaluate(model, v, tlist) for N, v in va.items()},
                 **{f"test_N{N}": evaluate(model, v, tlist) for N, v in te.items()},
                 **{f"ss_val_N{N}": evaluate_ss(model, v) for N, v in va.items()},
                 **{f"ss_test_N{N}": evaluate_ss(model, v) for N, v in te.items()})
    torch.save(model.state_dict(), os.path.join(a.out, f"{a.kind}{a.tag}.pt"))
    json.dump(dict(final=final, log=log), open(os.path.join(a.out, f"{a.kind}{a.tag}_results.json"), "w"), indent=1)
    print("FINAL", json.dumps(final, indent=1))


if __name__ == "__main__":
    main()
