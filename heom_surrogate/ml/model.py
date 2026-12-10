"""Surrogate models.

Both models share the same embedding and the same time-conditioned decoders; they
differ only in the trunk:
  - "pairmlp"   : no trunk. rho_ij is predicted from (site i, site j, pair ij, global)
                  only, so the model cannot see the other emitters.  Baseline.
  - "pairformer": AlphaFold-style trunk. L blocks of
                    triangle multiplicative update (outgoing + incoming)
                    pair transition
                    single-rep attention with pair bias
                    single transition
                  plus a global token (mean of the single reps) that carries the
                  shared cavity.  Permutation equivariant in the sites and works for any N.

The trunk runs once per parameter set; the decoders take the representation plus
Fourier features of t, so any time can be queried.

Physical constraints are built into the output heads:
  rho = A A^dag / Tr(A A^dag)  (Hermitian, PSD, trace 1; A is a full complex matrix, so
  pure states are reachable, unlike rho = exp(M)/Tr exp(M)).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.SiLU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


def time_features(t, n=16):
    """t: (T,) -> (T, 2n+1). Frequencies log-spaced from 0.005 to 3 (emitter w ~ 1)."""
    w = torch.logspace(math.log10(0.005), math.log10(3.0), n, device=t.device)
    a = t[:, None] * w[None]
    return torch.cat([torch.sin(a), torch.cos(a), t[:, None] / 100.0], -1)


def psd_from(A):
    """A (..., d, d) complex -> A A^dag / Tr."""
    R = A @ A.conj().transpose(-1, -2)
    tr = torch.diagonal(R, dim1=-2, dim2=-1).sum(-1).real
    return R / tr[..., None, None]


class TriangleMult(nn.Module):
    def __init__(self, c, outgoing=True):
        super().__init__()
        self.ln = nn.LayerNorm(c)
        self.a, self.b, self.ga, self.gb = (nn.Linear(c, c) for _ in range(4))
        self.g, self.o, self.lno = nn.Linear(c, c), nn.Linear(c, c), nn.LayerNorm(c)
        self.outgoing = outgoing

    def forward(self, z):                      # z: (B, N, N, c)
        x = self.ln(z)
        a = torch.sigmoid(self.ga(x)) * self.a(x)
        b = torch.sigmoid(self.gb(x)) * self.b(x)
        if self.outgoing:                      # sum_k a_ik b_jk
            u = torch.einsum("bikc,bjkc->bijc", a, b)
        else:                                  # sum_k a_ki b_kj
            u = torch.einsum("bkic,bkjc->bijc", a, b)
        u = u / z.shape[1]                     # size-normalized so N can change
        return torch.sigmoid(self.g(x)) * self.o(self.lno(u))


class AttnPairBias(nn.Module):
    def __init__(self, cs, cz, heads=4):
        super().__init__()
        self.h, self.d = heads, cs // heads
        self.ln, self.qkv, self.bias = nn.LayerNorm(cs), nn.Linear(cs, 3 * cs), nn.Linear(cz, heads)
        self.o, self.g = nn.Linear(cs, cs), nn.Linear(cs, cs)

    def forward(self, s, z):                   # s: (B, N, cs)
        B, N, _ = s.shape
        x = self.ln(s)
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.d).unbind(2)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(self.d) + self.bias(z).permute(0, 3, 1, 2)
        o = torch.einsum("bhij,bjhd->bihd", logits.softmax(-1), v).reshape(B, N, -1)
        return torch.sigmoid(self.g(x)) * self.o(o)


class Block(nn.Module):
    def __init__(self, cs, cz):
        super().__init__()
        self.tri_out, self.tri_in = TriangleMult(cz, True), TriangleMult(cz, False)
        self.z_tr = nn.Sequential(nn.LayerNorm(cz), mlp(cz, 2 * cz, cz, 1))
        self.s2z = nn.Linear(cs, 2 * cz)
        self.attn = AttnPairBias(cs, cz)
        self.s_tr = nn.Sequential(nn.LayerNorm(cs), mlp(cs, 2 * cs, cs, 1))
        self.glob = nn.Sequential(nn.LayerNorm(cs), nn.Linear(cs, cs))

    def forward(self, s, z):
        a, b = self.s2z(s).chunk(2, -1)        # outer-product-style single -> pair
        z = z + a[:, :, None] * b[:, None, :]
        z = z + self.tri_out(z)
        z = z + self.tri_in(z)
        z = z + self.z_tr(z)
        s = s + self.attn(s, z)
        s = s + self.glob(s.mean(1, keepdim=True))   # global (cavity) token
        s = s + self.s_tr(s)
        return s, z


class Surrogate(nn.Module):
    def __init__(self, kind="pairformer", G=13, S=6, P=4, cs=64, cz=32, L=4, nt=16, ip=False, anchor=False):
        super().__init__()
        self.kind, self.nt, self.ip, self.anchor = kind, nt, ip, anchor
        self.emb_s = mlp(S + G, cs, cs)
        self.emb_z = mlp(P + G, cz, cz)
        self.emb_g = mlp(G, cs, cs)
        self.blocks = nn.ModuleList([Block(cs, cz) for _ in range(L)]) if kind == "pairformer" else nn.ModuleList()
        tf = 2 * nt + 1
        h = 128
        self.dec_pair = mlp(cz + 2 * cs + cs + tf, h, 32, 3)    # 4x4 complex A
        self.dec_site = mlp(cs + cs + tf, h, 8, 3)              # 2x2 complex A
        self.dec_corr = mlp(cs + cs + tf, h, 2, 3)              # <a^dag sm_i>
        self.dec_ncav = mlp(cs + tf, h, 1, 3)
        # anchoring rates (used only with anchor=True)
        self.anc_pair = mlp(cz + 2 * cs + cs + tf, 64, 1, 2)
        self.anc_site = mlp(cs + cs + tf, 64, 1, 2)
        # learned "t = infinity" time token for the steady-state output
        self.tf_inf = nn.Parameter(torch.zeros(tf))

    def trunk(self, glob, site, pair):
        B, N, _ = site.shape
        g = glob[:, None].expand(B, N, -1)
        s = self.emb_s(torch.cat([site, g], -1))
        z = self.emb_z(torch.cat([pair, glob[:, None, None].expand(B, N, N, -1)], -1))
        for blk in self.blocks:
            s, z = blk(s, z)
        gtok = self.emb_g(glob) + s.mean(1)
        return s, z, gtok

    def forward(self, glob, site, pair, t, steady=False):
        """Returns rdm1 (B,T,N,2,2), rdm2 (B,T,N,N,4,4), ncav (B,T), corr (B,T,N)."""
        s, z, gt = self.trunk(glob, site, pair)
        B, N, cs = s.shape
        T = t.shape[0]
        if steady:                     # steady state: the learned t = infinity token replaces the time features
            t = t[:1]
            tf = self.tf_inf[None]
        else:
            tf = time_features(t, self.nt)                               # (T, F)
        T = t.shape[0]
        tfe = lambda *lead: tf.view(*([1] * len(lead)), T, -1).expand(*lead, T, -1)
        # pair head
        si = s[:, :, None].expand(B, N, N, cs); sj = s[:, None, :].expand(B, N, N, cs)
        gp = gt[:, None, None].expand(B, N, N, cs)
        xp = torch.cat([z, si, sj, gp], -1)[:, :, :, None].expand(B, N, N, T, -1)
        A = self.dec_pair(torch.cat([xp, tfe(B, N, N)], -1)).view(B, N, N, T, 2, 4, 4)
        rdm2 = psd_from(torch.complex(A[..., 0, :, :], A[..., 1, :, :])).permute(0, 3, 1, 2, 4, 5)
        # site head
        xs = torch.cat([s, gt[:, None].expand(B, N, cs)], -1)[:, :, None].expand(B, N, T, -1)
        xs = torch.cat([xs, tfe(B, N)], -1)
        a = self.dec_site(xs).view(B, N, T, 2, 2, 2)
        rdm1 = psd_from(torch.complex(a[..., 0, :, :], a[..., 1, :, :])).permute(0, 2, 1, 3, 4)
        c = self.dec_corr(xs)
        corr = torch.complex(c[..., 0], c[..., 1]).permute(0, 2, 1) * 0.1
        xg = torch.cat([gt[:, None].expand(B, T, cs), tf[None].expand(B, T, -1)], -1)
        ncav = F.softplus(self.dec_ncav(xg)[..., 0]) * 0.1
        if self.anchor and not steady:
            # rho(t) = (1 - alpha) rho(0) + alpha rho_net(t), alpha(0) = 0: exact at t = 0 and a
            # convex mix of density matrices, so positivity and trace stay guaranteed.
            r0 = initial_rdm1(site)                                          # (B, N, 2, 2)
            r0p = torch.einsum("niab,njcd->nijacbd", r0, r0).reshape(B, N, N, 4, 4)
            tt = t.view(1, 1, 1, T)
            ap_ = 1 - torch.exp(-F.softplus(self.anc_pair(torch.cat([xp, tfe(B, N, N)], -1))[..., 0]) * tt / 10)
            as_ = 1 - torch.exp(-F.softplus(self.anc_site(xs)[..., 0]) * t.view(1, 1, T) / 10)
            ap_ = ap_.permute(0, 3, 1, 2)[..., None, None]; as_ = as_.permute(0, 2, 1)[..., None, None]
            rdm2 = (1 - ap_) * r0p[:, None] + ap_ * rdm2
            rdm1 = (1 - as_) * r0[:, None] + as_ * rdm1
        if self.ip and not steady:
            rdm1, rdm2 = self.free_phase(rdm1, rdm2, glob, site, t)
        return rdm1, rdm2, ncav, corr

    @staticmethod
    def free_phase(rdm1, rdm2, glob, site, t):
        """Interaction picture: the heads predict slowly varying rho~ and the known free
        precession of each emitter is put back exactly, rho = U rho~ U^dag with
        U_i(t) = diag(1, exp(-i w_i t)).  U is unitary, so positivity and trace are kept.
        w_i = detuning feature + reference (1 in the lab frame, 0 in the rotating frame)."""
        w = site[..., 0] + (1.0 - glob[:, 12:13])                       # (B, N)
        ph = torch.exp(-1j * w[:, None, :] * t[None, :, None])           # (B, T, N)
        one = torch.ones_like(ph)
        u = torch.stack([one, ph], -1)                                    # diagonal of U_i
        rdm1 = rdm1 * u[..., :, None] * u[..., None, :].conj()
        u2 = (u[:, :, :, None, :, None] * u[:, :, None, :, None, :]).flatten(-2)  # diag of U_i (x) U_j
        rdm2 = rdm2 * u2[..., :, None] * u2[..., None, :].conj()
        return rdm1, rdm2


def initial_rdm1(site):
    """Exact initial 1-site states from the Bloch-vector inputs (site[..., 3:6]), basis (g, e),
    same convention as heom_datagen.initial_state: rho = (I + x sx - y sy - z sz)/2 in qutip's matrices."""
    x, y, z = site[..., 3], site[..., 4], site[..., 5]
    r = torch.zeros(*site.shape[:-1], 2, 2, dtype=torch.complex64)
    r[..., 0, 0] = 0.5 * (1 - z); r[..., 1, 1] = 0.5 * (1 + z)
    r[..., 0, 1] = 0.5 * (x + 1j * y); r[..., 1, 0] = 0.5 * (x - 1j * y)
    return r


def ptrace_second(r2):
    """(..., 4, 4) two-qubit -> (..., 2, 2) reduced on the first qubit."""
    return torch.einsum("...ajbj->...ab", r2.reshape(*r2.shape[:-2], 2, 2, 2, 2))
