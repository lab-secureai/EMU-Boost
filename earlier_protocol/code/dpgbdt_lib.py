"""Five tabular binary datasets, binned: numeric (>12 distinct values) -> 16 quantile bins (treated as public),
others -> categorical codes. Fixed 70/15/15 split."""
import os, numpy as np, pandas as pd
from functools import lru_cache

D = os.environ.get('DPGBDT_DATA', './data/').rstrip('/') + '/'


def _adult():
    cols = ['age', 'workclass', 'fnlwgt', 'education', 'education-num', 'marital', 'occupation', 'relationship',
            'race', 'sex', 'cap-gain', 'cap-loss', 'hours', 'country', 'y']
    df = pd.read_csv(D + 'adult-all.csv', header=None, names=cols, skipinitialspace=True)
    y = df.pop('y').str.strip().str.startswith('>50K').astype(int).values
    df = df.drop(columns=['fnlwgt', 'education'])
    df['education-num'] = df['education-num'].astype(str)  # keep Y19 convention-ish: ordinal as categorical ok
    return df, y


def _bank():
    df = pd.read_csv(D + 'banking.csv')
    y = df.pop('y').values.astype(int)
    return df.drop(columns=['duration']), y   # duration leaks the label


def _german():
    df = pd.read_csv(D + 'credit.csv')
    y = (df.pop('default').values == 2).astype(int)
    return df, y


def _cscore():
    df = pd.read_csv(D + 'CreditScoring.csv')
    df = df[df['Status'] != 0]
    y = (df.pop('Status').values == 2).astype(int)
    return df, y


def _telco():
    df = pd.read_csv(D + 'Telco-Customer-Churn.csv')
    y = (df.pop('Churn').values == 'Yes').astype(int)
    df = df.drop(columns=['customerID'])
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    return df, y


LOADERS = dict(adult=_adult, bank=_bank, german=_german, cscore=_cscore, telco=_telco)


def load(name, seed=0, nbins=16):
    df, y = LOADERS[name]()
    Xs, card, iscat = [], [], []
    for c in df.columns:
        v = df[c]
        if pd.api.types.is_numeric_dtype(v) and v.nunique() > 12:
            v = v.values.astype(float)
            qs = np.unique(np.quantile(v, np.linspace(0, 1, nbins + 1)[1:-1]))
            Xs.append(np.searchsorted(qs, v, side='right')); card.append(len(qs) + 1); iscat.append(False)
        else:
            codes, uniq = pd.factorize(v.astype(str))
            Xs.append(codes); card.append(len(uniq)); iscat.append(True)
    X = np.stack(Xs, 1).astype(np.int16)
    keep = np.array(card) > 1
    X, card, iscat = X[:, keep], np.array(card)[keep], np.array(iscat)[keep]
    p = np.random.default_rng(seed).permutation(len(y)); n = len(y); a, b = int(.7 * n), int(.85 * n)
    tr, va, te = p[:a], p[a:b], p[b:]
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te]), card, iscat




@lru_cache(maxsize=None)
def load_cached(name):
    return load(name)


"""DP-GBDT as a sequence of Gaussian release steps + certified unlearning (filter-gated coupling).

Modes
  RT : random (data-independent) trees; one release step per block = leaf stats of the B trees.
  HS : learned splits from noisy gradient histograms (Maddock et al. style); per block, D split steps
       (level l of all B trees jointly: (G,4H) per tree x node x feature-bin) + 1 leaf step.
Blocks: the B trees of a block are all fitted to the gradients at the block start (Y24 trick).
Privacy (add/remove, exact GDP): mu^2 = sum_steps sens_k^2 / sigma_k^2 with
  leaf step sens^2 = B * SENS^2, split step sens^2 = B * d_f * SENS^2,  SENS = sup|(g,4h)| = 1.13409.
"""
import numpy as np, copy
from scipy.stats import norm
from scipy.optimize import brentq

SENS = 1.13409


def eps_to_mu(eps, delta=1e-5):
    if eps == np.inf: return np.inf
    f = lambda mu: norm.cdf(-eps / mu + mu / 2) - np.exp(eps) * norm.cdf(-eps / mu - mu / 2) - delta
    return brentq(f, 1e-4, 80)


def mu_to_eps(mu, delta=1e-5):
    if mu <= 1e-9: return 0.0
    f = lambda e: norm.cdf(-e / mu + mu / 2) - np.exp(e) * norm.cdf(-e / mu - mu / 2) - delta
    return brentq(f, 0, 500) if f(0) > 0 else 0.0


def sigmoid(z): return 1 / (1 + np.exp(-z))


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)


class Boost:
    def __init__(self, card, iscat, T=100, depth=3, lam=100., eta=0.3, mu=1.0, B=1, mode='RT', rho=0.3, seed=0):
        assert T % B == 0
        self.card, self.iscat = np.asarray(card), np.asarray(iscat)
        self.T, self.D, self.lam, self.eta, self.mu, self.B, self.mode, self.rho = T, depth, lam, eta, mu, B, mode, rho
        self.L, self.nn = 2 ** depth, 2 ** depth - 1
        self.df = len(card); self.TB = int(self.card.sum())
        self.off = np.concatenate([[0], np.cumsum(self.card)[:-1]]).astype(np.int64)
        if mu == np.inf:
            self.sig_l = self.sig_s = 0.
        elif mode == 'RT':
            self.sig_l = SENS * np.sqrt(T) / mu; self.sig_s = None
        else:
            self.sig_s = SENS * np.sqrt(T * depth * self.df / (rho * mu ** 2))
            self.sig_l = SENS * np.sqrt(T / ((1 - rho) * mu ** 2))
        self.rng = np.random.default_rng(seed)
        self.feat = np.zeros((T, self.nn), np.int64); self.thr = np.zeros((T, self.nn), np.int64)
        if mode == 'RT':
            self.feat = self.rng.integers(0, self.df, size=(T, self.nn))
            u = self.rng.random((T, self.nn))
            c = self.card[self.feat]
            self.thr = np.floor(u * (c - (~self.iscat[self.feat]).astype(int))).astype(np.int64)
        self.Zs = None

    # ---------- structure helpers ----------
    def _right(self, xv, f, t):
        return np.where(self.iscat[f], xv == t, xv > t)

    def route(self, X, trees):
        """leaf index (n, len(trees)) for given tree ids."""
        n = X.shape[0]; tr = np.asarray(trees)
        heap = np.zeros((n, len(tr)), np.int64)
        for _ in range(self.D):
            f = self.feat[tr[None, :], heap]; t = self.thr[tr[None, :], heap]
            xv = X[np.arange(n)[:, None], f]
            heap = 2 * heap + 1 + self._right(xv, f, t)
        return heap - self.nn

    def leaf_value(self, Y):
        G, H = Y[..., 0], np.maximum(Y[..., 1] / 4, 0)
        return -self.eta * G / (H + self.lam)

    def _choose_splits(self, Yl, l, t0):
        """Yl: (B, 2^l, TB, 2) noisy hist -> set feat/thr for heap nodes of level l in trees t0..t0+B-1."""
        B, nl = Yl.shape[0], Yl.shape[1]
        G, H = Yl[..., 0], Yl[..., 1] / 4
        best = np.full((B, nl), -np.inf); bf = np.zeros((B, nl), np.int64); bt = np.zeros((B, nl), np.int64)
        lam = self.lam
        for f in range(self.df):
            sl = slice(self.off[f], self.off[f] + self.card[f])
            Gf, Hf = G[..., sl], H[..., sl]
            Gt, Ht = Gf.sum(-1, keepdims=True), np.maximum(Hf.sum(-1, keepdims=True), 0)
            if self.iscat[f]:
                GR, HR = Gf, np.maximum(Hf, 0)
            else:
                GR = Gt - np.cumsum(Gf, -1)[..., :-1]; HR = np.maximum(Ht - np.cumsum(Hf, -1)[..., :-1], 0)
            GL, HL = Gt - GR, np.maximum(Ht - HR, 0)
            gain = GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - Gt ** 2 / (Ht + lam)
            if gain.shape[-1] == 0: continue
            a = gain.argmax(-1); g = np.take_along_axis(gain, a[..., None], -1)[..., 0]
            upd = g > best
            best[upd] = g[upd]; bf[upd] = f; bt[upd] = a[upd]
        heap = (2 ** l - 1) + np.arange(nl)
        for j in range(B):
            self.feat[t0 + j, heap] = bf[j]; self.thr[t0 + j, heap] = bt[j]

    def steps_per_block(self):
        return (self.D if self.mode == 'HS' else 0) + 1

    def step_weight(self, k):
        """relative data-pass work of step k (for cost accounting)."""
        spb = self.steps_per_block(); kk = k % spb
        return self.df if (self.mode == 'HS' and kk < self.D) else 1

    # ---------- training (optionally replaying a released prefix) ----------
    def fit(self, X, y, prefix=None, start_block=0, F0=None, cache=True):
        """Train (or resume). prefix: released Y to replay for the first len(prefix) steps.
        start_block>0: keep steps/trees of blocks < start_block from the current model and start from
        per-point scores F0 (cached F at that block start) -> cost only of the remaining blocks."""
        T, B, D, L = self.T, self.B, self.D, self.L
        n = len(y); nb = T // B; spb = self.steps_per_block()
        first = self.Zs is None
        if first: self.Zs = []
        k = start_block * spb
        if start_block == 0:
            self.S, self.Y, self.sig = [], [], []
            self.V = np.zeros((T, L)); F = np.zeros(n)
        else:
            self.S, self.Y, self.sig = self.S[:k], self.Y[:k], self.sig[:k]
            self.V = self.V.copy(); F = F0.copy()
        self.cache_on = cache and n * nb <= 1.5e7
        if self.cache_on:
            Fc = np.zeros((n, nb)) if start_block == 0 else self.Fc_new(n, nb)
        jj = np.arange(B)
        for b in range(start_block, nb):
            if self.cache_on: Fc[:, b] = F
            t0 = b * B; trees = np.arange(t0, t0 + B)
            p = sigmoid(F); g = p - y; h4 = 4 * p * (1 - p)
            if self.mode == 'HS':
                node = np.zeros((n, B), np.int64); heap = np.zeros((n, B), np.int64)
                xb = (X.astype(np.int64) + self.off[None, :])          # (n, df) global bin ids
                for l in range(D):
                    nl = 2 ** l; ncell = B * nl * self.TB
                    cell = ((jj[None, :] * nl + node)[:, :, None] * self.TB + xb[:, None, :]).reshape(-1)
                    w_g = np.repeat(g, B * self.df); w_h = np.repeat(h4, B * self.df)
                    S = np.stack([np.bincount(cell, w_g, ncell), np.bincount(cell, w_h, ncell)], 1)
                    if first: self.Zs.append(self.rng.standard_normal((ncell, 2)))
                    Y = prefix[k] if (prefix is not None and k < len(prefix)) else S + self.sig_s * self.Zs[k]
                    self.S.append(S); self.Y.append(Y); self.sig.append(self.sig_s); k += 1
                    self._choose_splits(Y.reshape(B, nl, self.TB, 2), l, t0)
                    f = self.feat[trees[None, :], heap]; t = self.thr[trees[None, :], heap]
                    xv = X[np.arange(n)[:, None], f]
                    r = self._right(xv, f, t).astype(np.int64)
                    node = 2 * node + r; heap = 2 * heap + 1 + r
                leaf = heap - self.nn
            else:
                leaf = self.route(X, trees)
            ncell = B * L
            cell = (jj[None, :] * L + leaf).reshape(-1)
            w_g = np.repeat(g, B); w_h = np.repeat(h4, B)
            S = np.stack([np.bincount(cell, w_g, ncell), np.bincount(cell, w_h, ncell)], 1)
            if first: self.Zs.append(self.rng.standard_normal((ncell, 2)))
            Y = prefix[k] if (prefix is not None and k < len(prefix)) else S + self.sig_l * self.Zs[k]
            self.S.append(S); self.Y.append(Y); self.sig.append(self.sig_l); k += 1
            self.V[trees] = self.leaf_value(Y.reshape(B, L, 2))
            F += self.V[trees[None, :], leaf].sum(1)
        if self.cache_on: self.Fc = Fc
        self.Ftrain = F
        return self

    def Fc_new(self, n, nb):
        return self._Fc_resume

    def train_score(self):
        return self.Ftrain

    def decision(self, X):
        lv = self.route(X, np.arange(self.T))
        return self.V[np.arange(self.T)[None, :], lv].sum(1)

    # ---------- deletion analysis ----------
    def cells(self, Xd, yd):
        """For a set of points (rows Xd, labels yd), along the released history:
        per step -> (unique cell ids, summed shift (m,2)). Also returns per-point list for diagnostics."""
        T, B, D, L = self.T, self.B, self.D, self.L
        m = len(yd); Fu = np.zeros(m); out = []
        jj = np.arange(B)
        for b in range(T // B):
            t0 = b * B; trees = np.arange(t0, t0 + B)
            p = sigmoid(Fu); s = np.stack([p - yd, 4 * p * (1 - p)], 1)        # (m,2)
            if self.mode == 'HS':
                node = np.zeros((m, B), np.int64); heap = np.zeros((m, B), np.int64)
                xb = Xd.astype(np.int64) + self.off[None, :]
                for l in range(D):
                    nl = 2 ** l
                    c = ((jj[None, :] * nl + node)[:, :, None] * self.TB + xb[:, None, :]).reshape(m, -1)
                    out.append(self._agg(c, s))
                    f = self.feat[trees[None, :], heap]; t = self.thr[trees[None, :], heap]
                    xv = Xd[np.arange(m)[:, None], f]
                    r = self._right(xv, f, t).astype(np.int64)
                    node = 2 * node + r; heap = 2 * heap + 1 + r
                leaf = heap - self.nn
            else:
                leaf = self.route(Xd, trees)
            out.append(self._agg(jj[None, :] * L + leaf, s))
            Fu += self.V[trees[None, :], leaf].sum(1)
        return out

    @staticmethod
    def _agg(c, s):
        cf = c.reshape(-1); vals = np.repeat(s, c.shape[1], axis=0)
        u, inv = np.unique(cf, return_inverse=True)
        d = np.zeros((len(u), 2)); np.add.at(d, inv, vals)
        return u, d

    def step_probs(self, cl):
        """acceptance probs a_k and charges c_k for the shift list cl (state C, shared history)."""
        a, c = [], []
        for k, (u, d) in enumerate(cl):
            y = self.Y[k][u]; mo = self.S[k][u]; s2 = self.sig[k] ** 2
            logr = (np.sum((y - mo) ** 2) - np.sum((y - mo + d) ** 2)) / (2 * s2)
            a.append(np.exp(min(0., logr))); c.append(np.sum(d ** 2) / s2)
        return np.array(a), np.array(c)

    def weights(self):
        return np.array([self.step_weight(k) for k in range(len(self.Y))], float)


def cost_filter(a, c, w, muU2):
    """greedy GDP-filter policy: P(no recompute), E[cost] (fraction of total work), #charged steps."""
    W = w.sum(); suf = np.cumsum(w[::-1])[::-1] / W
    rem = muU2; surv = 1.; ec = 0.; nch = 0
    for k in range(len(a)):
        if c[k] <= rem + 1e-15:
            rem -= c[k]; nch += 1
        else:
            ec += surv * (1 - a[k]) * suf[k]; surv *= a[k]
    return surv, ec, nch



# ======================================================================================
# Deletion analysis along the released (old) path, for many single points at once.
# ======================================================================================
def point_terms(model, Xd, yd):
    """For m points: per step log-likelihood ratio log lambda_k = log q/p (Y_k | h) (q = without the point),
    and charge c_k = |d_k|^2 / sigma_k^2 (delta_k = sqrt(c_k)). Shapes (m, K)."""
    T, B, D, L = model.T, model.B, model.D, model.L
    m = len(yd); Fu = np.zeros(m); LL, C = [], []
    jj = np.arange(B); k = 0
    def acc(cells, s):
        nonlocal k
        y = model.Y[k][cells]; mo = model.S[k][cells]; s2 = model.sig[k] ** 2
        r = y - mo
        LL.append((np.sum(r ** 2, (1, 2)) - np.sum((r + s[:, None, :]) ** 2, (1, 2))) / (2 * s2))
        C.append(cells.shape[1] * np.sum(s ** 2, 1) / s2); k += 1
    for b in range(T // B):
        t0 = b * B; trees = np.arange(t0, t0 + B)
        p = sigmoid(Fu); s = np.stack([p - yd, 4 * p * (1 - p)], 1)
        if model.mode == 'HS':
            node = np.zeros((m, B), np.int64); heap = np.zeros((m, B), np.int64)
            xb = Xd.astype(np.int64) + model.off[None, :]
            for l in range(D):
                nl = 2 ** l
                acc(((jj[None, :] * nl + node)[:, :, None] * model.TB + xb[:, None, :]).reshape(m, -1), s)
                f = model.feat[trees[None, :], heap]; t = model.thr[trees[None, :], heap]
                xv = Xd[np.arange(m)[:, None], f]
                r = model._right(xv, f, t).astype(np.int64)
                node = 2 * node + r; heap = 2 * heap + 1 + r
            leaf = heap - model.nn
        else:
            leaf = model.route(Xd, trees)
        acc(jj[None, :] * L + leaf, s)
        Fu += model.V[trees[None, :], leaf].sum(1)
    return np.array(LL).T, np.array(C).T


def point_probs(model, Xd, yd):   # backward compatible: (accept probs of per-step coupling, charges)
    LL, C = point_terms(model, Xd, yd)
    return np.exp(np.minimum(0., LL)), C


def _prefix_k0(c, muU2):
    return int(np.searchsorted(np.cumsum(c), muU2 + 1e-15, side='right'))


def residual_mass(lpt, delta):
    """rho = int (pt*q - p)_+ for p = N(0,1), q = N(delta,1) along the shift direction; pt = exp(lpt) <= 1."""
    delta = np.maximum(delta, 1e-12)
    zs = delta / 2 - lpt / delta
    a = lpt + norm.logsf(zs - delta); b = norm.logsf(zs)
    return np.exp(a) * (-np.expm1(np.minimum(b - a, 0.)))


def bv_stop_probs(LL, C):
    """Block verification (Sun et al. 2024) on a sequence of Gaussian steps.
    LL: log lambda_k along the old path, C: delta_k^2. Returns (P[tau = m], P[tau = i] for i < m)."""
    m = len(LL)
    lpt = np.zeros(m + 1)                      # capped weights in log: lpt_i = min(0, lpt_{i-1} + LL_i)
    for i in range(m):
        lpt[i + 1] = min(0., lpt[i] + LL[i])
    pfull = np.exp(lpt[m])
    rho = residual_mass(lpt[:m], np.sqrt(C))   # rho_i uses step i (0-indexed) as the "next" step
    pt = np.exp(lpt[:m])
    h = np.where(lpt[:m] >= 0, 1.0, rho / np.maximum(1 - pt + rho, 1e-300))
    surv = np.concatenate([np.cumprod((1 - h)[::-1])[::-1][1:], [1.0]])   # prod_{j>i} (1-h_j)
    ptau = (1 - pfull) * h * surv
    return pfull, ptau


def cost_policy(LL, C, w, muU2, method):
    """Exact expected cost (fraction of a retrain) and P(no recompute) for one deletion request.
    method 'bv': prefix GDP filter (k0 steps kept) + block verification on the suffix.
    method 'greedy': prefix GDP filter + per-step maximal coupling (Ullah et al. 2021) on the suffix.
    muU2 = 0 gives exact unlearning."""
    W = w.sum(); suf = np.cumsum(w[::-1])[::-1] / W
    k0 = _prefix_k0(C, muU2)
    if k0 >= len(LL): return 1.0, 0.0
    LLs, Cs = LL[k0:], C[k0:]
    if method == 'bv':
        pfull, ptau = bv_stop_probs(LLs, Cs)
        return pfull, float(np.sum(ptau * suf[k0:]))
    a = np.exp(np.minimum(0., LLs)); surv = np.concatenate([[1.], np.cumprod(a)[:-1]])
    return float(np.prod(a)), float(np.sum(surv * (1 - a) * suf[k0:]))


def tv_joint_lb(LL):
    """single-path estimate of TV(P,Q) contribution: 1 - min(1, Lambda_n) (its mean over paths = TV)."""
    return 1 - np.exp(min(0., LL.sum()))


# ======================================================================================
# Real deletion (used for exactness tests, audits and wall-clock timing)
# ======================================================================================
def _sample_residual_z(lpt, delta, rng):
    """sample z from density proportional to (pt*phi(z-delta) - phi(z))_+ by bisection on the survival fn."""
    zs = delta / 2 - lpt / delta
    S = lambda z: np.exp(lpt + norm.logsf(z - delta)) - np.exp(norm.logsf(z))
    tot = S(zs); target = rng.random() * tot
    lo, hi = zs, zs + 1.0
    while S(hi) > target: hi = hi + 2 * (hi - zs) + 1
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if S(mid) > target: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)


def unlearn(model, X, y, dels, muU, rng, method='bv', update_stats=True):
    """Delete rows `dels` (one point or a batch). Prefix GDP filter (budget muU^2) then
    'bv' block verification or 'greedy' per-step reflection coupling on the suffix.
    Returns (new model, info). Cost = fraction of retraining work actually recomputed."""
    dels = np.atleast_1d(dels)
    cl = model.cells(X[dels], y[dels])
    K = len(cl); LL = np.zeros(K); C = np.zeros(K)
    for k, (u, d) in enumerate(cl):
        s2 = model.sig[k] ** 2; r = model.Y[k][u] - model.S[k][u]
        LL[k] = (np.sum(r ** 2) - np.sum((r + d) ** 2)) / (2 * s2); C[k] = np.sum(d ** 2) / s2
    k0 = _prefix_k0(C, muU ** 2)
    kstar = None; newYk = None
    if method == 'bv':
        if k0 < K:
            LLs, Cs = LL[k0:], C[k0:]
            lpt = np.zeros(len(LLs) + 1)
            for i in range(len(LLs)): lpt[i + 1] = min(0., lpt[i] + LLs[i])
            if rng.random() >= np.exp(lpt[-1]):
                for i in range(len(LLs) - 1, -1, -1):
                    if lpt[i] >= 0: hi_ = 1.0
                    else:
                        rho = residual_mass(np.array([lpt[i]]), np.array([np.sqrt(Cs[i])]))[0]
                        hi_ = rho / max(1 - np.exp(lpt[i]) + rho, 1e-300)
                    if rng.random() < hi_:
                        kstar = k0 + i; break
                # residual sample for step kstar
                u, d = cl[kstar]; s2 = model.sig[kstar] ** 2; sg = np.sqrt(s2)
                delta = np.sqrt(C[kstar]); lp = lpt[kstar - k0]
                z = _sample_residual_z(lp, delta, rng)
                e = -(d.reshape(-1)) / np.linalg.norm(d)                   # unit vector from p-mean to q-mean
                w = rng.standard_normal(e.size); w -= (w @ e) * e          # fresh orthogonal part
                mo = model.S[kstar][u].reshape(-1)
                newYk = model.S[kstar] + sg * rng.standard_normal(model.S[kstar].shape)   # fresh noise elsewhere
                newYk[u] = (mo + sg * (z * e + w)).reshape(-1, 2)
    else:  # greedy per-step coupling on the suffix
        for k in range(k0, K):
            if np.log(rng.random()) < min(0., LL[k]): continue
            u, d = cl[k]; s2 = model.sig[k] ** 2
            yv = model.Y[k][u]; mo = model.S[k][u]; mn = mo - d
            ee = d.reshape(-1) / np.linalg.norm(d); z = (yv - mo).reshape(-1)
            newYk = model.Y[k].copy(); newYk[u] = (mn.reshape(-1) + z - 2 * (z @ ee) * ee).reshape(-1, 2)
            kstar = k; break
    keep = np.ones(len(y), bool); keep[dels] = False
    m2 = copy.copy(model)
    m2.feat, m2.thr = model.feat.copy(), model.thr.copy()
    m2.Y = list(model.Y); m2.sig = list(model.sig); m2.Zs = list(model.Zs)
    if update_stats:                                # stored exact stats now exclude the deleted rows
        m2.S = [S.copy() for S in model.S]
        for k, (u, d) in enumerate(cl):
            if kstar is None or k < kstar: m2.S[k][u] -= d
    else:
        m2.S = list(model.S)                        # (timing mode: skip bookkeeping for later deletions)
    if kstar is None:
        if update_stats:
            if getattr(model, 'cache_on', False): m2.Fc = model.Fc[keep]
            m2.Ftrain = model.Ftrain[keep]
        return m2, dict(cost=0., kstar=None, k0=k0, K=K)
    m2.V = model.V.copy()
    spb = model.steps_per_block(); bstar = kstar // spb
    for k in range(kstar + 1, K):                    # fresh noise after the redrawn step
        m2.Zs[k] = rng.standard_normal(model.Zs[k].shape)
    prefix = list(model.Y[:kstar]) + [newYk]
    if getattr(model, 'cache_on', False):
        m2._Fc_resume = model.Fc[keep].copy()
        m2.fit(X[keep], y[keep], prefix=prefix, start_block=bstar, F0=model.Fc[keep, bstar])
    else:
        m2.fit(X[keep], y[keep], prefix=prefix)
    w = model.weights(); cost = w[kstar:].sum() / w.sum()
    return m2, dict(cost=cost, kstar=kstar, k0=k0, K=K)
