"""Floating-point implementation of prefix-filtered Gaussian coupling.
The mathematical certificate is for ideal arithmetic; diagnostics are not a proof.
"""
import copy, math
import numpy as np
from scipy.special import log_ndtr
from dpgbdt_lib import Boost


def terms(model, Xd, yd):
    cells = model.cells(Xd, yd)
    ll, c = [], []
    for k, (u, d) in enumerate(cells):
        z = np.asarray(d / model.sig[k], dtype=np.longdouble)
        r = np.asarray((model.Y[k][u]-model.S[k][u])/model.sig[k], dtype=np.longdouble)
        ck = np.sum(z*z, dtype=np.longdouble)
        ll.append(float(-np.sum(r*z, dtype=np.longdouble)-ck/2)); c.append(ck)
    return cells, np.array(ll), np.array(c, dtype=np.longdouble)


def cutoff(c, mu):
    if mu == 0:
        return next((i for i,v in enumerate(c) if v != 0), len(c))
    budget = np.longdouble(mu)**2
    return int(np.searchsorted(np.cumsum(c, dtype=np.longdouble), budget, side='right'))


def log_residual_survival(lp, nu, z):
    a = lp + log_ndtr(nu-z); b = log_ndtr(-z)
    diff = b-a
    if diff < -1e-8:
        return float(a + np.log(-np.expm1(diff)))
    # Cancellation fallback. Work in arbitrary precision, not an artificial shift floor.
    import mpmath as mp
    with mp.workdps(80):
        a1, n1, z1 = map(mp.mpf, map(float, (lp,nu,z)))
        v = mp.exp(a1)*mp.erfc((z1-n1)/mp.sqrt(2))/2 - mp.erfc(z1/mp.sqrt(2))/2
        if v <= 0: return -np.inf
        return float(mp.log(v))


def log_mass(lp, nu):
    if nu == 0: return -np.inf
    if not (nu > 0 and np.isfinite(nu) and np.isfinite(lp)):
        raise FloatingPointError('invalid residual parameters')
    b = nu/2-lp/nu
    return log_residual_survival(lp,nu,b)


def sample_z(lp, nu, rng):
    lo = nu/2-lp/nu; lm = log_mass(lp,nu)
    if not np.isfinite(lm): raise FloatingPointError('unresolved residual mass')
    t = lm + np.log(max(rng.random(), np.nextafter(0.,1.)))
    hi = lo+max(1., abs(lo)*1e-10)
    for _ in range(100):
        if log_residual_survival(lp,nu,hi) <= t: break
        hi = lo+2*(hi-lo)
    else: raise FloatingPointError('residual bracket failed')
    for _ in range(100):
        mid = lo+(hi-lo)/2
        if mid == lo or mid == hi: break
        if log_residual_survival(lp,nu,mid)>t: lo=mid
        else: hi=mid
    return lo+(hi-lo)/2


def stop_weights(ll,c,k0):
    K=len(ll); lp=np.zeros(K+1)
    for k in range(k0,K): lp[k+1]=min(0.,lp[k]+ll[k])
    return lp


def expected_cost(ll,c,w,mu,method):
    k0=cutoff(c,mu); K=len(ll); suffix=np.r_[np.cumsum(w[::-1])[::-1]/sum(w),0.]
    if method=='prefix': return float(suffix[k0])
    if k0==K: return 0.
    if method=='greedy':
        p=1.; v=0.
        for k in range(k0,K):
            a=np.exp(min(0.,ll[k])); v+=p*(1-a)*suffix[k]; p*=a
        return float(v)
    lp=stop_weights(ll,c,k0); p=-np.expm1(lp[K]); v=0.
    for i in range(K-1,k0-1,-1):
        if p==0: break
        if lp[i]==0: h=1.
        else:
            lr=log_mass(lp[i],float(np.sqrt(c[i])))
            h=np.exp(lr-np.logaddexp(np.log(-np.expm1(lp[i])),lr))
        v+=p*h*suffix[i]; p*=1-h
    return float(v)


def unlearn(model,X,y,dels,mu,rng,method='bv'):
    """Full refresh. Returns a fresh model state; input model is not mutated."""
    dels=np.unique(np.atleast_1d(dels)); keep=np.ones(len(y),bool); keep[dels]=False
    cells,ll,c=terms(model,X[dels],y[dels]); K=len(ll); k0=cutoff(c,mu); tau=K; repl=None
    if method=='prefix': tau=k0
    elif method=='greedy':
        for i in range(k0,K):
            if rng.random() < -np.expm1(min(0.,ll[i])):
                tau=i; u,d=cells[i]; sg=model.sig[i]; e=d.ravel()/np.linalg.norm(d)
                z=(model.Y[i][u]-model.S[i][u]).ravel()
                repl=model.Y[i].copy(); repl[u]=(model.S[i][u].ravel()-d.ravel()+z-2*(z@e)*e).reshape(-1,2)
                break
    elif method=='bv':
        lp=stop_weights(ll,c,k0)
        if rng.random() < -np.expm1(lp[K]):
            for i in range(K-1,k0-1,-1):
                if lp[i]==0: h=1.
                else:
                    lr=log_mass(lp[i],float(np.sqrt(c[i])))
                    h=np.exp(lr-np.logaddexp(np.log(-np.expm1(lp[i])),lr))
                if rng.random()<h:
                    tau=i; break
            if tau==K: raise FloatingPointError('backward scan failed')
            u,d=cells[tau]; sg=model.sig[tau]; nu=float(np.sqrt(c[tau]))
            if nu==0: raise FloatingPointError('zero-shift residual branch')
            z=sample_z(lp[tau],nu,rng); e=-d.ravel()/np.linalg.norm(d)
            w=rng.standard_normal(e.size); w-=(w@e)*e
            repl=model.S[tau]+sg*rng.standard_normal(model.S[tau].shape)
            repl[u]=(model.S[tau][u].ravel()+sg*(z*e+w)).reshape(-1,2)
    else: raise ValueError(method)
    m=copy.copy(model); m.feat=model.feat.copy(); m.thr=model.thr.copy(); m.V=model.V.copy()
    m.S=[s.copy() for s in model.S]; m.Y=list(model.Y); m.Zs=list(model.Zs); m.sig=list(model.sig)
    # Remove deleted contributions from every retained release. Replay recomputes any
    # retained releases within the partial block; subsequent noise is fresh.
    for i in range(tau):
        u,d=cells[i]; m.S[i][u]-=d
    if tau<K:
        prefix=list(model.Y[:tau]);
        if repl is not None: prefix.append(repl)
        for i in range(tau,K): m.Zs[i]=rng.standard_normal(model.Y[i].shape)
        b=tau//model.steps_per_block()
        if getattr(model,'cache_on',False):
            m._Fc_resume=model.Fc[keep].copy()
            m.fit(X[keep],y[keep],prefix=prefix,start_block=b,F0=model.Fc[keep,b])
        else:
            m.fit(X[keep],y[keep],prefix=prefix,cache=True)
    else:
        if getattr(model,'cache_on',False): m.Fc=model.Fc[keep].copy()
        m.Ftrain=model.Ftrain[keep].copy()
    if hasattr(m,'_Fc_resume'): del m._Fc_resume
    if not m.cache_on and hasattr(m,'Fc'): del m.Fc
    # Canonical retained standardized residuals for later state refresh.
    m.Zs=[(v-s)/sg for v,s,sg in zip(m.Y,m.S,m.sig)]
    w=model.weights()
    return m, dict(cost=float(w[tau:].sum()/w.sum()),tau=tau,k0=k0,K=K,recomputed=int(tau<K))


def state_bytes(model):
    seen=set(); total=0
    def visit(x):
        nonlocal total
        if isinstance(x,np.ndarray):
            root=x
            while isinstance(root.base,np.ndarray): root=root.base
            if id(root) not in seen: seen.add(id(root)); total+=root.nbytes
        elif isinstance(x,(list,tuple)):
            for a in x: visit(a)
    for x in vars(model).values(): visit(x)
    return total


def validate_state(model,X,y):
    r=copy.copy(model); r.feat=model.feat.copy(); r.thr=model.thr.copy(); r.Zs=list(model.Zs)
    r.fit(X,y,prefix=model.Y,cache=False)
    return max(float(np.max(np.abs(a-b))) for a,b in zip(model.S,r.S)), float(np.max(np.abs(model.Ftrain-r.Ftrain)))
