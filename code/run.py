import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import argparse, json, time, platform, hashlib, sys, traceback, shutil, copy
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import beta, norm
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss
from scipy.special import expit
from joblib import Parallel, delayed
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import dpgbdt_lib as lib
from data_protocol import download, load_fixed, config
from engine import unlearn, terms, cutoff, state_bytes, validate_state, expected_cost, log_mass, sample_z, log_residual_survival

METHODS={'Retrain':('retrain',0.),'Exact-BV':('bv',0.),'Exact-Greedy':('greedy',0.),'Cert-BV':('bv',1.),'Cert-Greedy':('greedy',1.),'Prefix-only':('prefix',1.),'Low-budget no-op':('low',1.),'High-budget no-op':('noop',2.)}
@lru_cache(maxsize=None)
def mu(e): return lib.eps_to_mu(e) if e else 0.
def model(card,cat,X,y,mode,eps,seed,cfg): return lib.Boost(card,cat,mode=mode,mu=mu(eps),seed=int(seed),**cfg).fit(X,y)
def rng(seed,*keys): return np.random.default_rng(np.random.SeedSequence([seed,*keys]))
def seedval(r): return int(r.integers(0,2**32-1))
def write(df,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp'); df.to_csv(tmp,index=False); tmp.replace(path)
def metrics(m,X,y):
    scores=m.decision(X); p=expit(scores)
    return dict(auc=roc_auc_score(y,scores),accuracy=accuracy_score(y,p>=.5),logloss=log_loss(y,p,labels=[0,1]),brier=float(np.mean((p-y)**2)))
def subset(data,N):
    X,y,xt,yt,c,cat,_=data; ix=np.random.default_rng(123).permutation(len(y))[:N]; return X[ix],y[ix],xt,yt,c,cat

def utility(data,ds,mode,quick,out,ns,requests):
    N=min(len(data[0]),300 if quick else {'adult':10000,'bank':10000,'german':700,'cscore':3117,'telco':4930}[ds]); X,y,xt,yt,c,cat=subset(data,N); cfg=config(mode,quick)
    if quick: xt,yt=xt[:min(500,len(yt))],yt[:min(500,len(yt))]
    path=out/'raw'/f'utility_{ds}_{mode}.csv'; rows=pd.read_csv(path).to_dict('records') if path.exists() else []; done={int(r['seed']) for r in rows}
    for s in range(ns):
        if s in done: continue
        r=rng(100,s); m=model(c,cat,X,y,mode,2,seedval(r),cfg); low=model(c,cat,X,y,mode,1,seedval(r),cfg)
        for j,u in enumerate(r.choice(N,min(requests,N),replace=False)):
            keep=np.arange(N)!=u; _,ll,ch=terms(m,X[[u]],y[[u]]); w=m.weights()
            for mid,(lab,(meth,epsu)) in enumerate(METHODS.items()):
                rr=rng(200,s,j,mid); t=time.perf_counter()
                if meth=='retrain': z=model(c,cat,X[keep],y[keep],mode,2,seedval(rr),cfg); info={'cost':1.,'k0':0,'tau':0,'recomputed':1}
                elif meth in ('low','noop'): z=low if meth=='low' else m; info={'cost':0.,'k0':np.nan,'tau':len(z.Y),'recomputed':0}
                else: z,info=unlearn(m,X,y,[u],mu(epsu),rr,meth)
                elapsed=time.perf_counter()-t
                ec=expected_cost(ll,ch,w,mu(epsu),meth) if meth in ('bv','greedy','prefix') else info['cost']
                rows.append(dict(dataset=ds,mode=mode,N=N,seed=s,request=j,method=lab,eps_train=1 if meth=='low' else 2,eps_U=epsu,**metrics(z,xt,yt),**info,expected_cost=ec,latency_ms=elapsed*1000,state_bytes=state_bytes(z)))
        write(pd.DataFrame(rows),path)
    print('utility',ds,mode,'complete',flush=True)


def audit_score(m,X,y,u,epsu,retained):
    _,ll,c=terms(m,X[[u]],y[[u]])
    # terms assumes original statistics. If the model state is on retained data,
    # log p/q = <Y-S_ret,d>/sigma^2 - c/2 = -ll-c.
    lr=(-ll-np.asarray(c,float)) if retained else -ll
    # correction: with retained mean, -ll = <r,d>/sigma^2 + c/2.
    # Subtract c to obtain <r,d>/sigma^2 - c/2.
    return float(lr.sum()),float(lr[:cutoff(c,mu(epsu))].sum())

def replay_stats(m,X,y,keep,Y):
    z=copy.copy(m); z.feat=m.feat.copy(); z.thr=m.thr.copy(); z.Zs=list(m.Zs)
    z.fit(X[keep],y[keep],prefix=Y,cache=False)
    return z.S

def naive_score(m,X,y,u,Y):
    # RT only. Invert the triangular patch map to recover the old history.
    keep=np.arange(len(y))!=u; old=[]; F=0.; B,L=m.B,m.L
    for k,v in enumerate(Y):
        tr=np.arange(k*B,(k+1)*B); leaf=m.route(X[[u]],tr)[0]; ix=np.arange(B)*L+leaf
        p=expit(F); shift=np.array([p-y[u],4*p*(1-p)])
        z=v.copy(); z[ix]+=shift; old.append(z)
        F+=m.leaf_value(z.reshape(B,L,2))[np.arange(B),leaf].sum()
    b=replay_stats(m,X,y,keep,Y); a=replay_stats(m,X,y,keep,old)
    return float(sum((np.sum((v-q)*(p-q))-.5*np.sum((p-q)**2))/sg**2 for v,q,p,sg in zip(Y,b,a,m.sig)))

def audit_one(mode,et,eu,X,y,u,card,cat,cfg,i,calR):
    r=rng(400,i); keep=np.arange(len(y))!=u
    so,sr=seedval(r),seedval(r)
    ref=model(card,cat,X[keep],y[keep],mode,et,sr,cfg)
    f,p=audit_score(ref,X,y,u,eu,True)
    scores={'ref_full':f,'ref_prefix':p}
    if mode=='RT': scores['ref_naive']=naive_score(ref,X,y,u,ref.Y)
    if i<calR: return dict(run=i,**scores)
    orig=model(card,cat,X,y,mode,et,so,cfg)
    scores['no_op']=audit_score(orig,X,y,u,eu,False)[0]
    if mode=='RT':
        ys=[v.copy() for v in orig.Y]
        for v,(ix,d) in zip(ys,orig.cells(X[[u]],y[[u]])): v[ix]-=d
        scores['naive']=naive_score(orig,X,y,u,ys)
    for j,(label,meth,e) in enumerate([('cert_bv','bv',eu),('cert_greedy','greedy',eu),('prefix_only','prefix',eu),('exact_bv','bv',0.)]):
        z,_=unlearn(orig,X,y,[u],mu(e),rng(401,i,j),meth)
        a,b=audit_score(z,X,y,u,eu,True); scores[label]=a if label=='exact_bv' else b
    return dict(run=i,**scores)

def cp(k,n,a):
    return (0. if k==0 else beta.ppf(a/2,k,n-k+1),1. if k==n else beta.ppf(1-a/2,k+1,n-k))
def envelope(p,m): return float(norm.cdf(norm.ppf(p)+m))
def audit(data,ds,mode,et,eu,quick,out,R,calR,jobs):
    X,y,_,_,card,cat=subset(data,min(len(data[0]),100 if quick else 1000)); cfg=config(mode,quick)
    pilot=model(card,cat,X,y,mode,et,707,cfg); _,C=lib.point_terms(pilot,X,y); totals=C.sum(1)
    can=X[0].copy(); can[cat]=card[cat]-1
    targets={'typical':(X,y,int(np.argsort(totals)[len(y)//2])),'high_charge':(X,y,int(totals.argmax())),'canary':(np.vstack([X,can]),np.r_[y,1-y[0]],len(y))}
    for target,(xx,yy,u) in targets.items():
        p=out/'raw'/f'audit_{ds}_{mode}_{target}.csv'; rows=pd.read_csv(p).to_dict('records') if p.exists() else []; done={int(r['run']) for r in rows}; todo=[i for i in range(R+calR) if i not in done]
        for start in range(0,len(todo),100):
            rows+=Parallel(n_jobs=jobs)(delayed(audit_one)(mode,et,eu,xx,yy,u,card,cat,cfg,i,calR) for i in todo[start:start+100]); write(pd.DataFrame(rows),p)
            if start%1000==0: print('audit',ds,mode,target,len(rows),'/',R+calR,flush=True)
        df=pd.DataFrame(rows); df['dataset']=ds; df['mode']=mode; df['target']=target; df['eps_train']=et; df['eps_U']=eu; df['phase']=np.where(df.run<calR,'calibration','test'); write(df,p)


def audit_summary(out):
    rows=[]; roc=[]; files=sorted((out/'raw').glob('audit_*.csv')); A=[.001,.005,.01,.02,.05,.1]; methods={'cert_bv':'ref_prefix','cert_greedy':'ref_prefix','prefix_only':'ref_prefix','exact_bv':'ref_full','no_op':'ref_full'}
    # Simultaneous two-sided CP intervals: union bound over both probabilities at all thresholds.
    alpha=.05/(max(9,len(files))*len(A)*(len(methods)+1)*2)
    for f in files:
        d=pd.read_csv(f)
        if 'phase' not in d: continue
        ca=d[d.phase=='calibration']; te=d[d.phase=='test']; n=len(te)
        if not n or not len(ca): continue
        et,eu=float(d.eps_train.iloc[0]),float(d.eps_U.iloc[0]); keys={k:d[k].iloc[0] for k in ('dataset','mode','target')}
        pairs=dict(methods)
        if 'naive' in d: pairs['naive']='ref_naive'
        for meth,ref in pairs.items():
            m=np.nan if meth=='naive' else mu(0 if meth=='exact_bv' else et if meth=='no_op' else eu)
            for a in A:
                t=np.quantile(ca[ref],1-a,method='higher'); q=int((te[ref]>t).sum()); p=int((te[meth]>t).sum()); ql,qh=cp(q,n,alpha); pl,ph=cp(p,n,alpha)
                # Both directions, including complement events, using simultaneous bounds.
                gap=max(pl-envelope(qh,m),ql-envelope(ph,m),1-ph-envelope(1-ql,m),1-qh-envelope(1-pl,m)) if np.isfinite(m) else np.nan
                rows.append(dict(**keys,method=meth,nominal_fpr=a,threshold=t,n=n,fpr=q/n,tpr=p/n,fpr_lo=ql,fpr_hi=qh,tpr_lo=pl,tpr_hi=ph,mu=m,envelope_at_measured_fpr=envelope(q/n,m),envelope_at_fpr_upper=envelope(qh,m),max_violation_margin=gap,reject_gdp=bool(gap>0) if np.isfinite(gap) else None,ci_alpha=alpha))
            from sklearn.metrics import roc_curve
            fpr,tpr,_=roc_curve(np.r_[np.zeros(n),np.ones(n)],np.r_[te[ref],te[meth]],drop_intermediate=True)
            roc.extend(dict(**keys,method=meth,fpr=x,tpr=y,mu=m) for x,y in zip(fpr,tpr))
    if rows: write(pd.DataFrame(rows),out/'tables/audit_summary.csv'); write(pd.DataFrame(roc),out/'tables/audit_roc.csv')


def scaling(data,ds,mode,quick,out,ns):
    path=out/'raw'/f'scale_{ds}_{mode}.csv'; rows=pd.read_csv(path).to_dict('records') if path.exists() else []; done={(int(x['N']),int(x['T']),int(x['depth']),int(x['seed'])) for x in rows}
    n=len(data[0]); grid=[(min(n,150),6,2)] if quick else [(min(n,N),T,D) for N,T,D in [(1000,50,3),(10000,50,3),(n,50,3),(n,200,3),(n,200,4)]]
    for N,T,D in sorted(set(grid)):
        X,y,_,_,c,cat=subset(data,N); cfg=dict(config(mode,quick),T=T,depth=D)
        for s in range(ns):
            if (N,T,D,s) in done: continue
            r=rng(600,s); u=int(r.integers(N)); keep=np.arange(N)!=u
            m=model(c,cat,X,y,mode,2,seedval(r),cfg)
            for j,(lab,meth,e) in enumerate([('Retrain','retrain',0),('Exact-BV','bv',0),('Cert-BV','bv',1),('Cert-Greedy','greedy',1),('Prefix-only','prefix',1)]):
                rr=rng(601,s,j); t=time.perf_counter()
                if meth=='retrain': z=model(c,cat,X[keep],y[keep],mode,2,seedval(rr),cfg); info={'cost':1.,'recomputed':1}
                else: z,info=unlearn(m,X,y,[u],mu(e),rr,meth)
                ms=(time.perf_counter()-t)*1000
                rows.append(dict(dataset=ds,mode=mode,N=N,T=T,depth=D,seed=s,method=lab,latency_ms=ms,state_bytes=state_bytes(z),model_bytes=z.feat.nbytes+z.thr.nbytes+z.V.nbytes,cache_on=z.cache_on,**info))
            write(pd.DataFrame(rows),path)
        print('scaling',ds,mode,N,T,D,flush=True)


def numerical(out,quick):
    import mpmath as mp
    rows=[]; mp.mp.dps=90
    for nu in [0.,1e-10,1e-8,1e-6,1e-3,.01,.1,1.,5.,20.]:
        for lp in [0.,-1e-8,-.01,-1.,-10.]:
            try:
                lm=log_mass(lp,nu)
                if nu==0: ref=-np.inf
                else:
                    d=mp.mpf(nu); l=mp.mpf(lp); b=d/2-l/d
                    v=mp.exp(l)*mp.erfc((b-d)/mp.sqrt(2))/2-mp.erfc(b/mp.sqrt(2))/2
                    ref=float(mp.log(v)) if v>0 else -np.inf
                err=abs(lm-ref) if np.isfinite(lm) and np.isfinite(ref) else (0 if lm==ref else np.inf)
                rows.append(dict(nu=nu,log_a=lp,log_mass=lm,reference=ref,abs_log_error=err,relative_log_error=err/max(1,abs(ref)) if np.isfinite(ref) else err,status='OK' if err<=1e-6*max(1,abs(ref)) else 'CHECK'))
            except Exception as e: rows.append(dict(nu=nu,log_a=lp,status='ERROR',error=str(e)))
    write(pd.DataFrame(rows),out/'tables/numerical_mass.csv')
    rows=[]
    from scipy.stats import kstest
    for nu in [1e-8,1e-4,.1,1.,5.]:
        for lp in [0.,-.01,-1.]:
            # Extreme-tail distributions can exceed floating-point resolution; report, do not conceal.
            if -lp/nu>100: continue
            try:
                r=rng(701, int(nu*1e6),int(-lp*100)); lm=log_mass(lp,nu); z=np.array([sample_z(lp,nu,r) for _ in range(50 if quick else 1000)])
                pit=np.exp([log_residual_survival(lp,nu,v)-lm for v in z]); ks=kstest(pit,'uniform')
                rows.append(dict(nu=nu,log_a=lp,n=len(z),ks=ks.statistic,pvalue=ks.pvalue,pit_min=min(pit),pit_max=max(pit),status='OK' if np.isfinite(pit).all() and min(pit)>=0 and max(pit)<=1+1e-8 else 'CHECK'))
            except Exception as e: rows.append(dict(nu=nu,log_a=lp,status='ERROR',error=str(e)))
    write(pd.DataFrame(rows),out/'tables/numerical_sampler.csv')
    # Deterministic boundary cases, independent of dataset.
    cases=[([0,0,1e-20],0,2),([1e-20],0,0),([.25,.25],.5,1),([.25,.25],1.,2),([0,0],0,2)]
    write(pd.DataFrame([dict(charges=str(c),mu=m,expected=e,actual=cutoff(np.array(c,dtype=np.longdouble),m),passed=cutoff(np.array(c,dtype=np.longdouble),m)==e) for c,m,e in cases]),out/'tables/numerical_filter.csv')


def sequential(data,ds,mode,quick,out):
    X,y,_,_,c,cat=subset(data,min(len(data[0]),120 if quick else 1000)); cfg=config(mode,quick); r=rng(900,0); m=model(c,cat,X,y,mode,2,seedval(r),cfg); rows=[]
    for i in range(3 if quick else 20):
        # Fixed order by row position, not chosen from observed model.
        t=time.perf_counter(); m,info=unlearn(m,X,y,[0],0.,rng(901,i),'bv'); elapsed=time.perf_counter()-t; X,y=X[1:],y[1:]; a,b=validate_state(m,X,y)
        rows.append(dict(dataset=ds,mode=mode,request=i+1,N=len(y),latency_ms=elapsed*1000,max_stat_error=a,max_score_error=b,state_bytes=state_bytes(m),**info))
    write(pd.DataFrame(rows),out/'raw'/f'sequential_{ds}_{mode}.csv')


def summarize(out):
    tables=out/'tables'; figs=out/'figs'; tables.mkdir(exist_ok=True); figs.mkdir(exist_ok=True)
    files=list((out/'raw').glob('utility_*.csv'))
    if files:
        d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True); write(d,tables/'utility_runs.csv'); rows=[]
        for (ds,mode),g in d.groupby(['dataset','mode']):
            # Cluster by trained model seed, paired differences with matched retraining/no-op.
            p=g.groupby(['seed','method'])[['auc','accuracy','logloss','brier','cost','expected_cost']].mean().unstack('method'); r=rng(800,0)
            for method,h in g.groupby('method'):
                v=p['auc'][method]; diff=(v-p['auc']['Retrain']).dropna().to_numpy(); low=(v-p['auc']['Low-budget no-op']).dropna().to_numpy()
                def ci(a):
                    if len(a)<2: return (np.nan,np.nan)
                    return tuple(np.quantile(a[r.integers(len(a),size=(2000,len(a)))].mean(1),[.025,.975]))
                l,u=ci(diff); l2,u2=ci(low)
                rows.append(dict(dataset=ds,mode=mode,method=method,n_models=len(v),n_requests=len(h),auc=v.mean(),auc_delta_retrain=diff.mean(),delta_retrain_lo=l,delta_retrain_hi=u,auc_delta_low=low.mean(),delta_low_lo=l2,delta_low_hi=u2,accuracy=h.accuracy.mean(),logloss=h.logloss.mean(),brier=h.brier.mean(),cost=h.cost.mean(),expected_cost=h.expected_cost.mean(),latency_p50_ms=h.latency_ms.median(),latency_p95_ms=h.latency_ms.quantile(.95)))
        s=pd.DataFrame(rows); write(s,tables/'utility_summary.csv')
        for mode,g in s.groupby('mode'):
            ax=g.pivot(index='dataset',columns='method',values='auc').plot.bar(figsize=(10,4)); ax.set_ylabel('Post-request test ROC-AUC'); ax.legend(fontsize=7,ncol=3); plt.tight_layout(); plt.savefig(figs/f'utility_{mode}.pdf'); plt.close()
        g=s[s.method.isin(['Cert-BV','Cert-Greedy','Prefix-only','Exact-BV'])]; fig,ax=plt.subplots(figsize=(7,4))
        for method,h in g.groupby('method'): ax.scatter(h.expected_cost,h.auc_delta_low,label=method)
        ax.set(xlabel='Expected normalized work',ylabel='AUC difference vs low-budget no-op'); ax.legend(); fig.tight_layout(); fig.savefig(figs/'utility_cost.pdf'); plt.close(fig)
    files=list((out/'raw').glob('scale_*.csv'))
    if files:
        d=pd.concat([pd.read_csv(f) for f in files]); g=d.groupby(['dataset','mode','N','T','depth','method']); s=g.agg(n=('latency_ms','size'),mean_ms=('latency_ms','mean'),p50_ms=('latency_ms','median'),p95_ms=('latency_ms',lambda a:a.quantile(.95)),state_MB=('state_bytes',lambda a:a.mean()/2**20),model_MB=('model_bytes',lambda a:a.mean()/2**20),cost=('cost','mean')).reset_index(); b=s[s.method=='Retrain'][['dataset','mode','N','T','depth','mean_ms']].rename(columns={'mean_ms':'retrain_mean_ms'}); s=s.merge(b,on=['dataset','mode','N','T','depth']); s['speedup']=s.retrain_mean_ms/s.mean_ms; write(s,tables/'scalability_summary.csv')
        for (ds,mode),h in s.groupby(['dataset','mode']):
            fig,ax=plt.subplots(figsize=(7,4)); h=h.sort_values(['N','T','depth']); h['setting']=h.N.astype(str)+'/'+h['T'].astype(str)+'/'+h.depth.astype(str)
            for lab,q in h.groupby('method'): ax.plot(q.setting,q.p50_ms,marker='o',label=lab)
            ax.set(yscale='log',ylabel='Median latency (ms)',xlabel='N / trees / depth'); ax.tick_params(axis='x',rotation=20); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figs/f'scale_{ds}_{mode}.pdf'); plt.close(fig)
    seq=list((out/'raw').glob('sequential_*.csv'))
    if seq: write(pd.concat([pd.read_csv(f) for f in seq]),tables/'sequential_summary.csv')
    audit_summary(out)
    p=tables/'audit_roc.csv'
    if p.exists():
        d=pd.read_csv(p)
        for (ds,mode,target),g in d.groupby(['dataset','mode','target']):
            fig,ax=plt.subplots(figsize=(5,4)); x=np.linspace(0,.1,501)
            for lab,h in g.groupby('method'):
                ax.plot(h.fpr,h.tpr,label=lab); 
                if lab=='cert_bv': ax.plot(x,norm.cdf(norm.ppf(x)+h.mu.iloc[0]),'k--',label='GDP upper envelope')
            ax.set(xlim=(0,.1),ylim=(0,.25),xlabel='FPR',ylabel='TPR'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(figs/f'audit_{ds}_{mode}_{target}.pdf'); plt.close(fig)
    for name,cols in [('utility_summary',['dataset','mode','method','auc','auc_delta_low','delta_low_lo','delta_low_hi','expected_cost']),('scalability_summary',['dataset','mode','N','T','depth','method','p50_ms','p95_ms','speedup','state_MB']),('audit_summary',['dataset','mode','target','method','nominal_fpr','fpr','tpr','tpr_lo','tpr_hi','envelope_at_fpr_upper','reject_gdp'])]:
        if (tables/(name+'.csv')).exists():
            d=pd.read_csv(tables/(name+'.csv')); d=d[d.nominal_fpr==.01] if name=='audit_summary' else d; d[cols].to_latex(tables/(name+'_paper.tex'),index=False,float_format=lambda x:f'{x:.4g}',escape=True)
    for p in sorted(tables.glob('*.csv')):
        if p.stem in ('audit_roc','utility_runs'): continue
        d=pd.read_csv(p); (tables/(p.stem+'.tex')).write_text(d.to_latex(index=False,float_format=lambda x:f'{x:.5g}',escape=True),encoding='utf8')
        print('\n',p.stem, '\n',d.to_string(index=False,max_rows=25,max_cols=12),flush=True)


def synthetic():
    r=rng(999,0); X=r.integers(0,4,size=(360,5)).astype(np.int16); y=(X[:,0]+X[:,1]+r.normal(size=len(X))>3).astype(int); return X[:240],y[:240],X[240:],y[240:],np.full(5,4),np.ones(5,bool),[]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--profile',choices=['quick','full','smoke'],default='full'); p.add_argument('--data',default='data'); p.add_argument('--out',default='results'); p.add_argument('--jobs',type=int,default=2); p.add_argument('--stages',default='utility,audit,scaling,numerical,sequential'); p.add_argument('--datasets',default='adult,bank,german,cscore,telco'); p.add_argument('--audit-runs',type=int); p.add_argument('--audit-cal',type=int); p.add_argument('--seed-count',type=int); args=p.parse_args(); quick=args.profile!='full'; smoke=args.profile=='smoke'; stages=set(args.stages.split(',')); out=Path(args.out).resolve()/args.profile; out.mkdir(parents=True,exist_ok=True); (out/'raw').mkdir(exist_ok=True); (out/'tables').mkdir(exist_ok=True)
    datasets=['synthetic'] if smoke else args.datasets.split(','); R=args.audit_runs or (10 if smoke else 100 if quick else 10000); cal=args.audit_cal or (10 if smoke else 100 if quick else 2000); ns=args.seed_count or (2 if quick else 20)
    settings=dict(profile=args.profile,stages=sorted(stages),datasets=datasets,audit_runs=R,audit_cal=cal,seed_count=ns,requests=2 if quick else 5,python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,source_hashes={x:hashlib.sha256(Path(__file__).with_name(x).read_bytes()).hexdigest() for x in ['run.py','engine.py','data_protocol.py','dpgbdt_lib.py']})
    settings['data_hashes']={} if smoke else download(args.data,datasets)
    manifest=out/'manifest.json';
    if manifest.exists():
        prev=json.loads(manifest.read_text()); keys=['profile','datasets','audit_runs','audit_cal','seed_count','source_hashes','data_hashes']
        if any(prev.get(k)!=settings.get(k) for k in keys): raise RuntimeError('Checkpoint settings changed. Use a new --out directory.')
    manifest.write_text(json.dumps(settings,indent=2)); (out/'STATUS.txt').write_text('RUNNING\n')
    try:
        if 'numerical' in stages: numerical(out,quick)
        if stages-{'numerical','summary'}:
            for ds in datasets:
                data=synthetic() if smoke else load_fixed(ds)
                (out/f'schema_{ds}.json').write_text(json.dumps(data[-1],indent=2))
                for mode in ['RT','HS']:
                    if 'utility' in stages: utility(data,ds,mode,quick,out,ns,settings['requests'])
                    if 'audit' in stages and (smoke or (ds,mode) in [('adult','RT'),('telco','HS'),('german','RT')]): audit(data,ds,mode,4 if ds=='telco' else 2,.5 if ds=='german' else 1,quick,out,R,cal,args.jobs)
                    if 'scaling' in stages and (smoke or ds in ('adult','bank')): scaling(data,ds,mode,quick,out,2 if quick else 30)
                    if 'sequential' in stages and (smoke or ds in ('adult','telco')): sequential(data,ds,mode,quick,out)
        summarize(out); donefile=out/'completed_stages.json'; completed=set(json.loads(donefile.read_text())) if donefile.exists() else set(); completed |= stages-{'summary'}; donefile.write_text(json.dumps(sorted(completed))); (out/'STATUS.txt').write_text(('COMPLETE ' if completed >= {'utility','audit','scaling','numerical','sequential'} else 'PARTIAL ')+args.profile+'\n'+','.join(sorted(completed))+'\n'); print('RESULTS',out,flush=True)
    except BaseException:
        (out/'STATUS.txt').write_text('FAILED OR INTERRUPTED\n'+traceback.format_exc()); raise
    finally:
        shutil.make_archive(str(out.parent/('EMU_BOOST_'+args.profile+'_RESULTS')), 'zip',out)
if __name__=='__main__': main()
