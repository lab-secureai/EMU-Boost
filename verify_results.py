from pathlib import Path
import zipfile, shutil, hashlib, json, io, pandas as pd, numpy as np
from scipy.stats import beta, norm
root=Path(__file__).resolve().parent
class Results:
 def read(self,n):return (root/'results/full'/n).read_bytes()
 def namelist(self):return [str(x.relative_to(root/'results/full')) for x in (root/'results/full').rglob('*') if x.is_file()]
z=Results(); manifest=json.loads(z.read('manifest.json')); assert all(hashlib.sha256((root/'code'/k).read_bytes()).hexdigest()==v for k,v in manifest['source_hashes'].items())
def csv(n):return pd.read_csv(io.BytesIO(z.read(n)))
u=pd.concat([csv(n) for n in z.namelist() if n.startswith('raw/utility_')]); s=pd.concat([csv(n) for n in z.namelist() if n.startswith('raw/scale_')]); a=csv('tables/audit_summary.csv'); assert len(u)==8000 and len(s)==3000 and not u.duplicated(['dataset','mode','seed','request','method']).any() and not s.duplicated(['dataset','mode','N','T','depth','seed','method']).any(); assert u.auc.notna().all();
ug=u.groupby(['dataset','mode','method']).agg(auc=('auc','mean'),expected_cost=('expected_cost','mean')).unstack(); cert=ug['auc']['Cert-BV']; low=ug['auc']['Low-budget No-op'] if 'Low-budget No-op' in ug['auc'] else ug['auc'][[k for k in ug['auc'] if 'Low' in k][0]]; print('methods',u.method.unique()); print('AUC gain',100*(cert-low).min(),100*(cert-low).max(),100*(cert-low).mean()); print('cost',ug['expected_cost'].mean());
# Recompute the audit's four inequality checks from raw, using the documented confidence level.
methods={'cert_bv':'ref_prefix','cert_greedy':'ref_prefix','prefix_only':'ref_prefix','exact_bv':'ref_full','no_op':'ref_full'}
checked=0; margins=[]
for n in z.namelist():
 if not n.startswith('raw/audit_'):continue
 d=csv(n); ca=d[d.phase=='calibration']; te=d[d.phase=='test']; assert len(ca)==2000 and len(te)==10000 and d.run.is_unique
 for meth,ref in {**methods,**({'naive':'ref_naive'} if 'naive' in d else {})}.items():
  for f in [.001,.005,.01,.02,.05,.1]:
   row=a[(a.dataset==d.dataset.iloc[0])&(a['mode']==d['mode'].iloc[0])&(a.target==d.target.iloc[0])&(a.method==meth)&(a.nominal_fpr==f)].iloc[0]; t=np.quantile(ca[ref],1-f,method='higher'); q=int((te[ref]>t).sum()); p=int((te[meth]>t).sum()); assert np.isclose(q/10000,row.fpr) and np.isclose(p/10000,row.tpr)
   if meth=='naive':continue
   al=row.ci_alpha; N=10000
   def cp(k):return (0 if k==0 else beta.ppf(al/2,k,N-k+1),1 if k==N else beta.ppf(1-al/2,k+1,N-k))
   ql,qh=cp(q); pl,ph=cp(p); E=lambda x:norm.cdf(norm.ppf(x)+row.mu); gap=max(pl-E(qh),ql-E(ph),1-ph-E(1-ql),1-qh-E(1-pl)); assert np.isclose(gap,row.max_violation_margin); checked+=1;margins.append(gap)
assert checked==270 and max(margins)<=0
print('audit checks',checked,'maximum margin',max(margins))
