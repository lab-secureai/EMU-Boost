"""Fixed-cohort protocol: calibration records are assumed public/non-protected.
Partition once on record IDs; never repartition after a protected deletion.
"""
from pathlib import Path
import urllib.request, hashlib, time
import numpy as np, pandas as pd
import dpgbdt_lib as lib
URLS={
'adult-all.csv':'https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv',
'banking.csv':'https://raw.githubusercontent.com/madmashup/targeted-marketing-predictive-engine/master/banking.csv',
'credit.csv':'https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/credit.csv',
'CreditScoring.csv':'https://raw.githubusercontent.com/gastonstat/CreditScoring/master/CreditScoring.csv',
'Telco-Customer-Churn.csv':'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv'}
FILES=dict(zip(['adult','bank','german','cscore','telco'],URLS))

def download(data, datasets):
    data=Path(data).resolve(); data.mkdir(parents=True,exist_ok=True); lib.D=str(data)+'/'
    hashes={}
    for ds in datasets:
        f=FILES[ds]; p=data/f
        if not p.exists():
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(URLS[f],timeout=60) as r: content=r.read()
                    if len(content)<100: raise ValueError('empty download')
                    p.write_bytes(content); break
                except Exception:
                    if attempt==2: raise RuntimeError(f'Download {URLS[f]} manually to {p}')
                    time.sleep(2**attempt)
        hashes[f]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'url':URLS[f]}
    return hashes

def load_fixed(ds):
    df,y=lib.LOADERS[ds](); n=len(y); ids=np.random.default_rng(0).permutation(n)
    a,b=int(.7*n),int(.85*n); tr,cal,te=ids[:a],ids[a:b],ids[b:]
    arr=[]; card=[]; cat=[]; schema=[]
    for name in df.columns:
        v=df[name]; ref=v.iloc[cal]
        if pd.api.types.is_numeric_dtype(v) and ref.nunique()>12:
            refnum=pd.to_numeric(ref,errors='coerce').dropna().to_numpy(float)
            bins=np.unique(np.quantile(refnum,np.linspace(0,1,17)[1:-1])); vals=pd.to_numeric(v,errors='coerce').fillna(0).to_numpy(float)
            arr.append(np.searchsorted(bins,vals,side='right')); card.append(len(bins)+1); cat.append(False)
            schema.append(dict(column=name,bins=bins.tolist()))
        else:
            values=sorted(set(ref.astype(str))); mapping={v:i for i,v in enumerate(values)}
            arr.append(v.astype(str).map(mapping).fillna(len(values)).to_numpy(int)); card.append(len(values)+1); cat.append(True)
            schema.append(dict(column=name,categories=values,unknown=len(values)))
    X=np.stack(arr,axis=1).astype(np.int16)
    return X[tr],y[tr],X[te],y[te],np.array(card),np.array(cat),schema

def config(mode,quick=False):
    # Fixed constants, not selected using any protected or test labels.
    return dict(T=8 if quick else (100 if mode=='RT' else 50),depth=2 if quick else 3,lam=100.,eta=.5,rho=.3,B=1)
