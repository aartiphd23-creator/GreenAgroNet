"""Group bootstrap confidence interval and exact paired McNemar test."""
import argparse,json
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from .data import read_rows
def main():
    p=argparse.ArgumentParser();p.add_argument('--predictions',required=True);p.add_argument('--compare',nargs='*',default=[]);p.add_argument('--resamples',type=int,default=2000);a=p.parse_args()
    rows=read_rows(a.predictions);y=np.array([int(r['label']) for r in rows]);z=np.array([int(r['pred']) for r in rows]);groups=np.array([r['group_id'] for r in rows]);unique=np.unique(groups);rng=np.random.default_rng(42);vals=[]
    for _ in range(a.resamples):
        idx=np.concatenate([np.flatnonzero(groups==g) for g in rng.choice(unique,len(unique),replace=True)])
        vals.append([np.mean(y[idx]==z[idx]),f1_score(y[idx],z[idx],labels=sorted(set(y)),average='macro',zero_division=0)])
    tests=[]
    for f in a.compare:
        r=read_rows(f)
        if [(x['path'],x['label']) for x in r]!=[(x['path'],x['label']) for x in rows]:raise ValueError('Predictions must contain same examples in same order')
        c=np.array([int(x['pred']) for x in r]);b=int(np.sum((y==z)&(y!=c)));d=int(np.sum((y!=z)&(y==c)))
        tests.append({'file':f,'discordant':(b,d),'p':binomtest(b,b+d,.5).pvalue if b+d else 1.})
    prev=0
    for i,t in enumerate(sorted(tests,key=lambda t:t['p'])):prev=max(prev,min(1,(len(tests)-i)*t['p']));t['holm_p']=prev
    print(json.dumps({'group_bootstrap_95_ci':dict(zip(['accuracy','macro_f1'],np.quantile(vals,[.025,.975],axis=0).T.tolist())),'paired_tests':tests},indent=2))
if __name__=='__main__':main()
