"""Run from the downloaded TyMill/IGRM repository; no existing files overwritten.
New exploratory revision experiments, pre-specified here before running them.
"""
from pathlib import Path
import argparse, sys, json, hashlib, platform
import numpy as np
import pandas as pd
from scipy.stats import t

METHODS=('sequential_cp','fixed_cp','fixed_holm','mixture_e','predictable_e','hybrid','weighted_hoeffding','active_ipw_e')

def paired(df, group='world'):
    out=[]
    for w,g in df.groupby(group):
        base='sequential_cp' if 'sequential_cp' in g.method.values else 'mask_cp_sequential_v19'
        assert not g.duplicated(['rep','method']).any(),w
        for m in g.method.unique():
            if m==base: continue
            for metric in ('coverage','labels'):
                z=g.pivot(index='rep',columns='method',values=metric)[[base,m]]
                assert not z.isna().any().any(),(w,m,metric)
                d=(z[m]-z[base]).to_numpy()*(100 if metric=='coverage' else 1)
                sd=float(d.std(ddof=1));mu=float(d.mean());rad=float(t.ppf(.975,len(d)-1)*sd/np.sqrt(len(d)))
                out.append(dict(world=w,method=m,reference=base,metric=metric,n=len(d),mean=mu,sd=sd,ci_low=mu-rad,ci_high=mu+rad))
    return pd.DataFrame(out)

def scenario_grid():
    # One-factor-at-a-time with an explicit reference plus several stress regimes.
    q=np.ones(4)/4;r=np.array([.105,.135,.17,.22]);fam=((0,1),(0,1,2),(1,2),(2,3),(0,2,3),(0,1,2,3))
    def spec(name,**kw):
        d=dict(name=name,q=q.tolist(),r=r.tolist(),family=[list(a) for a in fam],tau=.15,gamma=.25,budget=4096,pilot=4096,stress='iid')
        d.update(kw);return d
    yield spec('reference')
    for tau in (.10,.125,.175,.20):yield spec(f'tau_{tau}',tau=tau)
    for b in (512,1024,2048,8192):yield spec(f'budget_{b}',budget=b)
    for K in (8,16):
        # equal-size blocks; three overlapping masks plus full set; fixed risk profile replicated across blocks.
        Q=np.ones(K)/K;R=np.repeat(r,K//4);blocks=[tuple(range(i*K//4,(i+1)*K//4)) for i in range(4)]
        F=[list(sum((blocks[i] for i in a),())) for a in fam]
        yield spec(f'K_{K}',q=Q.tolist(),r=R.tolist(),family=F)
    yield spec('disjoint',family=[[0,1],[2,3]])
    yield spec('high_overlap',family=[[0,1,2],[0,1,3],[0,2,3],[1,2,3],[0,1,2,3]])
    yield spec('nested',family=[[0,1],[0,1,2],[0,1,2,3]])
    for p in (512,1024,8192):yield spec(f'pilot_{p}',pilot=p)
    yield spec('pilot_target_shift_mild',stress='pilot_shift',q_pilot=[.4,.3,.2,.1])
    yield spec('pilot_target_shift_severe',stress='pilot_shift',q_pilot=[.7,.1,.1,.1])
    yield spec('within_epoch_shift',stress='within_shift',q_first=[.55,.25,.15,.05],r_first=[.04,.06,.10,.20])
    yield spec('state_biased_labels',stress='state_thinning',retention=[1.,.8,.4,.2])
    yield spec('outcome_dependent_missingness',stress='outcome_thinning',retention=[1.,.35])

def make_stream(d,rep,w):
    rng=np.random.default_rng(np.random.SeedSequence([20261207,w,rep]));K=len(d['q']);m=d['pilot'];q=np.array(d['q']);r=np.array(d['r']);N=50000
    p=np.asarray(d.get('q_pilot',q));s0=rng.choice(K,m,p=p);y0=np.zeros(m,dtype=np.int8) # pilot loss never exposed
    s=rng.choice(K,N-m,p=q);y=(rng.random(len(s))<r[s]).astype(np.int8)
    if d['stress']=='within_shift':
        h=len(s)//2;s[:h]=rng.choice(K,h,p=d['q_first']);y[:h]=(rng.random(h)<np.asarray(d['r_first'])[s[:h]]).astype(np.int8)
    if d['stress'] in ('state_thinning','outcome_thinning'):
        # Intentional assumption violation: unavailable arrivals removed from acquisition input,
        # while evaluation remains on original target law. Successful labels, not attempts, are counted.
        z=s if d['stress']=='state_thinning' else y
        keep=rng.random(len(s))<np.asarray(d['retention'])[z];s,y=s[keep],y[keep]
    return np.r_[s0,s],np.r_[y0,y]

def imports(root):
    sys.path[:0]=[str(root),str(root/'v19_dependency'),str(root/'v19_dependency/scripts')]
    from scripts.mask_pooled_v19 import run_mask_pooled,fixed_mask_pooled
    from stronger_baselines import fixed_mask_holm,run_hybrid_betting_terminal_cp
    from bench_methods import run_mask_eprocess,fixed_joint_weighted_hoeffding
    return run_mask_pooled,fixed_mask_pooled,fixed_mask_holm,run_hybrid_betting_terminal_cp,run_mask_eprocess,fixed_joint_weighted_hoeffding

def methods(s,y,K,fam,m,b,tau,gamma,seed,funcs):
    from active_ipw import run_active_ipw
    seq,fixed,holm,hybrid,e,wh=funcs
    if len(s)-m<b:raise ValueError('not enough target records for fixed-budget comparison')
    common=dict(pilot_n=m,tau=tau,gamma=gamma,delta_q=.025,delta_cert=.025)
    # budget_fraction=1: absolute query cap b is the only effective cap.
    sk=dict(common,max_labels=b,budget_fraction=1.,delta_elim=.025)
    fk=dict(common,n_labels=b,seed=seed)
    return [('sequential_cp',seq(s,y,K,fam,**sk)),('fixed_cp',fixed(s,y,K,fam,**fk)),('fixed_holm',holm(s,y,K,fam,**fk)),('mixture_e',e(s,y,K,fam,mode='mixture',**sk)),('predictable_e',e(s,y,K,fam,mode='betting',**sk)),('hybrid',hybrid(s,y,K,fam,**sk)),('weighted_hoeffding',wh(s,y,K,fam,**fk)),('active_ipw_e',run_active_ipw(s,y,K,fam,pilot_n=m,max_labels=b,tau=tau,gamma=gamma,seed=seed+987654))]

def measure(res,q,r,tau,gamma,b):
    a=res.selected;assert res.labels<=b
    cov=0. if a is None else float(q[list(a)].sum())
    risk=np.nan if a is None or cov==0 else float(q[list(a)]@r[list(a)]/cov)
    return dict(coverage=cov,risk=risk,labels=res.labels,selected='' if a is None else ','.join(map(str,a)),risk_violation=int(a is not None and risk>tau),coverage_violation=int(a is not None and cov<gamma),joint_violation=int(a is not None and (risk>tau or cov<gamma)),lower_coverage=res.lower_coverage)

def synthetic(root,out,reps):
    funcs=imports(root);grid=list(scenario_grid());(out/'scenario_spec.json').write_text(json.dumps(grid,indent=2));rows=[]
    for w,d in enumerate(grid):
        q=np.array(d['q']);r=np.array(d['r']);fam=tuple(tuple(a) for a in d['family']);m=d['pilot'];b=d['budget'];tau=d['tau'];gamma=d['gamma']
        oracle=max((q[list(a)].sum() for a in fam if q[list(a)].sum()>=gamma and q[list(a)]@(r[list(a)]-tau)<=0),default=0.)
        for rep in range(reps):
            s,y=make_stream(d,rep,w)
            for method,res in methods(s,y,len(q),fam,m,b,tau,gamma,20261207+100003*w+rep,funcs):
                rows.append(dict(world=d['name'],rep=rep,method=method,stress=d['stress'],oracle_coverage=oracle,**measure(res,q,r,tau,gamma,b)))
        print(d['name'],flush=True)
        pd.DataFrame(rows).to_csv(out/'sensitivity_partial.csv',index=False)
    df=pd.DataFrame(rows);df.to_csv(out/'sensitivity_rows.csv',index=False)
    paired(df).to_csv(out/'sensitivity_paired.csv',index=False)
    df.groupby(['world','method','stress']).agg(n=('rep','size'),mean_coverage=('coverage','mean'),sd_coverage=('coverage','std'),mean_labels=('labels','mean'),sd_labels=('labels','std'),risk_violations=('risk_violation','sum'),coverage_violations=('coverage_violation','sum'),joint_violations=('joint_violation','sum')).reset_index().to_csv(out/'sensitivity_summary.csv',index=False)

def external(root,out,path):
    # Independent application dataset: UCI Bike Sharing hourly data, not a validation of the diamonds predictor.
    # Time-ordered training/development/target. No threshold selection from target labels.
    from sklearn.ensemble import HistGradientBoostingRegressor
    df=pd.read_csv(path);need={'dteday','hr','cnt','casual','registered','instant'};assert need<=set(df.columns),need-set(df.columns)
    df=df.sort_values(['dteday','hr']).reset_index(drop=True);n=len(df);tr=int(.5*n);dev=int(.65*n)
    X=df.drop(columns=['dteday','cnt','casual','registered','instant']);X=pd.get_dummies(X,columns=[c for c in ('season','yr','mnth','hr','holiday','weekday','workingday','weathersit') if c in X],dtype=float)
    y=np.log1p(df.cnt.to_numpy());model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=18,max_depth=6,learning_rate=.08,l2_regularization=5,random_state=20261207)
    model.fit(X.iloc[:tr],y[:tr]);edges=np.quantile(model.predict(X.iloc[tr:dev]),[.25,.5,.75]);p=model.predict(X.iloc[dev:]);s=np.searchsorted(edges,p,side='right');z=(np.abs(p-y[dev:])>.35).astype(np.int8)
    # The loss threshold .35 in log(1+count) units is fixed here, not tuned on target data.
    m=1024;b=1024;tau=.15;gamma=.25;fam=((0,1),(0,1,2),(1,2),(2,3),(0,2,3),(0,1,2,3));funcs=imports(root)
    q=np.bincount(s[m:],minlength=4)/len(s[m:]);counts=np.bincount(s[m:],minlength=4);r=np.divide(np.bincount(s[m:],weights=z[m:],minlength=4),counts,out=np.zeros(4),where=counts>0)
    rows=[dict(method=name,**measure(res,q,r,tau,gamma,b)) for name,res in methods(s,z,4,fam,m,b,tau,gamma,20261207,funcs)]
    pd.DataFrame(rows).to_csv(out/'external_bike_results.csv',index=False)
    pd.DataFrame({'date':df.dteday.iloc[dev:].to_numpy(),'hour':df.hr.iloc[dev:].to_numpy(),'state':s,'loss':z,'pred_log_count':p,'actual_log_count':y[dev:],'pilot':np.arange(len(s))<m}).to_csv(out/'external_bike_annotations.csv',index=False)
    (out/'external_bike_protocol.json').write_text(json.dumps(dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),n=n,train=tr,development=dev-tr,pilot=m,target=len(s)-m,loss_threshold=.35,tau=tau,gamma=gamma,budget=b,quartile_edges=edges.tolist(),target_q=q.tolist(),target_r=r.tolist(),features=list(X.columns),limitation='One chronological finite pool; no iid or independent-population claim; external application of protocol, not external test of the diamonds model.'),indent=2))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,default=Path('.'));ap.add_argument('--out',type=Path,default=Path('revision_results'));ap.add_argument('--reps',type=int,default=200);ap.add_argument('--mode',choices=['archive','synthetic','external','all'],default='all');ap.add_argument('--bike-csv',type=Path);a=ap.parse_args();root=a.repo.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if a.reps<2:ap.error('--reps must be >=2')
    if a.mode in ('archive','all'):
        p=root/'results/all_paired_7_methods.csv';df=pd.read_csv(p);assert len(df)==9800 and df.groupby(['world','rep']).size().eq(7).all();paired(df).to_csv(out/'archive_paired.csv',index=False)
        df.groupby(['world','method']).agg(n=('rep','size'),mean_coverage=('coverage','mean'),sd_coverage=('coverage','std'),mean_labels=('labels','mean'),sd_labels=('labels','std')).reset_index().to_csv(out/'archive_summary.csv',index=False)
    if a.mode in ('synthetic','all'):synthetic(root,out,a.reps)
    if a.mode in ('external','all'):
        if a.bike_csv is None:
            if a.mode=='external':ap.error('--bike-csv required')
            print('External case skipped: no --bike-csv supplied')
        else:external(root,out,a.bike_csv.resolve())
    (out/'environment.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,scipy=__import__('scipy').__version__,reps=a.reps),indent=2))
if __name__=='__main__':main()
