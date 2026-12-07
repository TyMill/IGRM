"""Additional predictable propensity-weighted e-process comparator (not Xu et al.'s full method).
For mask A, Z_t = 1{S_t in A} Q_t (L_t-tau)/pi_t(S_t).
On H0: R_A >= tau, E[Z_t | past] = C_A(R_A-tau) >= 0.
With lambda <= pi_min/(1-tau), 1-lambda Z_t >= 0, and fixed mixtures
are nonnegative supermartingales. Certification at M/delta by Ville/Bonferroni.
Pilot coverage and hard query cap matched. No hidden outcomes used in queries.
"""
from types import SimpleNamespace
import numpy as np
from scipy.stats import beta
from scipy.special import logsumexp

def run_active_ipw(s,y,K,fam,*,pilot_n=4096,tau=.15,gamma=.25,max_labels=4096,seed=0,delta_q=.025,delta_cert=.025,p_min=.2):
    s=np.asarray(s,int);y=np.asarray(y,int);assert len(s)==len(y) and 0<pilot_n<len(s) and 0<p_min<=1 and 0<tau<1
    n=pilot_n;counts=np.bincount(s[:n],minlength=K);a=delta_q/(2*K)
    l=np.array([beta.ppf(a,k,n-k+1) if k else 0 for k in counts]);u=np.array([beta.ppf(1-a,k+1,n-k) if k<n else 1 for k in counts]);M=len(fam)
    incidence=np.zeros((M,K),bool)
    for i,A in enumerate(fam):incidence[i,list(A)]=True
    cl=np.maximum(incidence@l,1-(~incidence)@u);cu=np.minimum(incidence@u,1-(~incidence)@l)
    active=cl>=gamma;logw=np.full((M,9),-np.log(9));lam=np.linspace(.1,.9,9)*p_min/(1-tau);threshold=np.log(M/delta_cert)
    nquery=0;best=None;best_cl=-1.;queried=np.zeros(K,int);rng=np.random.default_rng(seed)
    for i in range(n,len(s)):
        if nquery>=max_labels or not active.any():break
        st=s[i];idx=np.flatnonzero(active & incidence[:,st])
        if not len(idx):continue
        # All propensities are functions only of previous counts, not hidden loss.
        pi=float(np.clip(p_min+.45*np.sqrt((1+queried.mean())/(1+queried[st])),p_min,1))
        if rng.random()>=pi:continue
        z=(y[i]-tau)/pi;nquery+=1;queried[st]+=1
        logw[idx]+=np.log1p(-lam*z)
        for j in idx[logsumexp(logw[idx],axis=1)>=threshold]:
            if cl[j]>best_cl:best=fam[j];best_cl=cl[j]
            active[j]=False
        if best is not None and (not active.any() or best_cl>=max(cu[active])):break
    return SimpleNamespace(selected=best,labels=nquery,lower_coverage=max(0.,best_cl))
