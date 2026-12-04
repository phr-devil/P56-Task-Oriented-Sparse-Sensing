"""R21 independent synthetic mechanism tests; NOT original project replay.
Run: python r21_risk_mechanism.py (NumPy/SciPy). No external data or GPU.
"""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog


def cvar(loss, p, alpha=.1):
    """Population upper-tail CVaR, fractional atom weights."""
    order = np.argsort(loss)[::-1]
    remaining = alpha
    total = 0.
    for i in order:
        take = min(remaining, p[i]); total += take*loss[i]; remaining -= take
        if remaining <= 1e-14: break
    assert remaining < 1e-10
    return float(total/alpha)


def fit(z, t, p):
    """Population conditional mean and optimal affine decoder."""
    vals, ids = np.unique(z, return_inverse=True)
    means = np.array([np.average(t[ids==i], weights=p[ids==i]) for i in range(len(vals))])
    design = np.stack([np.ones(len(z)), z], axis=1)
    w = np.linalg.lstsq(design*np.sqrt(p[:,None]), t*np.sqrt(p), rcond=None)[0]
    return vals, ids, means[ids], design@w


def tail_opt(t, ids, p, alpha=.1):
    """Exact finite-state scalar absolute-loss CVaR optimum via LP.
    Variables: prediction per observation, shared threshold, per-state excess.
    Predictions in [0,1] valid for a scalar share target. Threshold in [0,1].
    """
    k, n = int(ids.max()+1), len(t)
    obj = np.r_[np.zeros(k),1.,p/alpha]
    mat = np.zeros((2*n,k+1+n)); rhs = np.r_[t,-t]
    for i,j in enumerate(ids):
        mat[i,j]=1; mat[n+i,j]=-1
        mat[i,k]=mat[n+i,k]=-1
        mat[i,k+1+i]=mat[n+i,k+1+i]=-1
    sol=linprog(obj,A_ub=mat,b_ub=rhs,bounds=[(0,1)]*(k+1)+[(0,None)]*n,method='highs')
    assert sol.success, sol.message
    g=sol.x[ids]; tau=sol.x[k]; loss=np.abs(g-t)
    assert abs(cvar(loss,p,alpha)-sol.fun)<1e-9
    return float(sol.fun),g,float(tau)


def fixed_tau_opt(t, ids, p, tau):
    """Minimum expected excess at fixed threshold, via piecewise-linear knots."""
    total=0.
    for j in np.unique(ids):
        mask=ids==j; tt=t[mask]; pp=p[mask]
        knots=np.unique(np.clip(np.r_[0.,1.,tt-tau,tt+tau],0,1))
        total+=min(np.sum(pp*np.maximum(np.abs(tt-a)-tau,0)) for a in knots)
    return float(total)


def main():
    # Joint experiment: binary share, nuisance sign, independent B flip.
    rows=np.array([(t,s,e,.25*(.2 if e else .8)) for t in (0.,1.) for s in (-1.,1.) for e in (0.,1.)])
    t,s,e,p=rows.T; assert np.isclose(p.sum(),1)
    observations={'A':s*(2-t),'B':np.abs(t-e)}
    out={'scope':'synthetic exact finite distribution; not D1/EGO/STAG evidence','alpha':.1,'layouts':{}}
    for name,z in observations.items():
        vals,ids,m,g=fit(z,t,p)
        rstar=np.dot(p,(t-m)**2); excess=np.dot(p,(g-m)**2); risk=np.dot(p,(g-t)**2)
        assert abs(risk-rstar-excess)<1e-12
        loss=np.abs(g-t); actual_tail=cvar(loss,p)
        best,gt,taustar=tail_opt(t,ids,p)
        # tau_g: lower 90% quantile, including possible atoms.
        ix=np.argsort(loss); tau=float(loss[ix[np.searchsorted(np.cumsum(p[ix]),.9-1e-12)]])
        aug=tau+10*np.dot(p,np.maximum(loss-tau,0))
        best_at_tau=tau+10*fixed_tau_opt(t,ids,p,tau)
        action_gap=aug-best_at_tau; threshold_gap=best_at_tau-best
        assert min(action_gap,threshold_gap)>=-1e-10
        assert abs(actual_tail-best-action_gap-threshold_gap)<1e-10
        out['layouts'][name]={'bayes_mse':float(rstar),'affine_mse':float(risk),'mse_excess':float(excess),'affine_cvar90':actual_tail,'optimal_cvar90':best,'affine_tail_action_gap':float(action_gap),'affine_tail_threshold_gap':float(threshold_gap),'tau_affine':tau,'tau_optimal':taustar,'observations':vals.tolist()}
    a,b=out['layouts'].values()
    assert a['bayes_mse']<b['bayes_mse'] and a['affine_mse']>b['affine_mse'] and a['affine_cvar90']<b['affine_cvar90']
    # Pairing is not automatically variance reduction. Exact influence score
    # for fixed optimal thresholds in two continuous-uniform loss cases.
    # U~Unif(0,1), q=.9; h=(L-q)+/.1, same marginal distributions.
    # Var(h)=1/(30)-.05**2? E h^2 = .1/3, E h=.05.
    var=.1/3-.05**2
    out['paired_tail_scores']={'same_marginal_variance':var,'independent_difference_variance':2*var,'identical_loss_pair_variance':0.,'opposite_loss_pair_variance':2*var+2*.05**2,'note':'Exact population moments: L_A=U; L_B=U or 1-U; disjoint exceedances in opposite case. Applies to fixed optimal thresholds, not arbitrary fitted ones.'}
    # Separate population tail objectives versus tail of difference.
    l1=np.array([1.,0.]); l2=np.array([0.,1.]); pp=np.array([.5,.5])
    out['tail_difference_counterexample']={'difference_of_cvars':cvar(l1,pp)-cvar(l2,pp),'cvar_of_difference':cvar(l1-l2,pp)}
    # Ceil top-k historical M4a differs from fractional CVaR at nominal .1.
    n=101; k=int(np.ceil(.1*n)); losses=np.arange(n,dtype=float)/100
    assert abs(cvar(losses,np.full(n,1/n),k/n)-np.mean(losses[-k:]))<1e-12
    out['m4a_topk']={'n':n,'k':k,'effective_tail_mass':k/n,'top_k':float(np.mean(losses[-k:])),'nominal_cvar':cvar(losses,np.full(n,1/n),.1)}
    # Stress-test exact tail decomposition beyond binary example.
    rng=np.random.default_rng(5621)
    residuals=[]; gaps=[]
    for _ in range(40):
        tt=np.tile(np.linspace(0,1,5),3); ii=np.repeat(np.arange(3),5)
        pp=rng.dirichlet(np.ones(len(tt)))
        pred=rng.uniform(0,1,3)[ii]; ll=np.abs(tt-pred)
        order=np.argsort(ll); q=float(ll[order[np.searchsorted(np.cumsum(pp[order]),.9)]])
        c=cvar(ll,pp); opt,_,_=tail_opt(tt,ii,pp)
        h=q+10*fixed_tau_opt(tt,ii,pp,q)
        ag=c-h; tg=h-opt
        assert min(ag,tg)>=-1e-9
        residuals.append(abs(c-opt-ag-tg)); gaps.append([ag,tg])
    out['random_finite_state_check']={'seed':5621,'cases':len(gaps),'max_decomposition_residual':max(residuals),'min_action_and_threshold_gaps':np.min(gaps,axis=0).tolist(),'both_gaps_positive_cases':int(np.sum(np.all(np.array(gaps)>1e-9,axis=1))),'scope':'algebraic/numerical consistency, not physical or predictive validation'}
    out['status']='all assertions passed'
    path=Path(__file__).with_name('R21_RISK_MECHANISM.json'); tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n'); tmp.replace(path)
    print(json.dumps(out,indent=2,allow_nan=False))

if __name__=='__main__': main()
