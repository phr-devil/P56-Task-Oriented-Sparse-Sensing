import numpy as np, json, math, itertools, sys
from pathlib import Path
from scipy.optimize import linprog
rng=np.random.default_rng(560404)
out=Path(__file__).parent

def choose(n,j): return math.comb(n,j) if 0<=j<=n else 0

def masks(k): return ((np.arange(2**k)[:,None]>>np.arange(k))&1).astype(float)

def mobius(a,k):
    b=a.copy()
    for i in range(k):
        for s in range(2**k):
            if s&(1<<i): b[s]-=b[s^(1<<i)]
    return b

def exact_checks():
    k=8; X=masks(k); size=X.sum(1).astype(int); mx=0.; mx2=0.; mx3=0.
    for _ in range(200):
        D=rng.normal(size=2**k);D-=D[0]; b=mobius(D,k); F=np.array([D[size==m].mean() for m in range(k+1)])
        A=np.array([b[size==j].sum() for j in range(k+1)])
        pred=np.array([sum(choose(m,j)/choose(k,j)*A[j] for j in range(m+1)) for m in range(k+1)])
        mx=max(mx,float(np.max(abs(F-pred))))
        for m in range(k-1):
            vals=[]
            for s in np.where(size==m)[0]:
                rem=[i for i in range(k) if not s&(1<<i)]
                for i,j in itertools.combinations(rem,2):
                    vals.append(D[s|(1<<i)|(1<<j)]-D[s|(1<<i)]-D[s|(1<<j)]+D[s])
            mx2=max(mx2,abs(np.mean(vals)-(F[m+2]-2*F[m+1]+F[m])))
        mx3=max(mx3,abs(k*F[1]-F[k]+sum((k-1-m)*(F[m+2]-2*F[m+1]+F[m]) for m in range(k-1))))
    assert max(mx,mx2,mx3)<1e-9
    # sharp concave envelope: f(0)=0, f(1)=1, f(12)=4
    k=12; eye=np.eye(k+1); Aeq=eye[[0,1,k]]; beq=[0,1,4]; Aub=np.vstack([eye[:-1]-eye[1:],eye[2:]-2*eye[1:-1]+eye[:-2]])
    errors=[]; ranges=[]
    for m in range(1,k+1):
        l=linprog(eye[m],A_ub=Aub,b_ub=np.zeros(len(Aub)),A_eq=Aeq,b_eq=beq,bounds=(None,None),method='highs')
        h=linprog(-eye[m],A_ub=Aub,b_ub=np.zeros(len(Aub)),A_eq=Aeq,b_eq=beq,bounds=(None,None),method='highs')
        assert l.success and h.success
        lo=1+(m-1)*3/11; hi=min(m,4);errors.extend([abs(l.fun-lo),abs(-h.fun-hi)]); ranges.append([m,lo,hi])
    assert max(errors)<1e-10
    f=np.array([0.,1.,1.,2.]); assert all(f[a+b]<=f[a]+f[b]+1e-12 for a in range(4) for b in range(4-a)); assert np.diff(f,2)[1]>0
    return dict(monotone_subadditive_nonconcave=f.tolist(),mobius_curve_max_error=mx,curvature_max_error=mx2,saturation_max_error=mx3,concave_lp_max_error=max(errors),concave_ranges=ranges)

def experiment():
    k=10; X=masks(k); sizes=X.sum(1).astype(int); single=2**np.arange(k); groups=[np.flatnonzero(sizes==m) for m in range(1,k)]; P=len(groups); results={}
    for kind in ['affine','coherent_quadratic','mixed_quadratic','nonlinear']:
        rows=[]; errors=[]; rng2=np.random.default_rng(729)
        for run in range(24):
            n=48; d=3
            r=rng2.normal(0,.55,(n,d)); u=rng2.normal(0,.15,(k,n,d)); e=r[None]+np.einsum('ak,knd->and',X,u)
            if kind!='affine':
                if kind=='coherent_quadratic':
                    # all pairs have the same vector on each frame
                    v=rng2.normal(0,.045,(n,d)); e+=((sizes*(sizes-1)/2)[:,None,None])*v[None]
                if kind=='mixed_quadratic':
                    for i,j in itertools.combinations(range(k),2):
                        v=rng2.normal(0,.08,(n,d)); e+=(X[:,i]*X[:,j])[:,None,None]*v
                if kind=='nonlinear':
                    a=np.einsum('ak,knd->and',X,rng2.normal(0,.42,(k,n,d)))
                    e+=.6*(np.tanh(a+.4)-np.tanh(.4))
            truth=np.linalg.norm(e,axis=-1).mean(1); u0=e[single]-e[0]; base=e[0][None]+np.einsum('ak,knd->and',X,u0)
            full=e[-1]-base[-1]; p2=sizes*(sizes-1)/(k*(k-1)); anchor=base+p2[:,None,None]*full
            b=np.linalg.norm(base,axis=-1).mean(1); c=np.linalg.norm(anchor,axis=-1).mean(1)
            if kind in ("affine","coherent_quadratic","mixed_quadratic"):
                for idx in groups:
                    assert np.max(np.abs((e[idx]-anchor[idx]).mean(0)))<1e-10
            f=[]; lo=[]; hi=[]; ep=[]; ba=[]; an=[]; rmsb=[]; rmsc=[]
            for m,idx in enumerate(groups,1):
                q=m/k; ub=u0.mean(0); v=(u0**2).sum(axis=(0,2))-k*(ub**2).sum(-1); var=m*(k-m)/(k*(k-1))*v
                mu=e[0]+q*u0.sum(0); lower=np.linalg.norm(mu,axis=-1).mean(); upper=np.sqrt(np.maximum(0,(mu**2).sum(-1)+var)).mean();
                f.append(truth[idx].mean());ba.append(b[idx].mean());an.append(c[idx].mean());lo.append(lower);hi.append(upper)
                ep.append(np.linalg.norm(e[idx]-base[idx],axis=-1).mean()); rmsb.append(np.std(truth[idx]-b[idx]));rmsc.append(np.std(truth[idx]-c[idx]));
                assert lower-1e-10<=b[idx].mean()<=upper+1e-10
                assert abs(truth[idx].mean()-b[idx].mean())<=ep[-1]+1e-10
            f,ba,an,lo,hi,ep=map(np.array,(f,ba,an,lo,hi,ep))
            # 4 high fidelity corrections per size; compare against direct, same total 47 calls (nominal excluded).
            # all proxy means enumerated cheaply, exact here; direct has 47 calls spread across 9 sizes.
            K=300; b_est=[]; c_est=[]; d_est=[]
            for j,idx in enumerate(groups):
                picks=rng2.choice(idx,size=(K,4),replace=True)
                b_est.append(ba[j]+(truth[picks]-b[picks]).mean(1));c_est.append(an[j]+(truth[picks]-c[picks]).mean(1))
                direct=rng2.choice(idx,size=(K,6 if j<2 else 5),replace=True);d_est.append(truth[direct].mean(1))
            rms=lambda q: float(np.sqrt(np.mean((np.array(q).T-f)**2)))
            rows.append(dict(base_mae=float(np.mean(abs(ba-f))),anchor_mae=float(np.mean(abs(an-f))),bound_width=float(np.mean(hi-lo)),base_residual_sd=float(np.mean(rmsb)),anchor_residual_sd=float(np.mean(rmsc)),direct_rmse=rms(d_est),base_cv_rmse=rms(b_est),anchor_cv_rmse=rms(c_est),anchor_worse_sizes=int(np.sum(abs(an-f)>abs(ba-f)+1e-12))))
        results[kind]={key:float(np.mean([x[key] for x in rows])) for key in rows[0]};results[kind]['individual_runs']=rows
    return dict(k=k,frames=n,independent_synthetic_runs_per_kind=24,subset_masks=2**k,interior_sizes=P,correction_draws_per_size=4,monte_carlo_repeats=300,forward_cost_anchor=47,forward_cost_direct=47,forward_cost_base=46,results=results)

if __name__=='__main__':
    data=dict(seed=560404,simulation_seed=729,python=sys.version,numpy=np.__version__,checks=exact_checks(),experiment=experiment())
    (out/'T04_EVIDENCE.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    print(json.dumps({'checks':data['checks'],'experiment':{k:{x:y for x,y in v.items() if x!='individual_runs'} for k,v in data['experiment']['results'].items()}},indent=2))
