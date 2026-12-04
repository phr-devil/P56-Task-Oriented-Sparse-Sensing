"""56-sub T01: independent CPU mechanism checks; no project data/models.
Run: python t01_conditional_value.py (writes T01_EVIDENCE.json next to script).
"""
from itertools import combinations, product
from pathlib import Path
import json, math, platform
import numpy as np
RNG=np.random.default_rng(566601)

def subsets(s):
    return [tuple(a) for k in range(len(s)+1) for a in combinations(s,k)]

def gain(C, V):
    return float(np.sum(C * np.linalg.solve(V, C.T).T)) if V.size else 0.

def value(K, s, d=1):
    s=np.array(s,dtype=int)+d
    return gain(K[:d,s], K[np.ix_(s,s)])

def family(e, swap=False, tau=0.):
    # T, anchor X0, candidates X1 and X2. Each marginal var=1 before added noise.
    # Xi = sqrt(1-q_i e^2) X0 + e*(a_i*T + sqrt(q_i-a_i^2)*Ni)
    a=np.array([1.,.8]); q=np.array([8.,2.] if swap else [2.,8.])
    B=np.zeros((4,4)); B[0,0]=B[1,1]=1.
    B[2:,0]=e*a; B[2:,1]=np.sqrt(1-q*e**2)
    B[2,2]=e*np.sqrt(q[0]-a[0]**2); B[3,3]=e*np.sqrt(q[1]-a[1]**2)
    K=B@B.T; K[2:,2:]+=np.eye(2)*tau
    return K

def main():
    out={'seed':566601,'python':platform.python_version(),'numpy':np.__version__,'scope':'synthetic exact Gaussian / finite population; no real data'}
    rows=[]
    for e in [.2,.1,.03,.01,.003,.001]:
        S,T=family(e),family(e,True)
        s=[value(S,(i,)) for i in range(3)]; t=[value(T,(i,)) for i in range(3)]
        g=[value(S,(0,i))-value(S,(0,)) for i in (1,2)]; h=[value(T,(0,i))-value(T,(0,)) for i in (1,2)]
        assert np.allclose(s,t,atol=1e-13); assert s[1]>s[2]; assert g[0]>g[1] and h[0]<h[1]
        assert np.allclose(g,[.5,.08],rtol=1e-8); assert np.allclose(h,[.125,.32],rtol=1e-8)
        # Scalar Gaussian absolute-error gain also reverses (and isotropic vector L2 norm).
        ab=lambda x: math.sqrt(2/math.pi)*(1-math.sqrt(1-x))
        rows.append({'epsilon':e,'covariance_operator_shift':float(np.linalg.norm(S-T,2)),'singletons':s,'source_conditional':g,'target_conditional':h,'source_abs_gain':[ab(x) for x in g],'target_abs_gain':[ab(x) for x in h]})
    out['rank_reversal']=rows
    e=.1; cross=(.64*8-2)/.36
    sweep=[]
    for r in [0.,.5,1.,2.,4.,cross,16.,32.,100.]:
        K=family(e,True,r*e**2); h=[value(K,(0,i)) for i in (1,2)]
        expected=[1/(8+r),.64/(2+r)]
        assert np.allclose(h,expected)
        sweep.append({'tau_over_epsilon2':r,'conditional_gains':h})
    out['noise_crossover']={'tau_star_over_epsilon2':cross,'sweep':sweep}
    # Reliability / conditioning bound for general rectangular cross covariances C.
    worst=0.; violations=0; mxerr=0.; signs={'positive':0,'negative':0}; flips=0
    for _ in range(1000):
        Vs=[]; Cs=[]
        for __ in range(2):
            A=RNG.normal(size=(3,3)); V=A@A.T+.1*np.eye(3); C=RNG.normal(size=(4,3)); Vs.append(V); Cs.append(C)
        V,W=Vs; C,D=Cs
        lam=min(np.linalg.eigvalsh(V)[0],np.linalg.eigvalsh(W)[0]); M=max(np.linalg.norm(C,'fro'),np.linalg.norm(D,'fro'))
        bound=2*M*np.linalg.norm(C-D,'fro')/lam + M*M*np.linalg.norm(V-W,2)/lam**2
        err=abs(gain(C,V)-gain(D,W)); worst=max(worst,err/bound); violations+=int(err>bound+1e-10)
        # PSD joint by construction: target/measurement derived from same latent normals.
        B=RNG.normal(size=(5,5)); K=B@B.T+.1*np.eye(5); a,b=K[3,3],K[4,4]; c=K[3,4]; u,v=K[:3,3],K[:3,4]
        exact=value(K,(0,1),3)-value(K,(0,),3)-value(K,(1,),3)
        formula=(c*c*(u@u/a+v@v/b)-2*c*(u@v))/(a*b-c*c)
        mxerr=max(mxerr,abs(exact-formula)); signs['positive' if exact>0 else 'negative']+=1
        # Increasing only independent candidate noise cannot change negative -> positive interaction.
        Kn=K.copy(); Kn[3,3]+=10.; Kn[4,4]+=10.
        noisy=value(Kn,(0,1),3)-value(Kn,(0,),3)-value(Kn,(1,),3)
        assert not (exact < -1e-10 and noisy > 1e-10)
        flips+=int(exact>1e-10 and noisy< -1e-10)
    assert violations==0 and mxerr<1e-10
    out['checks']={'cases':1000,'perturbation_bound_violations':violations,'max_bound_utilization':worst,'pair_formula_max_abs_error':mxerr,'pair_sign_counts':signs,'positive_to_negative_noise_flips':flips}
    # All low-order joint marginals (T,X_S), |S|<=2, identical across domains.
    X=np.array(list(product([-1,1],repeat=4))); Y1=X[:,0]*X[:,1]*X[:,2]; Y2=X[:,0]*X[:,1]*X[:,3]
    def table(y,s):
        vals=np.column_stack([y,X[:,s]]) if s else y[:,None]
        return sorted(map(tuple,vals.tolist()))
    def finite_value(y,s):
        groups={}
        for i in range(len(y)): groups.setdefault(tuple(X[i,list(s)]),[]).append(y[i])
        return sum(len(g)*np.mean(g)**2 for g in groups.values())/len(y)
    low=[s for s in subsets(range(4)) if len(s)<=2]
    assert all(table(Y1,s)==table(Y2,s) for s in low)
    vals=[[finite_value(y,(0,1,i)) for i in (2,3)] for y in (Y1,Y2)]
    assert vals==[[1.,0.],[0.,1.]]
    out['high_order']={'identical_joint_marginals_count':len(low),'third_sensor_values':vals,'worst_case_randomized_regret_at_least':.5}
    # Suppressor pair + decoy. X1=U+0.1T+.01N1, X2=U-.1T+.01N2, X3=T+sqrt(1.5)N3.
    B=np.array([[1,0,0,0,0],[.1,1,.01,0,0],[-.1,1,0,.01,0],[1,0,0,0,math.sqrt(1.5)]])
    K=B@B.T; V={s:value(K,s) for s in subsets(range(3))}; m={s:sum((-1)**(len(s)-len(a))*V[a] for a in subsets(s)) for s in V}
    def expected(s,q):
        return sum(V[a]*math.prod(q[i] if i in a else 1-q[i] for i in s) for a in subsets(s))
    def poly(s,q):
        return sum(m[a]*math.prod(q[i] for i in a) for a in subsets(s))
    err=0.
    for _ in range(1000):
        q=RNG.random(3); s=tuple(i for i in range(3) if RNG.random()>.25)
        err=max(err,abs(expected(s,q)-poly(s,q)))
    assert err<1e-12
    greedy=[max(range(3),key=lambda i:V[(i,)])]; greedy.append(max((i for i in range(3) if i not in greedy),key=lambda i:V[tuple(sorted(greedy+[i]))])); greedy=tuple(sorted(greedy))
    optimal=max(combinations(range(3),2),key=lambda s:V[s]); assert greedy!=optimal
    reliability=[]
    for q12 in [1.,.9,.7,.5,.3,.1]:
        q=[q12,q12,1.]; best=max(combinations(range(3),2),key=lambda s:expected(s,q))
        reliability.append({'pair_channel_survival':q12,'pair_value':expected((0,1),q),'decoy_plus_one_value':expected((0,2),q),'best':list(best)})
    # Exact crossing: Vpair(q)=2*q*V1+q^2*I12; Vdecoy(q)=V3+q*(V13-V3).
    qstar=float([r.real for r in np.roots([m[(0,1)],2*V[(0,)]-V[(0,2)]+V[(2,)],-V[(2,)]]) if abs(r.imag)<1e-12 and 0<r.real<1][0]); assert abs(expected((0,1),[qstar,qstar,1])-expected((0,2),[qstar,qstar,1]))<1e-12
    out['layout']={'values':{str(s):v for s,v in V.items()},'greedy':list(greedy),'optimal':list(optimal),'greedy_value':V[greedy],'optimal_value':V[optimal],'greedy_regret':V[optimal]-V[greedy],'multilinear_max_abs_error':err,'survival_crossover':qstar,'reliability':reliability}
    # saturation counterexample: empirical/generalization risk low does not enforce ratio of gains.
    r_s=[1.,0.]; r_t=[10.,9.]; assert r_s[0]<r_t[0] and r_s[0]-r_s[1]==r_t[0]-r_t[1]
    out['saturation_counterexample']={'source_risks':r_s,'target_risks':r_t,'both_gains':1.,'interpretation':'risk offset need not shrink gains'}
    dest=Path(__file__).with_name('T01_EVIDENCE.json'); tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(out,indent=2,allow_nan=False)); tmp.replace(dest)
    print(json.dumps({'rank_reversal':rows[-1],'checks':out['checks'],'noise_crossover':cross,'layout':out['layout'],'high_order':out['high_order']},indent=2))
if __name__=='__main__': main()
