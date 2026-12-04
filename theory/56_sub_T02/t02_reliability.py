"""T02 independent synthetic checks; no JAPI/real data. Run python t02_reliability.py."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import itertools as it, json, pathlib, platform
import numpy as np
rng=np.random.default_rng(566702)

def eqpair(a,b,v,sign):
    c=(a*b+sign*np.sqrt((v-a*a)*(v-b*b)))/v
    C=np.array([[1.,c],[c,1.]])
    B=np.array([[a,b]])
    return C,B

def val(C,B,N=None):
    return float(np.trace(B@np.linalg.solve(C if N is None else C+N,B.T)))

def spectral(C,B,t):
    l,U=np.linalg.eigh(C); w=np.sum((B@U)**2,axis=0)/l
    return float(np.sum(w*t/(l+t))),float(np.sum(w/l)*t)

pairs=[]
for eps in [.1,.01,.001]:
    a=.4;b=a+eps;v=.8
    row={'epsilon':eps,'target_variance':1.,'nominal_value':v}
    for label,s in [('fragile',1),('stable',-1)]:
        C,B=eqpair(a,b,v,s); K=np.linalg.solve(C,B.T).T
        assert np.linalg.eigvalsh(np.block([[np.ones((1,1)),B],[B.T,C]])).min()>0
        assert abs(val(C,B)-v)<1e-8
        row[label]={'correlation':C[0,1],'noise_slope':float(np.sum(K*K)), 'eigenvalues':np.linalg.eigvalsh(C).tolist(), 'risk_by_noise':[{ 'variance':t,'recalibrated':1-val(C,B,t*np.eye(2)), 'frozen':1-v+t*float(np.sum(K*K))} for t in [0,1e-6,1e-5,1e-4,.001,.01,.1]],'known_dropout_risk_q_0.9':1-(.9**2*v+.9*.1*(a*a+b*b))}
        for direction,u in [('common',np.array([1.,1.])/np.sqrt(2)),('differential',np.array([1.,-1.])/np.sqrt(2))]:
            row[label][direction+'_risk_at_1e_3']=1-val(C,B,.001*np.outer(u,u))
    assert row['fragile']['common_risk_at_1e_3'] < row['stable']['common_risk_at_1e_3']
    assert row['fragile']['differential_risk_at_1e_3'] > row['stable']['differential_risk_at_1e_3']
    pairs.append(row)
# Gaussian perturbation identities, directional noise bound, shift formula and dropout expansion.
err_spec=err_shift=0.; bounds=0; fail_viol=0; max_fail_ratio=0.
for _ in range(1000):
    H=rng.normal(size=(4,6)); W=rng.normal(size=(2,6)); C=H@H.T+.2*np.eye(4); B=W@H.T
    K=np.linalg.solve(C,B.T).T; t=10**rng.uniform(-4,1); N0=rng.normal(size=(4,4)); N=t*N0@N0.T
    E,V=np.linalg.eigh(C); Cih=(V/np.sqrt(E))@V.T; L=Cih@N@Cih; eig=np.linalg.eigvalsh(L); v=val(C,B)
    delta=v-val(C,B,N); fr=float(np.trace(K@N@K.T))
    bounds+=int(delta < v*eig[0]/(1+eig[0])-1e-9 or delta > v*eig[-1]/(1+eig[-1])+1e-9 or delta>fr+1e-9)
    d,f=spectral(C,B,t);err_spec=max(err_spec,abs(d-(v-val(C,B,t*np.eye(4)))),abs(f-t*np.sum(K*K)))
    D=.05*rng.normal(size=H.shape); E0=W-K@H; err_shift=max(err_shift,abs(np.sum((W-K@(H+D))**2)-np.sum(E0**2)-(np.sum((K@D)**2)-2*np.sum(E0*(K@D)))))
    p=rng.uniform(0,.2,4); full=v; gaps=[]; exact=0.
    for bits in it.product([0,1],repeat=4):
        I=np.where(np.array(bits)==0)[0]; mask=np.array(bits,dtype=bool); g=full-(val(C[np.ix_(I,I)],B[:,I]) if len(I) else 0.)
        exact+=g*np.prod(np.where(mask,p,1-p))
        if mask.sum()==1: gaps.append((np.where(mask)[0][0],g))
    approx=sum(p[i]*g for i,g in gaps); bound=2*full*sum(p[i]*p[j] for i,j in it.combinations(range(4),2));fail_viol+=int(abs(exact-approx)>bound+1e-9);max_fail_ratio=max(max_fail_ratio,abs(exact-approx)/bound)
# Fixed 30 spatial fields, exact enumeration of all 3-region choices among 16 positions.
# physical field on 4 rows x 6 cols (candidate cols 1..4), linear smooth pressure modes.
# normal readout includes iid base noise; shifted readout interpreted by nominal decoder.
# normalize task total variance to 1; near-opt tolerance absolute .025 MSE.
coords=np.array(list(it.product(range(4),range(6))),float); cand=[i for i,(r,c) in enumerate(coords) if 1<=c<=4]; sets=list(it.combinations(cand,3))
trials=[]
for rep in range(30):
    centers=rng.uniform([0,0],[3,5],(6,2)); widths=rng.uniform(.5,2.0,6)
    amps=rng.uniform(.5,1.5,(1,6))
    def field(points): return np.exp(-np.sum((points[:,None,:]-centers[None,:,:])**2,axis=2)/(2*widths[None,:]**2))*amps
    H=field(coords)
    W=rng.normal(size=(2,6)); W/=np.linalg.norm(W); base=.03
    rows=[]
    for S in sets:
        X=H[list(S)]; C=X@X.T+base*np.eye(3); B=W@X.T; K=np.linalg.solve(C,B.T).T
        nom=1-val(C,B); shift=[]
        for z in [-1,1]:
            Xp=H[np.array(S)+z]; shift.append(float(np.sum((W-K@Xp)**2)+base*np.sum(K*K)))
        noise=nom+.05*np.sum(K*K)
        drop=[]
        for j in range(3):
            I=[i for i in range(3) if i!=j]; drop.append(1-val(C[np.ix_(I,I)],B[:,I]))
        worst=max([nom,noise,*shift,*drop])
        unseen=[]
        for dy,dx in [(-.5,0),(.5,0),(-.5,.5),(.5,-.5)]:
            Xp=field(coords[list(S)]+[dy,dx]); unseen.append(float(np.sum((W-K@Xp)**2)+base*np.sum(K*K)))
        rows.append([nom,worst,max(shift),max(drop),noise,max(unseen)])
    R=np.array(rows); nominal=int(np.argmin(R[:,0])); near=np.where(R[:,0]<=R[nominal,0]+.025+1e-12)[0]; robust=int(near[np.argmin(R[near,1])]); uncon=int(np.argmin(R[:,1]));
    trials.append({'rep':rep,'near_count':len(near),'nominal_layout':sets[nominal],'robust_layout':sets[robust],'nominal_metrics':R[nominal].tolist(),'robust_metrics':R[robust].tolist(),'unconstrained_metrics':R[uncon].tolist()})
A=np.array([r['nominal_metrics'] for r in trials]);B=np.array([r['robust_metrics'] for r in trials]); count=np.array([r['near_count'] for r in trials]);
# exact counting example: m independent task coordinates, two alternatives per coordinate.
# candidate family choose exactly one per group, per swap extra risk d.
from math import comb
m=12; d=.004; tol=.02; counts=sum(comb(m,j) for j in range(6));assert counts==sum(sum(bits)*d<=tol+1e-12 for bits in it.product([0,1],repeat=m))
res={'seed':566702,'python':platform.python_version(),'numpy':np.__version__,'equal_pairs':pairs,'random_checks':{'n':1000,'spectral_max_abs_error':err_spec,'directional_bound_violations':bounds,'shift_max_abs_error':err_shift,'dropout_bound_violations':fail_viol,'dropout_bound_max_utilization':max_fail_ratio},'spatial':{'n_fields':30,'n_layouts_per_field':len(sets),'tolerance':.025,'metric_order':['nominal','worst','worst_shift','worst_single_known_dropout','frozen_noise','held_out_vertical_diagonal_shift'],'median_near_count':float(np.median(count)),'range_near_count':[int(count.min()),int(count.max())],'nominal_mean':A.mean(0).tolist(),'robust_mean':B.mean(0).tolist(),'worst_improved':int(np.sum(B[:,1]<A[:,1]-1e-12)),'worst_not_improved':int(np.sum(np.abs(B[:,1]-A[:,1])<=1e-12)),'shift_improved':int(np.sum(B[:,2]<A[:,2]-1e-12)),'shift_worsened':int(np.sum(B[:,2]>A[:,2]+1e-12)),'held_out_improved':int(np.sum(B[:,5]<A[:,5]-1e-12)),'held_out_worsened':int(np.sum(B[:,5]>A[:,5]+1e-12)),'max_nominal_sacrifice':float(np.max(B[:,0]-A[:,0])),'trials':trials},'count_example':{'m':m,'per_swap_gap':d,'tolerance':tol,'near_count':counts,'all':2**m},'chance_certificate_illustrative':{'n':102,'zero_failures_upper_single':1-.05**(1/102),'zero_failures_upper_20_candidates':1-(.05/20)**(1/102),'min_n_zero_failures_for_5pct_20_candidates':int(np.ceil(np.log(.05/20)/np.log(.95)))}}
assert bounds==fail_viol==0 and err_spec<1e-8 and err_shift<1e-8
p=pathlib.Path(__file__).with_name('T02_EVIDENCE.json'); tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(res,indent=2));tmp.replace(p)
print(json.dumps({k:v for k,v in res.items() if k not in ['equal_pairs','spatial']},indent=2));print('spatial', {k:v for k,v in res['spatial'].items() if k!='trials'});print('pair eps=.01',pairs[1])
