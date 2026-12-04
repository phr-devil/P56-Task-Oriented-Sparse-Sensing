import numpy as np, json, itertools, math, platform
from pathlib import Path
from scipy.stats import spearmanr
rng=np.random.default_rng(566903)
# fixed context affine example with identical individual risks, opposite common risk
r=np.array([1.,0.]); p=np.array([0.,.5]); base=np.linalg.norm(r)
example={'single':float(np.linalg.norm(r+p)-base),'coherent':float(np.linalg.norm(r+2*p)-base),'cancel':float(np.linalg.norm(r+p-p)-base),'difference_mode_cancel_layout':float(np.linalg.norm(r+2*p)-base)}
# Exact contextual ranking reversal in shared masked linear decoder f(z)=z1+z2+z3, target=0.
# nominal per-channel values (1,-2,1), perturbations (-.5,+.5,0), isolated vs full (zero residual).
# stronger nonzero residual choose third 3: full residual 2; isolated losses both improve? use z=(1,-1,2), deltas=(.5,.25): isolated +.5,-.25; full +.5,+.25 no reverse. use deltas=(-.5,-1) isolated -.5,+1; full -.5,-1 -> reverse.
z=np.array([1.,-1.,2.]); d=np.array([-.5,-1.,0.]); context={'isolated':(abs(z+d)-abs(z)).tolist(),'in_layout':(abs(z.sum()+d)-abs(z.sum())).tolist()}
# same single AND pair measurements but differing global risk, pure third-order output interaction
# f(x)=1+ c*x0*x1*x2, nominal zero, all x=1.
# Mixed finite differences identity for arbitrary finite set functions.
mx=0
for _ in range(1000):
    k=5; f=rng.normal(size=1<<k); m=f.copy()
    for i in range(k):
        for mask in range(1<<k):
            if mask&(1<<i): m[mask]-=m[mask^(1<<i)]
    rec=m.copy()
    for i in range(k):
        for mask in range(1<<k):
            if mask&(1<<i): rec[mask]+=rec[mask^(1<<i)]
    mx=max(mx,float(np.max(abs(rec-f))))
# Smooth nonlinear fixed decoder per field, shared across candidate shift patterns.
# 30 independent problems, k=12, n=96 draws, 2 joints x 2D. Two interaction regimes.
# Each channel response is from explicit smooth Fourier pressure field. Decoder has tanh linear layer plus linear skip.
# Output-pair sketch uses local output changes and one randomly selected pair set (not test labels).
# Same measured probes used for scalar pair and output pair. Test masks are non-single/pair patterns.
# Choose 24 pairs via spatial distance and 24 random pairs, compare 24 direct test-pattern training probes? direct exact on queried masks cost =1 each; no interpolation baseline cheating.

def loss(e): return np.linalg.norm(e.reshape(e.shape[:-1]+(2,2)),axis=-1).mean(axis=(-1,-2))
def calc_case(k, strength, seed):
    rgen=np.random.default_rng(seed); n=96; hidden=20; p=4
    x=np.sort(rgen.uniform(0,1,k)); freq=np.array([1.,2.,3.]); coeff=rgen.normal(size=(n,6));
    def field(x):
        phase=2*np.pi*x[:,None]*freq
        return coeff@np.concatenate([np.sin(phase),np.cos(phase)],axis=1).T/np.sqrt(3)
    Z=field(x); D=field(x+.035)-Z
    A=rgen.normal(size=(k,p))/np.sqrt(k); W=rgen.normal(size=(k,hidden))/np.sqrt(k); V=rgen.normal(size=(hidden,p))/np.sqrt(hidden)
    def f(z): return z@A+strength*np.tanh(z@W)@V
    y=f(Z)+rgen.normal(scale=.35,size=(n,p)) # independent task residual; no fitted model; no label-dependent probe choice
    e=f(Z)-y; L0=float(loss(e))
    def out(mask): return f(Z+D*mask)-f(Z)
    eye=np.eye(k); singles=np.array([out(m) for m in eye]); single_r=loss(e[None]+singles)-L0
    pairs=list(itertools.combinations(range(k),2)); order=np.argsort([abs(x[i]-x[j]) for i,j in pairs]); chosen=[pairs[i] for i in order[:min(24,len(pairs))]]
    pair_out=np.array([out(eye[i]+eye[j])-singles[i]-singles[j] for i,j in chosen]); pair_r=np.array([loss(e+singles[i]+singles[j]+pair_out[a])-L0-single_r[i]-single_r[j] for a,(i,j) in enumerate(chosen)])
    # withheld perturbation masks: all common, half-to-all subsets, signed +/-1 not used here
    masks=np.vstack([np.ones(k),*[np.isin(np.arange(k),rgen.choice(k,m,replace=False)).astype(float) for m in [3,4,6,8,10,11] for _ in range(12)]])
    actual=np.array([loss(e+out(m))-L0 for m in masks]); add=masks@single_r
    os=np.einsum('mk,knp->mnp',masks,singles); feats=np.array([masks[:,i]*masks[:,j] for i,j in chosen]).T
    scalar2=add+feats@pair_r; output1=loss(e[None]+os)-L0; output2=loss(e[None]+os+np.einsum('ma,anp->mnp',feats,pair_out))-L0
    # exact full output pair reference (not a cheap estimator)
    all_po=np.array([out(eye[i]+eye[j])-singles[i]-singles[j] for i,j in pairs]); all_feat=np.array([masks[:,i]*masks[:,j] for i,j in pairs]).T
    full2=loss(e[None]+os+np.einsum('ma,anp->mnp',all_feat,all_po))-L0
    preds=[add,scalar2,output1,output2,full2];
    # exact input chord JVP (1 baseline J evaluation, count separately, no hardware claim) using analytic derivative
    jvp=D[:,:,None]* (A[None,:,:]+strength*np.einsum('kh,nh,hp->nkp',W,1-np.tanh(Z@W)**2,V))
    chord=loss(e[None]+np.einsum('mk,nkp->mnp',masks,jvp))-L0; preds.append(chord)
    return {'mae':[float(np.mean(abs(t-actual))) for t in preds], 'rho':[float(spearmanr(t,actual).statistic) for t in preds], 'common_abs_err':[float(abs(t[0]-actual[0])) for t in preds], 'common_true':float(actual[0]), 'single_sum':float(add[0]), 'local_calls':k,'sparse_calls':k+len(chosen),'full_pair_calls':k+len(pairs),'test_masks':len(masks)}
results={}
for strength in [0.,.5,2.]:
    cases=[calc_case(12,strength,86000+i) for i in range(30)]
    results[str(strength)]={'means':{a:np.mean([c[a] for c in cases],axis=0).tolist() for a in ['mae','rho','common_abs_err']},'cases':cases}
# Fixed-size aggregate estimator: exact enumeration for arbitrary interaction coefficients, all mask values.
# A_m=L+ (k)_2/(m)_2 (mean_D_m-m/k L). Bias from orders >=3, exact for deg2.
for m in [3,6,9]:
    k=12; q=math.comb(k,2)/math.comb(m,2)
    coeff=[q*math.comb(m,j)/math.comb(k,j) if j<=m else 0 for j in range(2,k+1)]
    if m==3: group={}
    group[str(m)]={'degree_weights':coeff,'pair_scale':q}
# Random masks and pair aggregate estimation under exactly quadratic / cubic model; test cost vs direct common mode.
k=12;m=6; masks=np.array([np.isin(np.arange(k),a) for a in itertools.combinations(range(k),m)],float)
pairs=np.array(list(itertools.combinations(range(k),2))); triples=np.array(list(itertools.combinations(range(k),3)))
P=masks[:,pairs[:,0]]*masks[:,pairs[:,1]]; Q=masks[:,triples[:,0]]*masks[:,triples[:,1]]*masks[:,triples[:,2]]
a=rng.normal(0,.1,k); b=rng.normal(0,.03,len(pairs)); c=rng.normal(0,.01,len(triples)); factor=math.comb(k,2)/math.comb(m,2)
for degree in [2,3]:
    vals=masks@a+P@b+(Q@c if degree==3 else 0); target=a.sum()+b.sum()+(c.sum() if degree==3 else 0); exact=a.sum()+factor*(vals.mean()-m/k*a.sum()); expected=0 if degree==2 else ( (m-2)/(k-2)-1)*c.sum(); assert abs(exact-target-expected)<1e-12
    group['degree'+str(degree)]={'target':float(target),'all_subset_estimate':float(exact),'bias':float(exact-target),'theory_bias':float(expected),'mc':{}}
    for n in [8,32,128]:
        ix=rng.integers(len(vals),size=(3000,n)); est=a.sum()+factor*(vals[ix].mean(1)-m/k*a.sum()); cv=a.sum()+factor*(vals-masks@a)[ix].mean(1); group['degree'+str(degree)]['mc'][str(n)]={'rmse':float(np.sqrt(np.mean((est-target)**2))), 'sd':float(est.std()),'control_variate_rmse':float(np.sqrt(np.mean((cv-target)**2))), 'control_variate_sd':float(cv.std())}
# Verify pair/triple remainder bounds for arbitrary output set functions via context maxima.
max_violation=-np.inf; max_v2=-np.inf
for _ in range(200):
    k=5; vtest=rng.normal(size=(1<<k,3)); nom=vtest[0]; singles=[vtest[1<<i]-nom for i in range(k)]
    def mdiff(mask, inds):
        return sum(((-1)**(len(inds)-len(sub)))*vtest[mask|sum(1<<i for i in sub)] for j in range(len(inds)+1) for sub in itertools.combinations(inds,j))
    def bound(order):
        return sum(max(np.linalg.norm(mdiff(mask,inds)) for mask in range(1<<k) if not any(mask&(1<<i) for i in inds)) for inds in itertools.combinations(range(k),order))
    e1=vtest[-1]-nom-sum(singles); e2=e1-sum(mdiff(0,ij) for ij in itertools.combinations(range(k),2))
    max_violation=max(max_violation,np.linalg.norm(e1)-bound(2)); max_v2=max(max_v2,np.linalg.norm(e2)-bound(3))
assert max_violation<=1e-12 and max_v2<=1e-12
# correlated candidate noise: exact Gaussian regret bound, true risks fixed across correlation conditions.
M=32; means=np.linspace(0,.30,M); n=20; sig=.5; mc=50000
u=rng.normal(size=(mc,1)); v=rng.normal(size=(mc,M)); stats={}
for rho in [0,.5,.9,.99,1.]:
    err=sig/np.sqrt(n)*(np.sqrt(rho)*u+np.sqrt(1-rho)*v); ix=np.argmin(means+err,axis=1); regret=means[ix]; stats[str(rho)]={'avg_regret':float(regret.mean()),'p_wrong':float(np.mean(ix!=0)), 'winner_noise':float(err[np.arange(mc),ix].mean()),'pair_se':float(sig*np.sqrt(2*(1-rho)/n)), 'bound_expected_regret':float(sig*np.sqrt(2*(1-rho)/n)*np.sqrt(2*np.log(M)))}
# exact negative correlations example and bound checks for Gaussian paired contrasts
# D_s difference common reference removes error shared across all candidates; zero common at rho=1.
result={'seed':566903,'python':platform.python_version(),'numpy':np.__version__,'example':example,'context_reversal':context,'mobius_max_error':mx,'mixed_context_bound_checks':{'cases':200,'max_order1_violation':float(max_violation),'max_order2_violation':float(max_v2)},'methods':['scalar1','scalar2_near24','output1','output2_near24','output2_all','analytic_chord1'],'nonlinear':results,'subset':group,'paired_selection':stats}
Path(__file__).with_name('T03_INCREMENT_EVIDENCE.json').write_text(json.dumps(result,indent=2,allow_nan=False))
print(json.dumps({k:v for k,v in result.items() if k not in ['nonlinear']},indent=1));print('means', {s:r['means'] for s,r in results.items()})
