"""T03 independent synthetic evidence. No JAPI or real data. Python/NumPy/SciPy.
Run: python t03_nonlinear_reliability.py (writes JSON beside script).
"""
import itertools,json,platform,time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
SEED=566803
rng=np.random.default_rng(SEED)

def mean_norm(x):
    return np.linalg.norm(x.reshape(*x.shape[:-1],2,2),axis=-1).mean()

def point_norm(x): return np.linalg.norm(x.reshape(*x.shape[:-1],2,2),axis=-1)

def metrics(p,y):
    return {'mae':float(np.mean(np.abs(p-y))), 'max_abs':float(np.max(np.abs(p-y))), 'rho':float(spearmanr(p,y).statistic)}

# Exact odd/even identity even for nonsmooth Euclidean risk. Random residuals,
# including zero and near-zero (avoid division by zero by continuous convention).
r=rng.normal(size=(10000,4));r[:100]=0;r[100:200]*=1e-12
b=rng.normal(size=r.shape)*.2; a=rng.normal(size=r.shape)*.3
num=4*np.sum((r+b)*a,axis=1);den=np.linalg.norm(r+b+a,axis=1)+np.linalg.norm(r+b-a,axis=1)
exact=np.linalg.norm(r+b+a,axis=1)-np.linalg.norm(r+b-a,axis=1)
odd_even_error=float(np.max(np.abs(exact-np.divide(num,den,out=np.zeros_like(num),where=den>0))))
# zero-residual kink, and cubic asymmetry with zero first derivative.
examples={'zero_residual':{'h':.1,'R_plus':.1,'R_minus':.1,'R0':0},'zero_first_derivative':{'h':.1,'R_plus':1+.1**3,'R_minus':1-.1**3,'R0':1},'linear_plus_residual':{'h':.1,'R_plus':1.1,'R_minus':.9,'R0':1}}

# Budget effect: independent Gaussian task coordinates, unit cost, known independent dropout.
# Nominal risk=sum omitted variances, robust risk includes expected failed variance.
w=np.array([.5,.3,.29]);q=np.array([1.,.2,1.]);eps=.02
budget=[]
for k in (1,2,3):
    sets=list(itertools.combinations(range(3),k))
    n=np.array([w.sum()-w[list(s)].sum() for s in sets]); rr=np.array([w.sum()-(w*q)[list(s)].sum() for s in sets]); i=int(n.argmin()); valid=np.flatnonzero(n<=n[i]+eps+1e-12);j=int(valid[rr[valid].argmin()]);budget.append({'k':k,'nominal_layout':sets[i],'robust_layout':sets[j],'gain':float(rr[i]-rr[j]),'nominal_cost':float(n[j]-n[i]),'nominal_best_robust_risk':float(rr[i]),'robust_risk':float(rr[j])})
# Arbitrarily many zero-value filler sensors: k=2..m+2, nominal layout ties
# may choose fragile B plus fillers or robust C plus fillers; if both B,C can be read,
# gap disappears. Persistent-gap construction: a mandatory cost-effective baseline
# uses top k-1 stable coordinates each > B,C; choose last B or C. For each k construct family.
persistent=[]
for k in (2,4,8,16,32):
    weights=np.r_[np.full(k-1,.6),.3,.29]; reliab=np.r_[np.ones(k-1),.2,1.]
    nom=weights.sum()-weights[:-1].sum();rob=weights.sum()-np.r_[weights[:k-1],weights[-1]].sum()
    gap=weights[-1]-weights[-2]*reliab[-2]
    persistent.append({'k':k,'nominal_cost':float(rob-nom),'absolute_gain':float(gap)})

# Spatial field: smooth random Fourier modes, two 2D output joints. Same data and
# target for all layouts; independent train and test latent draws. Frozen nonlinear
# random-feature decoder fitted once by ridge, not optimized under perturbations.
Ntrain,Ntest,d,m,hidden=320,96,6,10,12
pos=np.array([(x,y) for x in np.linspace(-1,1,5) for y in (-.6,.6)])
omega=rng.uniform(-1.4,1.4,size=(d,2));phase=rng.uniform(-np.pi,np.pi,d)
angles=pos@omega.T+phase
latent_tr=rng.normal(size=(Ntrain,d));latent=rng.normal(size=(Ntest,d))
Tmat=rng.normal(size=(d,4))/np.sqrt(d)
def target(u): return u@Tmat+.15*np.sin(u@Tmat)
ytr=target(latent_tr);y=target(latent)
ztr=latent_tr@np.sin(angles).T;z0=latent@np.sin(angles).T
layouts=list(itertools.combinations(range(m),3));models=[]
for S in layouts:
    W=rng.normal(size=(3,hidden))*.65; bias=rng.normal(size=hidden)*.2
    H=np.tanh(ztr[:,S]@W+bias); hh=np.c_[H,np.ones(Ntrain)]
    Wout=np.linalg.solve(hh.T@hh+.8*np.eye(hidden+1),hh.T@ytr)
    pre=z0[:,S]@W+bias;t=np.tanh(pre);fp=1-t*t;fpp=-2*t*fp
    residual=t@Wout[:-1]+Wout[-1]-y
    models.append((S,W,bias,Wout,fp,fpp,residual))
nom=np.array([mean_norm(M[-1]) for M in models]); eligible=np.flatnonzero(nom<=nom.min()+.10)
angles_dir=np.arange(16)*2*np.pi/16
D=np.c_[np.cos(angles_dir),np.sin(angles_dir)]
results=[]
for radius in (.02,.08,.20,.40):
    exact_r=np.empty((len(models),len(D)));p1=exact_r.copy();p2=exact_r.copy();rad=exact_r.copy();direction_norm=exact_r.copy(); pc=exact_r.copy(); rc=exact_r.copy(); chord_violations=0
    failures=0;max_error_minus_bound=-np.inf;abs_delta=[];abs_predict=[];sigcert=0;sigwrong=0;total_pairs=0
    t0=time.perf_counter()
    # scenario geometry/derivatives may be reused across layouts
    for j,v in enumerate(D):
        f=omega@v
        g=latent@(np.cos(angles)*f).T;h=latent@(-np.sin(angles)*f*f).T
        # uniform component bounds for the entire segment, not sampled derivatives
        d1=np.abs(latent)@np.broadcast_to(np.abs(f),(m,d)).T
        d2=np.abs(latent)@np.broadcast_to(f*f,(m,d)).T
        d3=np.abs(latent)@np.broadcast_to(np.abs(f)**3,(m,d)).T
        zshift=latent@np.sin(angles+radius*f).T
        for i,(S,W,bias,Wo,fp,fpp,r) in enumerate(models):
            A=g[:,S]@W;B=h[:,S]@W
            p=(fp*A)@Wo[:-1];q=(fp*B+fpp*A*A)@Wo[:-1]
            r1=r+radius*p;r2=r1+.5*radius**2*q
            actual=np.tanh(zshift[:,S]@W+bias)@Wo[:-1]+Wo[-1]-y
            exact_r[i,j]=mean_norm(actual);p1[i,j]=mean_norm(r1);p2[i,j]=mean_norm(r2)
            # |tanh'|<=1, |tanh''|<=1, |tanh'''|<=2; chain rule.
            Abar=d1[:,S]@np.abs(W);Bbar=d2[:,S]@np.abs(W);Cbar=d3[:,S]@np.abs(W)
            bound_vec=(2*Abar**3+3*Abar*Bbar+Cbar)@np.abs(Wo[:-1])*(radius**3/6)
            bound=mean_norm(bound_vec);rad[i,j]=bound
            direction_norm[i,j]=mean_norm(radius*p)
            # Chord variant: exact perturbed sensor input (offline replay), no
            # evaluation of shifted hidden activations. Taylor along input chord.
            inc=(zshift[:,S]-z0[:,S])@W
            rc2=r+(fp*inc+.5*fpp*inc**2)@Wo[:-1]
            cb=(np.abs(inc)**3/3)@np.abs(Wo[:-1])
            pc[i,j]=mean_norm(rc2);rc[i,j]=mean_norm(cb)
            chord_violations+=int(np.count_nonzero(point_norm(actual-rc2)-point_norm(cb)>1e-10))
            excess=point_norm(actual-r2)-point_norm(bound_vec)
            failures+=int(np.count_nonzero(excess>1e-10));max_error_minus_bound=max(max_error_minus_bound,float(excess.max()))
    # Include nominal scenario in worst-case risk. Feasible family fixed by exact nominal.
    wexact=np.maximum(nom,exact_r.max(1));w1=np.maximum(nom,p1.max(1));w2=np.maximum(nom,p2.max(1));wn=np.maximum(nom,nom+direction_norm.max(1))
    lo=np.maximum(nom,(p2-rad).max(1));hi=np.maximum(nom,(p2+rad).max(1))
    eligible_best=int(eligible[wexact[eligible].argmin()]);threshold=float(hi[eligible].min());surv=eligible[lo[eligible]<=threshold+1e-12]
    assert eligible_best in surv
    for j in range(len(D)//2):
        gap=exact_r[:,j]-exact_r[:,j+8]; pred=p2[:,j]-p2[:,j+8]; bnd=rad[:,j]+rad[:,j+8]
        mask=np.abs(pred)>bnd+1e-12;sigcert+=int(mask.sum());sigwrong+=int(np.count_nonzero(np.sign(gap[mask])!=np.sign(pred[mask])));total_pairs+=len(gap)
        abs_delta.extend(gap.tolist());abs_predict.extend(pred.tolist())
    # Exact finite-scenario early stop: candidates ordered by surrogate,
    # evaluate each in predicted worst-first order, reject after lower bound
    # exceeds best exactly evaluated incumbent. Cache values in this benchmark;
    # count the replay calls that an online implementation would request.
    wc=np.maximum(nom,pc.max(1));clo=np.maximum(nom,(pc-rc).max(1));chi=np.maximum(nom,(pc+rc).max(1));csurv=eligible[clo[eligible]<=chi[eligible].min()+1e-12];assert eligible_best in csurv
    def race(order,sc_order):
        calls=0;best=float('inf');winner=-1
        for i in order:
            low=nom[i]
            if low>best:continue
            for j in sc_order(i):
                calls+=1;low=max(low,exact_r[i,j])
                if low>best+1e-12:break
            else:
                if low<best:best=low;winner=int(i)
        assert abs(best-wexact[eligible_best])<1e-10
        return calls
    rank=eligible[np.argsort(w2[eligible])];nomrank=eligible[np.argsort(nom[eligible])]
    race_calls={'nominal_order_fixed_directions':race(nomrank,lambda i:range(len(D))), 'nominal_order_global_direction':race(nomrank,lambda i:np.argsort(-exact_r[nomrank[0]]) if i!=nomrank[0] else range(len(D))), 'proxy_order_fixed_directions':race(rank,lambda i:range(len(D))), 'proxy_order_proxy_directions':race(rank,lambda i:np.argsort(-p2[i])), 'chord_order_chord_directions':race(eligible[np.argsort(wc[eligible])],lambda i:np.argsort(-pc[i]))}
    csign=0;cwrong=0
    for j in range(len(D)//2):
        pg=pc[:,j]-pc[:,j+8]; eg=exact_r[:,j]-exact_r[:,j+8]; ok=np.abs(pg)>rc[:,j]+rc[:,j+8]+1e-12;csign+=int(ok.sum());cwrong+=int(np.count_nonzero(np.sign(pg[ok])!=np.sign(eg[ok])))
    assert chord_violations==0 and cwrong==0
    e=eligible;chosen=int(e[w2[e].argmin()]);first=int(e[w1[e].argmin()]);base=int(nom.argmin())
    results.append({'radius':radius,'layouts':len(models),'eligible':len(e),'scenarios':len(D),'pointwise_bound_violations':failures,'max_error_minus_bound':max_error_minus_bound,'chord_second_order':metrics(wc,wexact),'chord_bound_violations':chord_violations,'chord_certified_signs':csign,'chord_wrong_signs':cwrong,'chord_screen_survivors':len(csurv),'race_calls':race_calls,'first_order':metrics(w1,wexact),'second_order':metrics(w2,wexact),'unsigned_direction_norm':metrics(wn,wexact),'nominal_only':metrics(nom,wexact),'odd_gap':metrics(np.array(abs_predict),np.array(abs_delta)),'certified_sign_count':sigcert,'wrong_certified_signs':sigwrong,'opposite_pairs':total_pairs,'screen_survivors':len(surv),'scenario_forward_calls_exhaustive':int(len(e)*len(D)),'scenario_forward_calls_after_screen':int(len(surv)*len(D)),'proxy_selected_regret':float(wexact[chosen]-wexact[eligible_best]),'first_order_selected_regret':float(wexact[first]-wexact[eligible_best]),'nominal_selected_regret':float(wexact[base]-wexact[eligible_best]),'nominal_best_worst':float(wexact[base]),'robust_best_worst':float(wexact[eligible_best]),'exact_best_layout':layouts[eligible_best],'proxy_best_layout':layouts[chosen],'elapsed_combined_seconds':time.perf_counter()-t0})

out={'seed':SEED,'python':platform.python_version(),'numpy':np.__version__,'scope':'synthetic smooth frozen nonlinear decoder, no JAPI, no real data; finite empirical bounds only','odd_even_max_error':odd_even_error,'examples':examples,'budget_nonmonotone':budget,'persistent_family':persistent,'synthetic':{'train':Ntrain,'test':Ntest,'layout_count':len(layouts),'nominal_tolerance':.10,'eligible':len(eligible),'nominal_min':float(nom.min()),'results':results}}
assert odd_even_error<1e-12
assert all(x['pointwise_bound_violations']==0 and x['wrong_certified_signs']==0 for x in results)
Path(__file__).with_name('T03_EVIDENCE.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
print(json.dumps(out,indent=2,allow_nan=False))
