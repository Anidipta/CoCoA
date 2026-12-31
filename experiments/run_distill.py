import json, numpy as np
from cocoa.synth import make_world, gen_copula
from cocoa.core import measured_reliability, mask_to_idx
from cocoa.tool_a import solve_cluster
from cocoa.tool_b import solve_dp, solve_lagrangian
from cocoa.distill import make_embeddings, distill
N=12; Cn=6; W=make_world(N=N,n_clusters=Cn,seed=3); costs=W['costs']; rng=np.random.default_rng(0)
Zc,Zt=[],[]
for cl in W['clusters']:
    Zc.append(gen_copula(1500,cl['p'],cl['fam'],cl['rho_g'],cl['rho_f'],rng)[0]); Zt.append(gen_copula(1500,cl['p'],cl['fam'],cl['rho_g'],cl['rho_f'],rng)[0])
fronts=[solve_cluster(Z,costs,'majority',n_max=5) for Z in Zc]
w=np.ones(Cn)/Cn; B=1.5
dp=solve_dp(fronts,w,B); lg=solve_lagrangian(fronts,w,B)
print('DP value',round(dp['value'],4),'cost',round(dp['cost'],3),'| Lagrangian feasible',round(lg['value'],4),'UB',round(lg['upper_bound'],4),'lambda',round(lg['lam'],3))
subs=[fronts[c][dp['selection'][c]].subset for c in range(Cn)]
print('chosen subsets',subs)
out={}
for sep in (0.6,1.0,2.0):
    cid_tr=np.repeat(np.arange(Cn),1500); cid_te=np.repeat(np.arange(Cn),1500)
    Xtr=make_embeddings(cid_tr,16,sep,np.random.default_rng(1)); Xte=make_embeddings(cid_te,16,sep,np.random.default_rng(1))
    # same cluster means for tr/te: regenerate with fixed mus
    mus=np.random.default_rng(5).standard_normal((Cn,16))*sep
    Xtr=mus[cid_tr]+np.random.default_rng(6).standard_normal((len(cid_tr),16)); Xte=mus[cid_te]+np.random.default_rng(7).standard_normal((len(cid_te),16))
    y_tr=cid_tr; pred=distill(Xtr,y_tr,Xte,'logreg')   # predicted cluster -> its optimal subset
    agree=float((pred==cid_te).mean())
    Zte=np.vstack(Zt)
    rel_opt=np.mean([measured_reliability(Zt[c],subs[c],'majority') for c in range(Cn)])
    rel_dist=np.mean([ measured_reliability(Zte[i:i+1],subs[pred[i]],'majority') for i in range(len(pred)) ])
    out[sep]=dict(agreement=round(agree,3),rel_optimiser=round(float(rel_opt),4),rel_distilled=round(float(rel_dist),4))
    print(sep,out[sep])
json.dump(dict(dp=dp,lag=lg,subsets=subs,distill=out),open('experiments/distill.json','w'),indent=1,default=float)
