import json, numpy as np
from cocoa.synth import make_world, gen_copula, gen_answers
from cocoa.tool_a import enumerate_subsets
from cocoa.tool_d import *
K=4; W=make_world(N=14,n_clusters=3,seed=1); costs=W['costs']; N=14
res={}
for ci in (0,2):
    cl=W['clusters'][ci]; rng=np.random.default_rng(100+ci)
    out={}
    sets=[]
    for T in (3000,3000,6000):
        Z,m=gen_copula(T,cl['p'],cl['fam'],cl['rho_g'],cl['rho_f'],rng); y,ans,conf=gen_answers(m,rng,K); sets.append((Z,y,ans,conf))
    (Zc,yc,ac,cc),(Zs,ys,as_,cs),(Zt,yt,at,ct)=sets
    cal=Calibrator().fit(cc,(ac==yc[:,None]).astype(int))
    pc_s, pc_t = cal.transform(cs), cal.transform(ct)
    out['conf_auroc_mean']=round(float(np.mean(confidence_auroc(cc,(ac==yc[:,None]).astype(int)))),3)
    # choose subset on selection split by weighted-vote accuracy with hill-climb at budget
    from cocoa.tool_c import hill_climb
    B=3.0
    vf=lambda S: static_vote(as_,pc_s,ys,S,costs,K)['acc']
    S,val=hill_climb(vf,costs,B,N,n_max=6,starts=3)
    topk=list(np.argsort(-Zc.mean(0))[:len(S)]); best1=int(np.argmax(Zc.mean(0)))
    order=order_by_marginal(Zc,costs,S)
    out['chosen']=[int(x) for x in S]; out['order']=[int(x) for x in order]
    out['best_single']=static_vote(at,pc_t,yt,[best1],costs,K)
    out['topk_static']=static_vote(at,pc_t,yt,topk,costs,K)
    out['chosen_static']=static_vote(at,pc_t,yt,S,costs,K)
    out['adaptive']=sweep(at,pc_t,yt,order,costs,K,[0.6,0.8,0.9,0.95,0.99,0.999])
    res[f'cluster{ci}']=out; print(ci,json.dumps(out,indent=0)[:1500],flush=True)
json.dump(res,open('experiments/tool_d.json','w'),indent=1)
