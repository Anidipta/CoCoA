import json, numpy as np, pandas as pd
from cocoa.synth import make_world, gen_copula, gen_hidden_type
from cocoa.selbias import run_study
N=12; W=make_world(N=N,n_clusters=3,seed=2); costs=W['costs']; cl=W['clusters'][2]
gens={
 'copula(well-specified)': lambda T,rng: gen_copula(T,cl['p'],cl['fam'],cl['rho_g'],cl['rho_f'],rng)[0],
}
rng=np.random.default_rng(9); H=3; P=np.clip(rng.uniform(.3,.95,(H,N)),0,1); pi=np.array([.5,.3,.2])
gens['hidden-type(misspecified)']=lambda T,rng: gen_hidden_type(T,P,pi,rng)[0]
allrows=[]
for gname,g in gens.items():
    for rule in ('oracle','majority'):
        rows=run_study(g,costs,0.08,rule,[150,500,2000],list(range(8)),T_true=40000)
        for r in rows: r['gen']=gname
        allrows+=rows; print(gname,rule,'done',flush=True)
df=pd.DataFrame(allrows); df.to_csv('experiments/selbias.csv',index=False)
pd.set_option('display.width',200)
print(df.groupby(['gen','rule','T_cal','method']).regret.mean().unstack('method').round(4))
print(df[df.method=='raw'].groupby(['gen','rule','T_cal']).optimism.mean().round(4))
