import time, json, numpy as np
from cocoa.synth import gen_copula
from cocoa.tool_a import enumerate_subsets
from cocoa.tool_c import greedy_budgeted, certificate, f_oracle
rows=[]
for N in (16, 20, 50, 100, 200):
    rng=np.random.default_rng(N)
    p=rng.uniform(.5,.85,N); fam=np.arange(N)%max(4,N//10); costs=np.round(rng.uniform(.3,1.5,N),2)
    Z,_=gen_copula(1000,p,fam,.15,.25,rng); B=3.0
    t=time.time(); S=greedy_budgeted(Z,costs,B); tc=time.time()-t
    cert=certificate(Z,costs,S,B); r=dict(N=N,greedy_s=round(tc,3),n=len(S),value=round(cert['value'],4),ub=round(cert['upper_bound'],4),gap_rel=round(cert['gap_rel'],4))
    if N<=20:
        t=time.time(); v,c,s=enumerate_subsets(Z,costs,'oracle'); r['toolA_s']=round(time.time()-t,2); r['exact_opt']=round(float(v[c<=B+1e-12].max()),4)
    rows.append(r); print(r,flush=True)
json.dump(rows,open('experiments/scaling.json','w'),indent=1)
