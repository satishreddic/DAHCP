from load import *; import numpy as np, json
from scipy import stats
r=load(E2); rng=np.random.default_rng(0)
def holm(ps):
    ps=np.array(ps); o=np.argsort(ps); m=len(ps); adj=np.empty(m); run=0
    for i,j in enumerate(o): run=max(run,(m-i)*ps[j]); adj[j]=min(1,run)
    return adj
MET=[('linear_acc','Linear-probe acc.',3),('ncm_acc','NCM acc.',3),('sil_2d','Silhouette (2-D PCA)',3),('ch_native','log CH ratio',2),('db_native','DB $\\downarrow$',3),('trust','Trustworthiness',3)]
BAS=[('supcon','SupCon'),('proxyanchor','Proxy-Anchor'),('ce_mlp','CE-MLP')]
def f(x,nd): 
    s=f'%+.{nd}f'%x; return '$'+s.replace('-','-')+'$'
lines=[]
for met,nm,nd in MET:
    T=main_table(r,met); rows=[]; ps=[]
    a=np.array([np.mean(list(T['dachp_v2'][d].values())) for d in DS])
    for b,bn in BAS:
        c=np.array([np.mean(list(T[b][d].values())) for d in DS])
        d=np.log(a)-np.log(c) if met=='ch_native' else a-c
        d=np.round(d,6)
        bs=[rng.choice(d,len(d)).mean() for _ in range(10000)]
        p=stats.wilcoxon(d).pvalue
        w,l=((d<0).sum(),(d>0).sum()) if met=='db_native' else ((d>0).sum(),(d<0).sum())
        rows.append([bn,d.mean(),np.percentile(bs,2.5),np.percentile(bs,97.5),w,(d==0).sum(),l]); ps.append(p)
    ph=holm(ps)
    for i,(bn,m,lo,hi,w,t,l) in enumerate(rows):
        lines.append(f"{nm if i==0 else ''} & {bn} & {f(m,nd)} [{f(lo,nd)}, {f(hi,nd)}] & {w}/{t}/{l} & {ph[i]:.3f}{'\\sig' if ph[i]<0.05 else ''} \\\\")
        print(nm,bn,round(m,4),round(lo,4),round(hi,4),w,t,l,round(ph[i],3))
    lines.append('\\addlinespace')
open('tbl_exp2sec.tex','w').write('\n'.join(lines[:-1]))
