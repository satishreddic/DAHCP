import json, numpy as np
from scipy import stats
from load import *
r1=load(E1); r2=load(E2)
out={}
# ---------- 1. TOST equivalence, Experiment 2, test 5-NN accuracy, margin +-0.01 (dataset means, n=11)
def dsmeans(T,m): return np.array([np.mean(list(T[m][d].values())) for d in DS])
T=main_table(r2,'knn_acc')
tost={}
for b in ['supcon','proxyanchor','ce_mlp','triplet','arcface','cosface','dachp']:
    d=dsmeans(T,'dachp_v2')-dsmeans(T,b); n=len(d); se=d.std(ddof=1)/np.sqrt(n)
    res={}
    for M in (0.01,0.005):
        p_low=1-stats.t.cdf((d.mean()+M)/se,n-1)   # H0: mu <= -M
        p_up=stats.t.cdf((d.mean()-M)/se,n-1)      # H0: mu >= +M
        w_low=stats.wilcoxon(d+M,alternative='greater').pvalue
        w_up=stats.wilcoxon(d-M,alternative='less').pvalue
        res[str(M)]=dict(p_tost_t=float(max(p_low,p_up)),p_tost_wilcoxon=float(max(w_low,w_up)))
    lo,hi=stats.t.interval(0.90,n-1,loc=d.mean(),scale=se)
    tost[b]=dict(mean=float(d.mean()),ci90=[float(lo),float(hi)],wins=int((d>0).sum()),losses=int((d<0).sum()),**res)
out['tost_knn_e2']=tost
# ---------- 2. Nadeau-Bengio corrected per-dataset paired t-tests (k=5 splits, n_te/n_tr = 0.2/0.6)
def nb(a,b,ratio=0.2/0.6):
    d=np.array(a)-np.array(b); k=len(d); v=d.var(ddof=1)
    if v==0: return 1.0
    t=d.mean()/np.sqrt((1/k+ratio)*v); return float(2*stats.t.sf(abs(t),k-1))
def plain(a,b):
    d=np.array(a)-np.array(b)
    return float(stats.ttest_rel(a,b).pvalue) if d.var()>0 else 1.0
def holm(ps):
    ps=np.array(ps); o=np.argsort(ps); m=len(ps); adj=np.empty(m); run=0
    for i,j in enumerate(o):
        run=max(run,(m-i)*ps[j]); adj[j]=min(1,run)
    return adj
def perds(recs, focal, others, metric, seeds):
    T=main_table(recs,metric); res={}
    for d in DS:
        a=[T[focal][d][s] for s in seeds]
        p_plain=[plain(a,[T[o][d][s] for s in seeds]) for o in others]
        p_nb=[nb(a,[T[o][d][s] for s in seeds]) for o in others]
        hp,hn=holm(p_plain),holm(p_nb)
        res[d]={o:dict(diff=float(np.mean(a)-np.mean([T[o][d][s] for s in seeds])),p_holm=float(hp[i]),p_nb_holm=float(hn[i])) for i,o in enumerate(others)}
    return res
others1=[m for m in main_table(r1,'knn_acc') if m!='dachp']
others2=[m for m in main_table(r2,'knn_acc') if m!='dachp_v2']
for tag,recs,foc,oth,seeds in [('e1',r1,'dachp',others1,[0,1,2,3,4]),('e2',r2,'dachp_v2',others2,[5,6,7,8,9])]:
    for met in ['knn_acc','sil_native']:
        R=perds(recs,foc,oth,met,seeds)
        summ={}
        for o in oth:
            summ[o]=dict(sig_plain=sum(R[d][o]['p_holm']<0.05 for d in DS), sig_nb=sum(R[d][o]['p_nb_holm']<0.05 for d in DS),
                         sig_nb_pos=sum(R[d][o]['p_nb_holm']<0.05 and R[d][o]['diff']>0 for d in DS),
                         sig_nb_neg=sum(R[d][o]['p_nb_holm']<0.05 and R[d][o]['diff']<0 for d in DS))
        out[f'nb_{tag}_{met}']=dict(summary=summ, per_dataset=R)
# ---------- 3. SDs (over 5 splits) for main tables
def sdtab(recs,metric,seeds):
    T=main_table(recs,metric)
    return {m:{d:[float(np.mean([T[m][d][s] for s in seeds])),float(np.std([T[m][d][s] for s in seeds],ddof=1))] for d in DS if d in T[m]} for m in T}
out['sd_e1_knn']=sdtab(r1,'knn_acc',[0,1,2,3,4]); out['sd_e1_sil']=sdtab(r1,'sil_native',[0,1,2,3,4])
out['sd_e2_knn']=sdtab(r2,'knn_acc',[5,6,7,8,9]); out['sd_e2_sil']=sdtab(r2,'sil_native',[5,6,7,8,9])
# ---------- 4. hyper-parameter selection margin on the single validation split (Experiment 2, split 5)
tune=[r for r in r2 if r['stage']=='tune']
import collections
G=collections.defaultdict(list)
for r in tune: G[(r['dataset'],r['method'])].append((r['metrics']['knn_acc'],r['metrics']['sil_native']))
nval={d:None for d in DS}
marg={}
for (d,m),v in G.items():
    v=sorted(v,reverse=True)
    marg.setdefault(m,{})[d]=dict(best=v[0][0],second=v[1][0] if len(v)>1 else None,n_cfg=len(v),ties=sum(abs(x[0]-v[0][0])<1e-9 for x in v))
out['tune_margin_e2']=marg
json.dump(out,open('stats_r2.json','w'),indent=1)
print(json.dumps(out['tost_knn_e2'],indent=0)[:1500])
for k in ['nb_e1_knn_acc','nb_e1_sil_native','nb_e2_knn_acc','nb_e2_sil_native']:
    print(k,{o:(v['sig_plain'],v['sig_nb'],v['sig_nb_pos'],v['sig_nb_neg']) for o,v in out[k]['summary'].items()})
