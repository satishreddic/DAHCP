import sys
import json, numpy as np, re
from load import *
o=json.load(open('stats_r2.json'))
NAMES=[('dachp','\\textbf{DACHP}'),('supcon','SupCon (same enc.)'),('triplet','Triplet (batch-hard)'),('proxyanchor','Proxy-Anchor'),('arcface','ArcFace'),('cosface','CosFace'),('ce_mlp','CE-MLP'),('sup_umap_tuned','Sup-UMAP (tuned)'),('sup_umap_tuned_16d','Sup-UMAP (tuned, 16-D)'),('sup_umap_default','Sup-UMAP (default)'),('umap','UMAP'),('lda','LDA'),('pca','PCA'),('tsne','t-SNE$^\\dagger$'),('pacmap','PaCMAP$^\\dagger$'),('trimap','TriMap$^\\dagger$')]
def f(x): return ('$-$%.3f'%-x) if x<0 and round(x,3)!=0 else '%.3f'%x
def table(key, src_lines):
    S=o[key]; out=[]
    for m,nm in NAMES:
        # keep original mean row (with bold, mean, rank) from the manuscript, add SD row
        row=[l for l in src_lines if l.strip().startswith(nm+' &')]
        assert len(row)==1,(nm,row)
        out.append(row[0].rstrip())
        sds=[S[m][d][1] for d in DS]
        # check means match
        cells=row[0].split('&')[1:12]
        for c,d in zip(cells,DS):
            v=float(re.sub(r'[^0-9.\-]','',c.replace('$-$','-')))
            assert abs(v-S[m][d][0])<0.0006,(m,d,v,S[m][d][0])
        out.append('\\multicolumn{1}{@{}l}{} & '+' & '.join('{\\scriptsize\\textit{%.3f}}'%s for s in sds)+' & & \\\\[2pt]')
    return '\n'.join(out)
src=open(sys.argv[1] if len(sys.argv)>1 else 'manuscript.tex').read().split('\n')
acc=src[433:449]; sil=src[463:479]
open('tbl_acc_sd.tex','w').write(table('sd_e1_knn',acc)); open('tbl_sil_sd.tex','w').write(table('sd_e1_sil',sil))
print(open('tbl_acc_sd.tex').read()[:600])
# exp2 table: SD over splits of the 11-dataset mean
r=load(E2)
for met in ['knn_acc','linear_acc','sil_native','sil_native_train','db_native']:
    T=main_table(r,met)
    print(met,{m:round(float(np.std([np.mean([T[m][d][s] for d in DS]) for s in range(5,10)],ddof=1)),3) for m in T})
