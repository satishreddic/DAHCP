import json, numpy as np
r=json.load(open('r2_results.json'))
D=r['downstream']; T=r['downstream_tests']
NM={'dachp_v2':'\\textbf{DACHP-v2}','dachp':'DACHP','supcon':'SupCon','proxyanchor':'Proxy-Anchor','triplet':'Triplet','arcface':'ArcFace','cosface':'CosFace','ce_mlp':'CE-MLP','raw':'Standardised input$^{a}$'}
MET=['knn_acc','linear_acc','sil_native','nmi','ari','recall@1','recall@5','map']
L=[]
for m in NM:
    cells=[]
    for met in MET:
        v=D[m][met]; best=max(D[x][met] for x in NM)
        s='%.3f'%v
        if abs(v-best)<5e-4: s='\\textbf{'+s+'}'
        if m!='dachp_v2' and T[met][m]['p_holm']<0.05: s+='\\sig'
        cells.append(s)
    L.append(NM[m]+' & '+' & '.join(cells)+' \\\\')
open('tbl_downstream.tex','w').write('\n'.join(L))
# grouped
G=r['grouped']; GN={'dachp_v2':'DACHP-v2','supcon':'SupCon','proxyanchor':'Proxy-Anchor','ce_mlp':'CE-MLP','sup_umap_tuned':'Sup-UMAP (tuned, 2-D)','pca':'PCA','raw':'Standardised input'}
L=[]
for m in GN:
    c=[]
    for d in ['har','coil20']:
        x=G[f'{d}|{m}']
        c+=['%.3f'%x['knn_acc']['random'],'%.3f'%x['knn_acc']['grouped'],'%.3f'%x['sil_native']['random'],'%.3f'%x['sil_native']['grouped']]
    L.append(GN[m]+' & '+' & '.join(c)+' \\\\')
open('tbl_grouped.tex','w').write('\n'.join(L))
# ablation
A=r['ablv2']; L=[]
for a,l in [(1.2,0.0),(1.2,0.3),(2.0,0.0),(2.0,0.3)]:
    k=f'ablv2:a={a},l={l}'; x=A[k]
    L.append(f'$\\alpha={a}$, $\\lambda={l:g}$ & '+' & '.join('%.3f'%x[m] for m in ['knn_acc','sil_native','nmi','map'])+' \\\\')
L.append('\\midrule')
for m,nm in [('supcon','SupCon (Experiment 2 grid)'),('proxyanchor','Proxy-Anchor (Experiment 2 grid)')]:
    L.append(nm+' & '+' & '.join('%.3f'%D[m][x] for x in ['knn_acc','sil_native','nmi','map'])+' \\\\')
open('tbl_ablv2.tex','w').write('\n'.join(L))
# grids
L=[]
for m,par,sym in [('supcon','tau','\\tau'),('proxyanchor','delta','\\delta')]:
    g=r['grids'][m]; nm='SupCon' if m=='supcon' else 'Proxy-Anchor'
    vals=[t.split('=')[1] for t in g['per_setting_mean_sil']]
    for t in g['per_setting_mean_sil']:
        v=t.split('=')[1]
        L.append(f'{nm} & ${sym} = {v}$ & '+'%.3f & %.3f & %.3f & %.3f'%(g['per_setting_mean_knn'][t],g['per_setting_mean_sil'][t],g['per_setting_mean_nmi'][t],g['per_setting_mean_map'][t])+' \\\\')
    for rule,rn in [('by_val_knn','selected by validation accuracy'),('by_val_sil','selected by validation Silhouette')]:
        dd=g[f'{rule}|sil_native|v2_minus']
        L.append(f'{nm} & {rn} & '+'%.3f & %.3f & %.3f & %.3f \\\\'%(g[f'{rule}|knn_acc'],g[f'{rule}|sil_native'],g[f'{rule}|nmi'],g[f'{rule}|map']))
    L.append('\\midrule')
L.append('DACHP-v2 & Experiment 2 selection & %.3f & %.3f & %.3f & %.3f \\\\'%(D['dachp_v2']['knn_acc'],D['dachp_v2']['sil_native'],D['dachp_v2']['nmi'],D['dachp_v2']['map']))
open('tbl_grids.tex','w').write('\n'.join(L))
for f in ['tbl_downstream','tbl_grouped','tbl_ablv2','tbl_grids']: print(open(f+'.tex').read(),'\n')
