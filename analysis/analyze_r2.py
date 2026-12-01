"""Analyse the round-2 run records. Usage: python analysis/analyze_r2.py <folder with the round-2 runs.jsonl files> [out.json]"""
import sys, json, glob, os, collections, numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
from load import load, E2, DS
root = sys.argv[1]; outp = sys.argv[2] if len(sys.argv) > 2 else 'r2_results.json'
R = load(glob.glob(os.path.join(root, '**', 'runs.jsonl'), recursive=True))
E2m = [r for r in load(E2) if r['stage'] == 'main']
SE = [5, 6, 7, 8, 9]
def holm(ps):
    ps = np.array(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, (m - i) * ps[j]); adj[j] = min(1, run)
    return adj
def wil(d):
    d = np.round(np.asarray(d, float), 9)
    return float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
def boot(d, B=10000, seed=0):
    g = np.random.default_rng(seed); d = np.asarray(d)
    m = [g.choice(d, len(d)).mean() for _ in range(B)]; return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
def tab(recs, filt):
    """T[(method, tagkey)][dataset][seed] = metrics"""
    T = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in recs:
        k = filt(r)
        if k is not None: T[k][r['dataset']][r['seed']] = r['metrics']
    return T
def dmean(T, k, met, dss=DS):
    return np.array([np.mean([T[k][d][s][met] for s in SE]) for d in dss])
res = {}
dss_av = sorted({r['dataset'] for r in R}, key=lambda d: DS.index(d) if d in DS else 99)
DSX = [d for d in DS if d in dss_av]; res['datasets'] = DSX
# ---------------- 1. overlap
ov = {r['dataset']: r['metrics'] for r in R if r['stage'] == 'overlap'}
res['overlap'] = ov
if ov:
    res['overlap_mean'] = {m: float(np.mean([ov[d][m] for d in ov])) for m in next(iter(ov.values()))}
# ---------------- 2/3. raw + downstream (extra stage, selected settings, test, not grouped)
TX = tab(R, lambda r: r['method'] if r['stage'] in ('extra', 'raw') and r.get('eval_on') == 'test' and not r.get('grouped') and ('extra' in r['tags'] or 'raw' in r['tags']) else None)
MET = ['knn_acc', 'linear_acc', 'sil_native', 'nmi', 'ari', 'recall@1', 'recall@5', 'map']
meths = [m for m in ['dachp_v2', 'dachp', 'supcon', 'proxyanchor', 'triplet', 'arcface', 'cosface', 'ce_mlp', 'raw'] if m in TX and all(len(TX[m][d]) == 5 for d in DSX)]
down = {}
for m in meths:
    down[m] = {met: float(dmean(TX, m, met, DSX).mean()) for met in MET}
    down[m]['per_dataset'] = {met: dict(zip(DSX, map(float, dmean(TX, m, met, DSX)))) for met in MET}
res['downstream'] = down
cmp = {}
if 'dachp_v2' in meths:
    for met in MET:
        oth = [m for m in meths if m != 'dachp_v2']
        ds_ = [dmean(TX, 'dachp_v2', met, DSX) - dmean(TX, m, met, DSX) for m in oth]
        ph = holm([wil(d) for d in ds_])
        cmp[met] = {m: dict(delta=float(d.mean()), ci=boot(d), w=int((d > 1e-9).sum()), t=int((abs(d) <= 1e-9).sum()), l=int((d < -1e-9).sum()), p_holm=float(p)) for m, d, p in zip(oth, ds_, ph)}
    # Spearman between Silhouette and each downstream metric over (method, dataset) cells of deep methods
    deep = [m for m in meths if m != 'raw']
    rho = {}
    for met in ['nmi', 'ari', 'recall@1', 'map']:
        rs = [stats.spearmanr([down[m]['per_dataset']['sil_native'][d] for m in deep], [down[m]['per_dataset'][met][d] for m in deep]).correlation for d in DSX]
        rho[met] = dict(median=float(np.median(rs)), per_dataset=dict(zip(DSX, map(float, rs))))
    res['rho_sil_vs_downstream_within_dataset'] = rho
res['downstream_tests'] = cmp
# reproduction: extra-stage selected runs vs original Experiment 2 main records
T0 = tab(E2m, lambda r: r['method'])
rep = {}
for m in meths:
    if m == 'raw' or m not in T0: continue
    for met in ['knn_acc', 'sil_native']:
        a = np.array([[TX[m][d][s][met] for s in SE] for d in DSX]); b = np.array([[T0[m][d][s][met] for s in SE] for d in DSX])
        rep[f'{m}|{met}'] = dict(mean_abs_run_diff=float(np.abs(a - b).mean()), max_abs_ds_mean_diff=float(np.abs(a.mean(1) - b.mean(1)).max()), new=float(a.mean()), orig=float(b.mean()))
res['reproduction'] = rep
# ---------------- 4. v2 ablation (alpha x lambda), test
TA = tab(R, lambda r: next((t for t in r['tags'] if t.startswith('ablv2:')), None) if r['stage'] in ('ablv2', 'extra') else None)
# configs identical to an 'extra' run are deduplicated in the store; recover them by hp
for r in R:
    if r['method'] == 'dachp_v2' and r.get('eval_on') == 'test' and not r.get('grouped'):
        a, l = r['hp'].get('alpha'), r['hp'].get('lambda_aux')
        if (a, l) in [(1.2, 0.0), (1.2, 0.3), (2.0, 0.0), (2.0, 0.3)] and (l == 0 or abs(r['hp'].get('tau_init', 0) - 0.2) < 1e-9):
            TA[f'ablv2:a={a},l={l}'][r['dataset']][r['seed']] = r['metrics']
abl = {}
keys = [f'ablv2:a={a},l={l}' for a, l in [(1.2, 0.0), (1.2, 0.3), (2.0, 0.0), (2.0, 0.3)]]
if all(k in TA and all(len(TA[k][d]) == 5 for d in DSX) for k in keys):
    for k in keys:
        abl[k] = {met: float(dmean(TA, k, met, DSX).mean()) for met in ['knn_acc', 'sil_native', 'nmi', 'map']}
        abl[k]['per_dataset_sil'] = dict(zip(DSX, map(float, dmean(TA, k, 'sil_native', DSX))))
    eff = {}
    for met in ['knn_acc', 'sil_native']:
        for name, k1, k0 in [('alpha_at_l0', keys[2], keys[0]), ('alpha_at_l03', keys[3], keys[1]), ('lam0_at_a12', keys[0], keys[1]), ('lam0_at_a20', keys[2], keys[3])]:
            d = dmean(TA, k1, met, DSX) - dmean(TA, k0, met, DSX)
            eff[f'{name}|{met}'] = dict(delta=float(d.mean()), ci=boot(d), w=int((d > 0).sum()), l=int((d < 0).sum()), p=wil(d))
        for k in keys:
            for b in ['supcon', 'proxyanchor']:
                if b in TX:
                    d = dmean(TA, k, met, DSX) - dmean(TX, b, met, DSX)
                    eff[f'{k}_vs_{b}|{met}'] = dict(delta=float(d.mean()), ci=boot(d), w=int((d > 0).sum()), l=int((d < 0).sum()), p=wil(d))
    abl['effects'] = eff
res['ablv2'] = abl
# ---------------- 5. wider grids
grid = {}
for m, pre in [('supcon', 'grid:supcon:'), ('proxyanchor', 'grid:pa:')]:
    G = collections.defaultdict(lambda: collections.defaultdict(dict)); V = collections.defaultdict(dict)
    par = 'tau' if m == 'supcon' else 'delta'
    lab = 'grid:supcon:tau=' if m == 'supcon' else 'grid:pa:delta='
    for r in R:
        if r['method'] != m or r.get('grouped') or abs(r['hp'].get('lr', 0) - 0.005) > 1e-12: continue
        v = r['hp'].get(par)
        if v is None: continue
        tg = lab + str(v)
        if r['eval_on'] == 'val': V[r['dataset']][tg] = r['metrics']
        else: G[tg][r['dataset']][r['seed']] = r['metrics']
    # dedup: grid configs equal to the selected setting live under the 'extra' tag
    tags = sorted(G)
    if not tags: continue
    ok = [d for d in DSX if all(len(G[t][d]) == 5 for t in tags) and all(t in V[d] for t in tags)]
    sel = {}
    for d in ok:
        sel[d] = dict(by_val_knn=max(tags, key=lambda t: (V[d][t]['knn_acc'], V[d][t]['sil_native'])),
                      by_val_sil=max(tags, key=lambda t: (V[d][t]['sil_native'], V[d][t]['knn_acc'])),
                      oracle_sil=max(tags, key=lambda t: np.mean([G[t][d][s]['sil_native'] for s in SE])))
    out = {'n_datasets': len(ok), 'selected': sel}
    for rule in ['by_val_knn', 'by_val_sil', 'oracle_sil']:
        for met in ['knn_acc', 'sil_native', 'nmi', 'map']:
            v = np.array([np.mean([G[sel[d][rule]][d][s][met] for s in SE]) for d in ok])
            out[f'{rule}|{met}'] = float(v.mean())
            if 'dachp_v2' in T0 and met in ('knn_acc', 'sil_native'):
                v2 = np.array([np.mean([T0['dachp_v2'][d][s][met] for s in SE]) for d in ok]); dd = v2 - v
                out[f'{rule}|{met}|v2_minus'] = dict(delta=float(dd.mean()), ci=boot(dd), w=int((dd > 0).sum()), l=int((dd < 0).sum()), p=wil(dd))
    out['per_setting_mean_sil'] = {t: float(np.mean([np.mean([G[t][d][s]['sil_native'] for s in SE]) for d in ok])) for t in tags}
    out['per_setting_mean_nmi'] = {t: float(np.mean([np.mean([G[t][d][s]['nmi'] for s in SE]) for d in ok])) for t in tags}
    out['per_setting_mean_map'] = {t: float(np.mean([np.mean([G[t][d][s]['map'] for s in SE]) for d in ok])) for t in tags}
    out['per_setting_mean_knn'] = {t: float(np.mean([np.mean([G[t][d][s]['knn_acc'] for s in SE]) for d in ok])) for t in tags}
    grid[m] = out
res['grids'] = grid
# ---------------- 6. grouped vs random
gr = {}
TG = tab(R, lambda r: r['method'] if r.get('grouped') else None)
for d in ['har', 'coil20']:
    for m in ['dachp_v2', 'supcon', 'proxyanchor', 'ce_mlp', 'sup_umap_tuned', 'pca', 'raw']:
        if m in TG and len(TG[m][d]) == 5:
            src = TX if m in TX else T0
            row = {}
            for met in ['knn_acc', 'sil_native', 'nmi', 'map']:
                g = [TG[m][d][s][met] for s in SE]
                rnd = [src[m][d][s].get(met, np.nan) for s in SE] if d in src[m] and len(src[m][d]) == 5 else [np.nan]
                row[met] = dict(grouped=float(np.mean(g)), grouped_sd=float(np.std(g, ddof=1)), random=float(np.nanmean(rnd)))
            gr[f'{d}|{m}'] = row
res['grouped'] = gr
json.dump(res, open(outp, 'w'), indent=1, default=float)
print(json.dumps({k: (v if k in ('overlap_mean',) else '...') for k, v in res.items()}, indent=0)[:400])
print('downstream methods:', meths, '| ablv2:', bool(abl), '| grids:', list(grid), '| grouped:', len(gr))
