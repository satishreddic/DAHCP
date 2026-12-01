import json, collections, numpy as np
def load(files):
    recs={}
    for f in files:
        for l in open(f):
            r=json.loads(l); recs[r['key']]=r
    return list(recs.values())
E1=['results/experiment1/results_a/runs.jsonl','results/experiment1/results_b/runs.jsonl']
E2=['results/experiment2/results_v2_a/runs.jsonl','results/experiment2/results_v2_b/runs.jsonl']
DS=['breast_cancer','digits','mice_protein','anneal','coil20','cnae9','mnist','fashion_mnist','har','isolet','olivetti']
def main_table(recs, metric):
    T=collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in recs:
        if r['stage']=='main' and r.get('eval_on')=='test' and not r.get('perm'):
            v=r['metrics'].get(metric)
            if v is not None: T[r['method']][r['dataset']][r['seed']]=v
    return T
