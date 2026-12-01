#!/usr/bin/env python
"""Additional analyses requested in the second review round (DSP-D-26-01640R1).

All runs use the Experiment 2 splits (seeds 5-9) and the Experiment 2 settings, read from
selected_hp_exp2.json (the configurations that Experiment 2 selected on validation data).

Stages
  overlap   exact overlap between the Experiment 1 (seeds 0-4) and Experiment 2 (seeds 5-9) splits
  raw       reference rows: 5-NN / linear probe / Silhouette on the standardised input itself
  extra     deep methods with their Experiment 2 settings, re-run with clustering and retrieval
            metrics (k-means NMI/ARI, Recall@1/5, mAP) added
  ablv2     DACHP-v2 ablation: alpha in {1.2, 2.0} x lambda in {0, 0.3}
  grids     wider compactness-oriented grids: SupCon temperature, Proxy-Anchor margin
  grouped   subject-grouped HAR and pose-grouped COIL-20 splits

Every run is appended to <out>/runs.jsonl and skipped on restart.
Usage:  python round2.py --out results_r2 [--datasets ...] [--stages ...] [--quick]
"""
from __future__ import annotations

import argparse, io, json, os, sys, time, traceback, urllib.request, zipfile

import numpy as np
import yaml
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import StratifiedGroupKFold

from dachp.baselines import run_classical
from dachp.core import DEVICE, train_embedder
from dachp.data import DATA_HOME, Dataset, Preprocessor, load_dataset, make_split, prepared_split
from dachp.metrics import evaluate
from run_experiments import Store

ROOT = os.path.dirname(os.path.abspath(__file__))
SEEDS_E1, SEEDS_E2 = [0, 1, 2, 3, 4], [5, 6, 7, 8, 9]
DEEP = ["dachp_v2", "dachp", "supcon", "proxyanchor", "arcface", "cosface", "triplet", "ce_mlp"]
GRID_SUPCON_TAU = [0.03, 0.05, 0.1, 0.2, 0.3, 0.5]
GRID_PA_DELTA = [0.0, 0.1, 0.2, 0.3, 0.5]
ABL_V2 = [(1.2, 0.0), (1.2, 0.3), (2.0, 0.0), (2.0, 0.3)]
GROUPED_METHODS = ["dachp_v2", "supcon", "proxyanchor", "ce_mlp", "sup_umap_tuned", "pca", "raw"]


# ----------------------------------------------------------------------------- metrics
def extra_metrics(Zte, yte, seed=0):
    """Clustering (k-means with k = number of classes) and retrieval on the test embeddings."""
    out = {}
    C = len(np.unique(yte))
    try:
        lab = KMeans(n_clusters=C, n_init=10, random_state=seed).fit_predict(Zte)
        out["nmi"] = float(normalized_mutual_info_score(yte, lab))
        out["ari"] = float(adjusted_rand_score(yte, lab))
    except Exception:
        out["nmi"] = out["ari"] = float("nan")
    Z = Zte / np.maximum(np.linalg.norm(Zte, axis=1, keepdims=True), 1e-12)
    S = Z @ Z.T
    np.fill_diagonal(S, -np.inf)
    order = np.argsort(-S, axis=1)[:, :-1]          # every other test sample, most similar first
    rel = (yte[order] == yte[:, None])
    for k in (1, 5):
        out[f"recall@{k}"] = float(rel[:, :k].any(axis=1).mean())
    hits = np.cumsum(rel, axis=1)
    ranks = np.arange(1, rel.shape[1] + 1)
    n_rel = rel.sum(axis=1)
    ap = (hits / ranks * rel).sum(axis=1) / np.maximum(n_rel, 1)
    out["map"] = float(ap[n_rel > 0].mean())
    return out


# ----------------------------------------------------------------------------- grouped data
def load_har_grouped():
    """UCI HAR with subject identifiers (train + test parts of the original release)."""
    os.makedirs(DATA_HOME, exist_ok=True)
    npz = os.path.join(DATA_HOME, "har_subjects.npz")
    if os.path.exists(npz):
        d = np.load(npz)
        return d["X"], d["y"], d["g"]
    # 1) a local copy of the CSV release (train.csv / test.csv with columns "Activity" and "subject")
    import glob
    import pandas as pd
    csv_dir = os.environ.get("DACHP_HAR_CSV_DIR", os.path.join(DATA_HOME, "har_csv"))
    tr = glob.glob(os.path.join(csv_dir, "**", "train.csv"), recursive=True)
    if tr:
        te = os.path.join(os.path.dirname(tr[0]), "test.csv")
        df = pd.concat([pd.read_csv(tr[0]), pd.read_csv(te)], ignore_index=True)
        y = pd.factorize(df["Activity"], sort=True)[0]
        g = df["subject"].to_numpy().astype(int)
        X = df.drop(columns=["Activity", "subject"]).to_numpy(np.float32)
        np.savez_compressed(npz, X=X, y=y, g=g)
        return X, y, g
    # 2) the original UCI release
    zpath = os.path.join(DATA_HOME, "uci_har.zip")
    if not os.path.exists(zpath):
        urllib.request.urlretrieve(
            "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip", zpath)
    z = zipfile.ZipFile(zpath)
    inner = [n for n in z.namelist() if n.endswith(".zip")]
    if inner:
        z = zipfile.ZipFile(io.BytesIO(z.read(inner[0])))
    names = z.namelist()

    def read(part, what):
        n = [x for x in names if x.endswith(f"{part}/{what}_{part}.txt")][0]
        return np.loadtxt(io.BytesIO(z.read(n)))
    X = np.vstack([read("train", "X"), read("test", "X")]).astype(np.float32)
    y = np.concatenate([read("train", "y"), read("test", "y")]).astype(int) - 1
    g = np.concatenate([read("train", "subject"), read("test", "subject")]).astype(int)
    np.savez_compressed(npz, X=X, y=y, g=g)
    return X, y, g


def load_coil_grouped(block=9):
    """COIL-20 with pose blocks as groups: 72 poses per object split into 8 blocks of 9 adjacent poses."""
    from PIL import Image
    ds = load_dataset("coil20")          # makes sure the archive is present
    zpath = os.path.join(DATA_HOME, "coil-20-proc.zip")
    folder = os.path.join(DATA_HOME, "coil-20-proc")
    files = {}
    if os.path.isdir(folder):
        for f in os.listdir(folder):
            if f.endswith(".png"):
                files[f] = open(os.path.join(folder, f), "rb").read()
    else:
        with zipfile.ZipFile(zpath) as z:
            for n in z.namelist():
                if n.endswith(".png"):
                    files[os.path.basename(n)] = z.read(n)
    X, y, g = [], [], []
    for fname in sorted(files):
        obj = int(fname.split("__")[0].replace("obj", ""))
        pose = int(fname.split("__")[1].split(".")[0])
        img = Image.open(io.BytesIO(files[fname])).convert("L").resize((32, 32), Image.BILINEAR)
        X.append(np.asarray(img, dtype=np.float32).ravel() / 255.0)
        y.append(obj - 1)
        g.append((obj - 1) * 100 + pose // block)
    X, y, g = np.stack(X), np.array(y), np.array(g)
    assert np.allclose(np.sort(X.sum(1)), np.sort(ds.X.sum(1)), atol=1e-3)
    return X, y, g


def grouped_split(X, y, g, seed):
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = [te for _, te in sgk.split(X, y, g)]
    te, va = folds[0], folds[1]
    tr = np.setdiff1d(np.arange(len(y)), np.concatenate([te, va]))
    pp = Preprocessor().fit(X[tr])
    return dict(Xtr=pp.transform(X[tr]), ytr=y[tr], Xva=pp.transform(X[va]), yva=y[va],
                Xte=pp.transform(X[te]), yte=y[te], idx=(tr, va, te))


# ----------------------------------------------------------------------------- runner
class R2:
    def __init__(self, cfg, sel, store, quick=False):
        self.cfg, self.sel, self.store, self.quick = cfg, sel, store, quick
        self.ev = cfg["evaluation"]
        self._ds, self._sp = {}, {}

    def ds(self, d):
        if d not in self._ds:
            self._ds[d] = load_dataset(d, self.cfg["datasets"].get(d, {}))
        return self._ds[d]

    def split(self, d, seed, grouped=False):
        k = (d, seed, grouped)
        if k not in self._sp:
            if grouped:
                X, y, g = load_har_grouped() if d == "har" else load_coil_grouped()
                self._sp[k] = grouped_split(X, y, g, seed)
            else:
                s = self.cfg["split"]
                self._sp[k] = prepared_split(self.ds(d), seed, (s["train"], s["val"], s["test"]))
        return self._sp[k]

    def epochs(self, d):
        e = self.cfg["datasets"].get(d, {}).get("epochs", 200)
        return max(5, e // 20) if self.quick else e

    def _eval(self, Ztr, ytr, Zev, yev, Xev):
        met = evaluate(Ztr, ytr, Zev, yev, Xev, k=self.ev["knn_k"], trust_k=self.ev["trust_k"],
                       trust_max_n=self.ev["trust_max_n"], sil_max_n=self.ev["silhouette_max_n"])
        met.update(extra_metrics(Zev, yev))
        return met

    def deep(self, stage, d, name, hp, seed, eval_on="test", grouped=False, tag=None):
        train_m = "dachp" if name.startswith("dachp") else name
        k = Store.key(stage="r2", d=d, m=name, hp=hp, s=seed, e=eval_on, g=grouped, q=self.quick)
        if self.store.has(k):
            return self.store.recs[k]
        sp = self.split(d, seed, grouped)
        model, info = train_embedder(sp["Xtr"], sp["ytr"], train_m, hp, self.epochs(d), seed, monitor_every=0,
                                     monitor_n=self.ev["monitor_n"])
        Ztr = model.embed(sp["Xtr"])
        Xev, yev = (sp["Xte"], sp["yte"]) if eval_on == "test" else (sp["Xva"], sp["yva"])
        Zev = model.embed(Xev)
        if train_m == "ce_mlp":
            Ztr = Ztr / np.linalg.norm(Ztr, axis=1, keepdims=True)
            Zev = Zev / np.linalg.norm(Zev, axis=1, keepdims=True)
        met = self._eval(Ztr, sp["ytr"], Zev, yev, Xev)
        info.pop("history", None); info.pop("monitor", None)
        rec = dict(key=k, stage=stage, dataset=d, method=name, hp=hp, seed=seed, eval_on=eval_on, grouped=grouped,
                   metrics=met, info=info, tags=[tag] if tag else [], time=time.time())
        self.store.add(rec)
        return rec

    def classical(self, stage, d, name, method, params, seed, grouped=False, tag=None):
        k = Store.key(stage="r2", d=d, m=name, hp=params, s=seed, e="test", g=grouped, q=self.quick)
        if self.store.has(k):
            return self.store.recs[k]
        sp = self.split(d, seed, grouped)
        if method == "raw":
            Ztr, Zev, info = sp["Xtr"], sp["Xte"], {}
            met = self._eval(Ztr, sp["ytr"], Zev, sp["yte"], None)
        else:
            Ztr, Zev, info = run_classical(method, sp["Xtr"], sp["ytr"], sp["Xte"], seed, params)
            met = self._eval(Ztr, sp["ytr"], Zev, sp["yte"], sp["Xte"])
        rec = dict(key=k, stage=stage, dataset=d, method=name, hp=params, seed=seed, eval_on="test", grouped=grouped,
                   metrics=met, info=info, tags=[tag] if tag else [], time=time.time())
        self.store.add(rec)
        return rec

    # ------------------------------------------------------------------ stages
    def stage_overlap(self, d):
        k = Store.key(stage="r2_overlap", d=d)
        if self.store.has(k):
            return
        ds = self.ds(d)
        s = self.cfg["split"]
        fr = (s["train"], s["val"], s["test"])
        e1 = [make_split(ds, sd, fr) for sd in SEEDS_E1]
        res = dict(test_in_e1_trainval_paired=[], test_in_e1_train_any=[], test_in_e1_trainval_any=[],
                   test_in_e1_test_any=[])
        for i, sd in enumerate(SEEDS_E2):
            te2 = make_split(ds, sd, fr)[2]
            tr1, va1, te1 = e1[i]
            res["test_in_e1_trainval_paired"].append(float(np.isin(te2, np.concatenate([tr1, va1])).mean()))
            res["test_in_e1_train_any"].append(float(np.isin(te2, np.concatenate([e[0] for e in e1])).mean()))
            res["test_in_e1_trainval_any"].append(float(np.isin(te2, np.concatenate([np.concatenate([e[0], e[1]]) for e in e1])).mean()))
            res["test_in_e1_test_any"].append(float(np.isin(te2, np.concatenate([e[2] for e in e1])).mean()))
        self.store.add(dict(key=k, stage="overlap", dataset=d, method=None, seed=None,
                            metrics={m: float(np.mean(v)) for m, v in res.items()}, info=dict(per_seed=res,
                            grouped=ds.groups is not None), tags=[], time=time.time()))

    def stage_raw(self, d):
        for sd in SEEDS_E2:
            self.classical("raw", d, "raw", "raw", {}, sd, tag="raw")

    def stage_extra(self, d):
        for sd in SEEDS_E2:
            for m in DEEP:
                self.deep("extra", d, m, self.sel[d][m], sd, tag="extra")

    def stage_ablv2(self, d):
        base = self.sel[d]["dachp_v2"]
        for a, lam in ABL_V2:
            hp = {**base, "alpha": a, "lambda_aux": lam, "tau_init": 0.2}
            for sd in SEEDS_E2:
                self.deep("ablv2", d, "dachp_v2", hp, sd, tag=f"ablv2:a={a},l={lam}")

    def stage_grids(self, d):
        cfgs = [("supcon", {**self.sel[d]["supcon"], "lr": 0.005, "tau": t}, f"grid:supcon:tau={t}") for t in GRID_SUPCON_TAU]
        cfgs += [("proxyanchor", {**self.sel[d]["proxyanchor"], "lr": 0.005, "delta": dl}, f"grid:pa:delta={dl}")
                 for dl in GRID_PA_DELTA]
        for m, hp, tag in cfgs:
            self.deep("grid", d, m, hp, SEEDS_E2[0], eval_on="val", tag=tag)
            for sd in SEEDS_E2:
                self.deep("grid", d, m, hp, sd, tag=tag)

    def stage_grouped(self, d):
        if d not in ("har", "coil20"):
            return
        for sd in SEEDS_E2:
            for m in GROUPED_METHODS:
                if m == "raw":
                    self.classical("grouped", d, "raw", "raw", {}, sd, grouped=True, tag="grouped")
                elif m == "pca":
                    self.classical("grouped", d, "pca", "pca", self.sel[d]["pca"], sd, grouped=True, tag="grouped")
                elif m == "sup_umap_tuned":
                    self.classical("grouped", d, "sup_umap_tuned", "sup_umap", self.sel[d]["sup_umap_tuned"], sd,
                                   grouped=True, tag="grouped")
                else:
                    self.deep("grouped", d, m, self.sel[d][m], sd, grouped=True, tag="grouped")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config_v2.yaml"))
    ap.add_argument("--selected", default=os.path.join(ROOT, "selected_hp_exp2.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results_r2"))
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--stages", nargs="*", default=["overlap", "raw", "extra", "ablv2", "grouped", "grids"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    sel = json.load(open(a.selected))
    datasets = a.datasets or list(cfg["datasets"])
    store = Store(a.out)
    R = R2(cfg, sel, store, quick=a.quick)
    print(f"device={DEVICE}  datasets={datasets}  stages={a.stages}  quick={a.quick}", flush=True)
    for stage in a.stages:
        for d in datasets:
            t0 = time.time()
            try:
                getattr(R, f"stage_{stage}")(d)
                print(f"[{stage:<8}] {d:<14} done in {time.time()-t0:7.1f}s  (runs stored: {len(store.recs)})", flush=True)
            except Exception as e:
                print(f"[{stage:<8}] {d:<14} FAILED: {e}", flush=True)
                traceback.print_exc()
    print("finished.")


if __name__ == "__main__":
    sys.exit(main())
