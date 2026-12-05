# Interpretation of the de-repressed gene calls (all runs of derepression_XDP_vs_BICAN_zones.ipynb).
# 1. status of every called gene in every MSN type (called / not significant / expressed in healthy / ...)
# 2. where each gene is normally expressed in the striatum: detection rate in every Slide-tags cell type
#    (controls and XDP, same dataset) -> ectopic gene vs. gene of another striatal cell type
# 3. strength ranking
import sys
import numpy as np
import pandas as pd
import h5py
from anndata.io import read_elem

sys.path.insert(0, "/home/gdallagl/myworkdir/XDP/script/de-repression")

RES_DIR = "/home/gdallagl/myworkdir/XDP/data/_old/derepression_XDP_zones"
OUT_DIR = f"{RES_DIR}/interpretation"
XDP_PATH = "/home/gdallagl/myworkdir/XDP/data/XDP/SlideTags_dataset/all_lib_adata_zoned_ct-cured_aligned.h5ad"
RUNS = ["Matrix", "Patch", "Matrix_D1", "Matrix_D2", "Patch_D1", "Patch_D2", "eMSN_D1D2"]
N_CELLS_PER_TYPE = 1500     # cells subsampled per (cell type, condition) for the detection rates
SEED = 0
# cell type groups (Slide-tags ct_for_deg labels)
MSN = ["Matrix_D1", "Matrix_D2", "Patch_D1", "Patch_D2", "eMSN_D1D2"]
OTHER_NEURON = ["eMSN_NUDAP", "eMSN_StrioMat", "OT_D1_ICj", "Cholinergic GABA", "STR FS PTHLH-PVALB GABA",
                "STR SST-CHODL GABA", "STR TAC3 GABA", "STR RSPO2 GABA", "LAMP5 GABA", "VIP GABA", "TAFA1", "non-MSN"]
GLIA = ["Astrocyte", "Oligodendrocyte", "Microglia", "Macrophages", "Ependymal", "Tcells", "Bcells"]
VASCULAR = ["Endothelial_BBB", "Pericytes", "SmoothMuscleCells", "Fibroblasts"]
ON_THR = 0.10               # "expressed" in a cell type = detection rate >= this in controls
OFF_THR = 0.05              # "not expressed anywhere" = detection rate < this in every control cell type

import os
os.makedirs(OUT_DIR, exist_ok=True)

# ── 1. status of every called gene in every run ───────────────────────────────
STATUS_ORDER = ["DE-REPRESSED - XDP-specific", "DE-REPRESSED - age-like", "up, but few XDP donors above healthy",
                "not significant", "expressed in healthy here", "zone untestable"]
SHORT = {"DE-REPRESSED - XDP-specific": "CALLED", "DE-REPRESSED - age-like": "CALLED(age)",
         "up, but few XDP donors above healthy": "up-few-donors", "not significant": "n.s.",
         "expressed in healthy here": "ON-in-healthy", "zone untestable": "untestable"}
gz_all, tested_all = {}, {}
for r in RUNS:
    gz_all[r] = pd.read_csv(f"{RES_DIR}/{r}/split_A/gene_x_zone_results.csv")
    tested_all[r] = pd.read_csv(f"{RES_DIR}/{r}/split_A/derepression_all_tested.csv")

called_any = sorted(set().union(*[set(t.loc[t.called, "gene"]) for t in tested_all.values()]))
status = pd.DataFrame(index=called_any, columns=RUNS, dtype=object)
for r in RUNS:
    g = gz_all[r]
    g = g[g.gene.isin(called_any)].assign(rank=lambda d: d.status.map({s: i for i, s in enumerate(STATUS_ORDER)}))
    best = g.sort_values("rank").drop_duplicates("gene").set_index("gene")
    status[r] = best.status.map(SHORT).reindex(called_any).fillna("not tested")
status.to_csv(f"{OUT_DIR}/status_per_run.csv")

# ── 2. strength per gene (best called pair over all runs) ─────────────────────
rows = []
for r in RUNS:
    t = tested_all[r]
    c = t[t.called].assign(run=r)
    rows.append(c)
calls = pd.concat(rows, ignore_index=True)
calls["log2FC"] = calls.logFC_XDPvsCtrl / np.log(2)
calls["donor_frac"] = calls.n_xdp_above_bican / calls.n_xdp_donors
strength = (calls.sort_values("log2FC", ascending=False).groupby("gene")
            .agg(best_run=("run", "first"), best_zone=("zone", "first"), max_log2FC=("log2FC", "first"),
                 dr_BICAN=("dr_BICAN_test", "first"), dr_ctrl=("dr_ST_ctrl", "first"), dr_XDP=("dr_XDP", "first"),
                 donor_frac=("donor_frac", "first"), min_fdr=("fdr_XDPvsCtrl", "min"),
                 robust_all=("robust", "all"), age_like_any=("age_like", "any"),
                 n_runs=("run", "nunique"), runs=("run", lambda x: ",".join(sorted(set(x)))),
                 n_pairs=("run", "size")))

# ── 3. detection rate of the called genes in every Slide-tags cell type ───────
f = h5py.File(XDP_PATH, "r")
obs = read_elem(f["obs"])
sym = read_elem(f["var"])["gene_symbol"].astype(str).values
col_of = {s: i for i, s in enumerate(sym)}
genes = [g for g in called_any if g in col_of]
cols = np.array([col_of[g] for g in genes])

ct = obs["ct_for_deg"].astype(str).values
cond = obs["condition"].astype(str).values
rng = np.random.default_rng(SEED)
grp = pd.Series(np.arange(len(obs))).groupby([ct, cond]).apply(lambda s: s.values)
grp = grp[[not k[0].startswith("-") for k in grp.index]]

indptr = f["layers/counts/indptr"][:]
data_ds, ind_ds = f["layers/counts/data"], f["layers/counts/indices"]
col_pos = {c: j for j, c in enumerate(cols)}
dr_rows = {}
for (cell_type, condition), idx in grp.items():
    take = np.sort(rng.choice(idx, min(N_CELLS_PER_TYPE, len(idx)), replace=False))
    det = np.zeros(len(cols))
    for i in take:
        ind = ind_ds[indptr[i]:indptr[i + 1]]
        hit = np.isin(ind, cols)
        if hit.any():
            dat = data_ds[indptr[i]:indptr[i + 1]][hit]
            for c in ind[hit][dat > 0]:
                det[col_pos[c]] += 1
    dr_rows[(cell_type, condition)] = det / len(take)
    print(cell_type, condition, len(take), flush=True)
f.close()
dr_ct = pd.DataFrame(dr_rows, index=genes).T          # (cell type, condition) x genes
dr_ct.index.names = ["cell_type", "condition"]
dr_ct.to_csv(f"{OUT_DIR}/detection_rate_per_celltype.csv")

ctrl = dr_ct.xs("healthy", level="condition")
xdp = dr_ct.xs("diseased", level="condition")

def top_type(row, types):
    s = row.reindex(types).dropna()
    return (s.idxmax(), s.max()) if len(s) else (None, np.nan)

ann = []
for g in genes:
    c, x = ctrl[g], xdp[g]
    t_msn, v_msn = top_type(c, MSN)
    t_neu, v_neu = top_type(c, OTHER_NEURON)
    t_gli, v_gli = top_type(c, GLIA)
    t_vas, v_vas = top_type(c, VASCULAR)
    t_all, v_all = c.idxmax(), c.max()
    if v_all < OFF_THR:
        origin = "ectopic: off in every striatal cell type"
    elif t_all in GLIA:
        origin = "glia/immune gene"
    elif t_all in VASCULAR:
        origin = "vascular gene"
    elif t_all in OTHER_NEURON:
        origin = "other-neuron gene"
    elif t_all in MSN:
        origin = "gene of another MSN type"
    else:
        origin = "other"
    # is the gene also up in XDP outside MSNs? (disease-wide / ambient)
    nonmsn = [t for t in GLIA + VASCULAR + OTHER_NEURON if t in c.index and t in x.index]
    up_nonmsn = (x[nonmsn] - c[nonmsn]).idxmax()
    ann.append({"gene": g, "origin": origin, "top_ctrl_type": t_all, "top_ctrl_DR": v_all,
                "top_MSN": t_msn, "top_MSN_DR": v_msn, "top_neuron": t_neu, "top_neuron_DR": v_neu,
                "top_glia": t_gli, "top_glia_DR": v_gli, "top_vascular": t_vas, "top_vascular_DR": v_vas,
                "nonMSN_most_up_in_XDP": up_nonmsn,
                "nonMSN_max_XDP_minus_ctrl": (x[nonmsn] - c[nonmsn]).max()})
ann = pd.DataFrame(ann).set_index("gene")

final = strength.join(ann).join(status.add_prefix("status_"))
final = final.sort_values(["n_runs", "max_log2FC"], ascending=False)
final.to_csv(f"{OUT_DIR}/called_genes_interpretation.csv")
print(final.origin.value_counts())

# ── 4. ambient check: classic glia / vascular markers in Matrix MSNs, XDP vs controls (per donor) ──
MARK = {"oligo": ["MBP", "PLP1", "MOBP", "ST18", "MOG"], "astro": ["GFAP", "AQP4", "SLC1A2", "GJA1", "SLC1A3"],
        "micro": ["CX3CR1", "P2RY12", "CSF1R", "C3"], "vascular": ["CLDN5", "FLT1", "VWF", "COL1A2", "ACTA2"],
        "MSN_ctrl": ["PPP1R1B", "DRD1", "PENK"]}
f = h5py.File(XDP_PATH, "r")
mk = [g for v in MARK.values() for g in v if g in col_of]
mcols = np.array([col_of[g] for g in mk])
out = []
for d, sub in obs[obs.ct_for_deg.astype(str).isin(["Matrix_D1", "Matrix_D2"])].groupby("donor_id", observed=True):
    idx = np.flatnonzero(obs.index.isin(sub.index))
    idx = np.sort(rng.choice(idx, min(600, len(idx)), replace=False))
    det = np.zeros(len(mcols))
    for i in idx:
        ind = f["layers/counts/indices"][indptr[i]:indptr[i + 1]]
        dat = f["layers/counts/data"][indptr[i]:indptr[i + 1]]
        det += np.isin(mcols, ind[dat > 0])
    out.append(pd.Series(det / len(idx), index=mk, name=d).to_frame().T.assign(condition=sub.condition.astype(str).iloc[0]))
f.close()
pd.concat(out).to_csv(f"{OUT_DIR}/ambient_markers_in_matrix_MSN_per_donor.csv")

# ── 5. specificity: genes called in only one single MSN type, status in the others ──
singles = ["Matrix_D1", "Matrix_D2", "Patch_D1", "Patch_D2", "eMSN_D1D2"]
isc = status[singles].apply(lambda c: c.str.startswith("CALLED"))
only = status[isc.sum(axis=1) == 1]
for r in singles:
    o = only[isc.loc[only.index, r]]
    print(r, "called only here:", len(o))
    print(pd.concat({s: o[s].value_counts() for s in singles if s != r}, axis=1).fillna(0).astype(int))
