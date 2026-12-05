# Summary figure for interpret_derepressed_genes.py (reads its CSVs only).
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "/home/gdallagl/myworkdir/XDP/data/_old/derepression_XDP_zones/interpretation"
LOW_EVERYWHERE = 0.10    # max control detection over all striatal types below this -> "absent from striatum"

f = pd.read_csv(f"{OUT_DIR}/called_genes_interpretation.csv", index_col=0)
f["class"] = np.where(f.top_ctrl_DR < LOW_EVERYWHERE, "absent from striatum (ectopic)",
             f.origin.replace({"other-neuron gene": "interneuron / eMSN gene", "gene of another MSN type": "interneuron / eMSN gene",
                               "glia/immune gene": "glia / immune gene", "vascular gene": "vascular gene"}))
f.to_csv(f"{OUT_DIR}/called_genes_interpretation.csv")
amb = pd.read_csv(f"{OUT_DIR}/ambient_markers_in_matrix_MSN_per_donor.csv", index_col=0)
markers = [c for c in amb.columns if c not in ("condition", "n")]
ratio = amb.groupby("condition")[markers].mean().T
ratio = (ratio.diseased / ratio.healthy).sort_values()

classes = ["absent from striatum (ectopic)", "interneuron / eMSN gene", "glia / immune gene", "vascular gene"]
cnt = pd.crosstab(f["class"], f.age_like_any).reindex(classes).fillna(0)
top = f.sort_values(["n_runs", "max_log2FC"], ascending=False).head(25)
pal = dict(zip(classes, ["#c0392b", "#2e86c1", "#27ae60", "#8e44ad"]))

text = (
    "QUESTION\nWhich kind of genes are de-repressed in XDP MSNs, how strong is it, and is it cell-type specific?\n\n"
    "HOW\nAll genes called in any run (Matrix, Patch merged; 5 single MSN types; split A). For each gene: "
    "detection rate (DR) in every Slide-tags cell type of the 4 controls (same dataset) -> where it is normally "
    f"expressed in the striatum; 'ectopic' = DR < {LOW_EVERYWHERE:.0%} in every cell type. Ambient check: classic glia / "
    "vascular markers in Matrix MSNs, XDP vs controls (per donor mean).\n\n"
    "RESULTS\n"
    + "; ".join(f"{c}: {int(cnt.loc[c].sum())}" for c in classes) + f" (total {len(f)}).\n"
    f"Strength: DR goes from ~1-4% (healthy, controls) to ~5-15% (XDP); max ~16-30x (COL4A2, CACNG5, APBB1IP). "
    f"Only FAM110C is called in all 5 MSN types; ABCA13, KLC3, RASA3 in 4.\n"
    f"Ambient: oligodendrocyte markers higher in XDP MSNs (MBP {ratio['MBP']:.1f}x, PLP1 {ratio['PLP1']:.1f}x); "
    f"vascular / microglia markers flat (COL1A2 {ratio['COL1A2']:.1f}x, P2RY12 {ratio['P2RY12']:.1f}x).\n\n"
    "INTERPRETATION\nThree biologies: (1) ectopic testis / cilia / epithelial / muscle genes switched on = loss of "
    "repression in the strict sense; (2) genes of interneurons / eMSNs gained by canonical MSNs = blurring of MSN "
    "identity; (3) glia / vascular genes: oligodendrocyte genes may be ambient RNA (XDP tissue has more myelin "
    "signal); vascular-source calls are not explained by generic vascular ambient. Effects are small and in a minority "
    "of cells: a partial, cell-to-cell variable de-repression, not a switch of the whole population."
)
text = "\n".join(textwrap.fill(l, 88) if l else "" for l in text.split("\n"))

fig = plt.figure(figsize=(20, 10))
ax_t = fig.add_axes([0.01, 0.02, 0.36, 0.96]); ax_t.axis("off")
ax_t.text(0, 1, text, va="top", ha="left", fontsize=9, family="monospace")

ax1 = fig.add_axes([0.42, 0.58, 0.18, 0.35])
ax1.barh(range(len(classes)), cnt.get(False, 0), color=[pal[c] for c in classes], label="XDP-specific")
ax1.barh(range(len(classes)), cnt.get(True, 0), left=cnt.get(False, 0), color=[pal[c] for c in classes], alpha=0.4, hatch="//", label="age-like")
ax1.set_yticks(range(len(classes))); ax1.set_yticklabels(classes, fontsize=8); ax1.invert_yaxis()
ax1.set_xlabel("called genes"); ax1.legend(fontsize=8); ax1.set_title("where are the genes normally expressed?", fontsize=10)

ax2 = fig.add_axes([0.42, 0.08, 0.18, 0.38])
ax2.barh(range(len(ratio)), ratio.values, color="grey")
ax2.axvline(1, c="k", lw=0.8)
ax2.set_yticks(range(len(ratio))); ax2.set_yticklabels(ratio.index, fontsize=7)
ax2.set_xlabel("XDP / control detection in Matrix MSNs"); ax2.set_title("ambient check: classic markers", fontsize=10)

ax3 = fig.add_axes([0.70, 0.08, 0.28, 0.85])
y = np.arange(len(top))[::-1]
for yi, (g, r) in zip(y, top.iterrows()):
    ax3.annotate("", xy=(r.dr_XDP, yi), xytext=(r.dr_ctrl, yi), arrowprops=dict(arrowstyle="->", color=pal[r["class"]], lw=1.8))
    ax3.scatter(r.dr_BICAN, yi, marker="|", c="k", s=80)
ax3.set_xlim(0, top[["dr_XDP", "dr_ctrl", "dr_BICAN"]].max().max() * 1.08); ax3.set_ylim(-0.7, len(top) - 0.3)
ax3.set_yticks(y); ax3.set_yticklabels([f"{g}  ({r.n_runs} runs{', age' if r.age_like_any else ''})" for g, r in top.iterrows()], fontsize=8)
ax3.set_xlabel("detection rate in MSNs (best called zone): control -> XDP;  | = BICAN healthy")
ax3.set_title("top 25 genes (most runs, then largest fold change)", fontsize=10)
ax3.legend(handles=[plt.Line2D([], [], color=pal[c], lw=2, label=c) for c in classes], fontsize=7, loc="lower right")
fig.savefig(f"{OUT_DIR}/SUMMARY_interpretation.png", dpi=130, bbox_inches="tight")
print(cnt)
