"""Figure: (A) CNN-only F1 for one generator factor at a time outside the training range; (B) share of sequences flagged
as not Healthy versus deviation size on the physiological generator."""
import os, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); F = json.load(open(H + "/heldout_factors.json")); G = json.load(open(H + "/generalization.json"))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}); fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
lab = {"Nominal": "Nominal", "Larger deviations (0.21-0.35)": "Larger deviations (0.21–0.35)", "Noise SD 0.021-0.03": "Noise SD 0.021–0.03", "Gaze level up to 0.22, 3-5 shifts/5 s": "More and larger gaze shifts", "Longer, slower episodes": "Longer, slower episodes", "Dropout 11-18%, more blinks and bursts": "More missing frames", "Brief episodes (0.4-0.8 s)": "Brief episodes", "Smaller deviations (0.04-0.08)": "Smaller deviations (0.04–0.08)", "Baseline offset 0.05-0.08": "Larger baseline offset (0.05–0.08)"}
for i, (k, l) in enumerate(lab.items()):
    m, s = F[k]["CNN"]; ax[0].barh(i, m, xerr=s, color="#2a6fbb" if m > .9 else "#c8553d", height=.65, capsize=2); ax[0].text(m + s + .015, i, f"{m:.2f}", va="center", fontsize=9)
ax[0].set_yticks(range(len(lab)), lab.values()); ax[0].invert_yaxis(); ax[0].set_xlim(0, 1.1); ax[0].set_xlabel("Weighted F1-score, CNN-only"); ax[0].set_title("(A) One factor outside the training range", loc="left", fontsize=11)
x = [np.mean([float(v) for v in k.split("-")]) for k in G["size"]]
for tr, c, mk in (("Original", "#2a6fbb", "o"), ("Both", "#e08a1e", "s")):
    for cl, ls, nm in (("detected_int", "-", "Intermittent"), ("detected_const", "--", "Constant")):
        v = np.array([G["size"][k][tr][cl] for k in G["size"]]); ax[1].errorbar(x, 100 * v[:, 0], 100 * v[:, 1], color=c, ls=ls, marker=mk, ms=5, capsize=2, label=f"{nm}, trained on {'original' if tr == 'Original' else 'both generators'}")
fp = 100 * (1 - G["specificity_phys"]["Original"][0]); ax[1].axhline(fp, color="grey", ls=":", lw=1.2); ax[1].text(65, fp - 6, "false-positive rate", color="dimgrey", fontsize=9, ha="right")
ax[1].set_xlabel("Deviation size (prism diopters)"); ax[1].set_ylabel("Flagged as deviated (%)"); ax[1].set_ylim(0, 104); ax[1].set_xlim(0, 66); ax[1].legend(frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1.02, .16), handlelength=2.4); ax[1].set_title("(B) Detection by deviation size", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(H + "/figure_generalization.png", dpi=250)
