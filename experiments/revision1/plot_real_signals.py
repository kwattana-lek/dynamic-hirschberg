"""Figure: three real 10-s windows measured at full resolution (results/fullres)."""
import os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "results", "fullres")
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
for a, (f, w, t) in zip(ax, (("Strabismus_252652595", 1, "(A) Strabismus 6, window 2: Constant"), ("Strabismus_124197414", 0, "(B) Strabismus 1, window 1: Intermittent"), ("Normal_205252777", 0, "(C) Normal 3, window 1: Intermittent"))):
    d = pd.read_csv(os.path.join(D, f + "_native.csv")).iloc[w * 300:(w + 1) * 300]; x = np.arange(300) / 30; v = [d[f"eye{k}_ad_valid"].values > 0 for k in (1, 2)]; u = [np.where(m, d[f"eye{k}_ad_u"], np.nan) for k, m in zip((1, 2), v)]
    a.fill_between(x, -1, 1, where=~(v[0] & v[1]), color=".85", lw=0, step="mid"); a.axhline(0, color=".5", lw=.7)
    a.plot(x, u[0], color="#3b75af", lw=1.2, label="Eye 1, $u_1$"); a.plot(x, u[1], color="#ef8636", lw=1.2, ls="--", label="Eye 2, $u_2$"); a.plot(x, u[0] + u[1], color="k", lw=1.7, label="Binocular index $u_1+u_2$"); a.set_title(t, fontsize=10); a.set_xlabel("Time (s)"); a.set_ylim(-.6, .5); a.grid(alpha=.25)
ax[0].set_ylabel("Signed normalized displacement"); ax[0].legend(fontsize=7.5, loc="upper right"); fig.tight_layout(); fig.savefig(os.path.join(H, "results", "figure_real_signals.png"), dpi=300)
