"""Summary, failure causes, gate and classification for the full-resolution clips (output of video_fullres.py),
for both detectors and all image widths. Gate and models as in experiments/v2; no retraining, no changed setting.
Output: results/fullres_summary.csv, results/fullres_windows.csv"""
import os, json, numpy as np, pandas as pd
import generalization as X
from dh_measure import quality_gate
from tensorflow.keras.models import load_model
S, T, HERE = X.S, X.T, X.HERE; D = os.path.join(HERE, "results", "fullres"); ids = pd.read_csv(os.path.join(HERE, "..", "real_video", "dreamstime_video_ids.csv"), dtype=str)
nets = {n: [load_model(os.path.join(X.ROOT, "experiments", "v2", "results", "models", f"{n}_seed{s}.keras"), custom_objects={"PosEmb": S.PosEmb}) for s in r] for n, r in (("CNN-only", S.SEEDS), ("CNN-Transformer", [0]), ("CNN-BiLSTM", [0]), ("BiLSTM-only", [0]))}
summ, win, meta, xs = [], [], [], []
for _, q in ids.iterrows():
    for width in ("native", "1920", "580"):
        p = os.path.join(D, f"{q.group}_{q.dreamstime_id}_{width}.csv")
        if not os.path.exists(p): continue
        d = pd.read_csv(p); face = (d.face > 0).values; op = d[["eye1_open", "eye2_open"]].min(axis=1).values; con = d[["eye1_contrast", "eye2_contrast"]].min(axis=1).values; r = dict(video=q.manuscript_label, width=width, w=d.w[0], h=d.h[0], n=len(d), iris_px=np.nanmedian(d[["eye1_d", "eye2_d"]].values), peak=np.nanmedian(d[["eye1_peak", "eye2_peak"]].values), abs_yaw=d.yaw.abs().median())
        for det in ("fix", "ad"):
            U = d[[f"eye1_{det}_u", f"eye2_{det}_u"]].values.astype("float32"); M = d[[f"eye1_{det}_valid", f"eye2_{det}_valid"]].values.astype("float32"); j = M.prod(1) > 0; A = U.sum(1)
            r |= {f"{det}_joint": 100 * j.mean(), f"{det}_A": np.median(A[j]) if j.any() else np.nan, f"{det}_iqr": np.subtract(*np.percentile(A[j], [75, 25])) if j.any() else np.nan}
            if det == "ad":
                c = np.where(~face, "no face", np.where(j, "ok", np.where(op < .35, "lid closure", np.where(con < 30, "low contrast", "pair mismatch")))); r |= {k: 100 * (c == k).mean() for k in ("no face", "lid closure", "low contrast", "pair mismatch")}
            for w in range(len(d) // T):
                u, m = U[w * T:(w + 1) * T], M[w * T:(w + 1) * T]; J = m.prod(1) > 0; o = dict(video=q.manuscript_label, width=width, detector=det, window=w + 1, A=np.median(u.sum(1)[J]) if J.any() else np.nan)
                for t, a, b in (("default", .7, 15), ("lenient", .5, 30), ("strict", .9, 15)): ok, f, gap, _ = quality_gate(m[:, 0], m[:, 1], a, b); o |= {t: ok, "joint": 100 * f, "gap": gap}
                win.append(o); xs.append(S.net_input(u[None], m[None])[0])
        summ.append(r)
xs = np.array(xs); w = pd.DataFrame(win)
for n, ms in nets.items(): Y = np.array([k.predict(xs, verbose=0).argmax(1) for k in ms]).T; w[n] = ["/".join(S.CLASSES[i][0] for i in y) for y in Y]
s = pd.DataFrame(summ); s.to_csv(os.path.join(HERE, "results", "fullres_summary.csv"), index=False, float_format="%.3f"); w.to_csv(os.path.join(HERE, "results", "fullres_windows.csv"), index=False, float_format="%.3f")
pd.set_option("display.width", 250); print(s.round(2).to_string()); print(w[(w.width == "native") | w.default].round(3).to_string())
