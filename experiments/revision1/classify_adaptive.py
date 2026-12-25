"""Real clips with the adaptive detector: per-clip availability, failure causes, gate and classification.
Input results/video_frames.csv. Gate and models as in experiments/v2 (default q = 0.7, g = 15; lenient q = 0.5, g = 30).
Output results/video_summary.csv, results/video_windows.csv, results/video_noise.json"""
import os, json, numpy as np, pandas as pd
import generalization as X
from dh_measure import quality_gate
from tensorflow.keras.models import load_model
S, T = X.S, X.T; HERE = X.HERE; v = pd.read_csv(os.path.join(HERE, "results", "video_frames.csv"), dtype={"clip": str})
nets = {n: [load_model(os.path.join(X.ROOT, "experiments", "v2", "results", "models", f"{n}_seed{s}.keras"), custom_objects={"PosEmb": S.PosEmb}) for s in r] for n, r in (("CNN-only", S.SEEDS), ("CNN-Transformer", [0]), ("CNN-BiLSTM", [0]), ("BiLSTM-only", [0]))}
summ, win, noise = [], [], {}
for i, ((g, c), d) in enumerate(v.groupby(["group", "clip"], sort=False)):
    name = f"{g} {i + 1 if g == 'Normal' else i - 6}"; U = d[["eye1_ad_u", "eye2_ad_u"]].values.astype("float32"); M = d[["eye1_ad_valid", "eye2_ad_valid"]].values.astype("float32"); j = M.prod(1) > 0; A = U.sum(1)
    bad = ~j & (d.face > 0).values; op = d[["eye1_open", "eye2_open"]].min(axis=1).values; con = d[["eye1_contrast", "eye2_contrast"]].min(axis=1).values
    cause = np.where(~(d.face > 0).values, "no face", np.where(j, "ok", np.where(op < .35, "lid closure", np.where(con < 30, "low contrast", "pair mismatch"))))
    e = {}
    for k in (0, 1): m = M[:, k] > 0; du = np.diff(U[:, k])[m[1:] & m[:-1]]; e[k] = float(1.4826 * np.median(np.abs(du - np.median(du))) / np.sqrt(2)) if len(du) > 20 else np.nan
    noise[name] = e
    summ.append(dict(video=name, clip=c, seconds=round(len(d) / 30, 1), iris_px=np.nanmedian(d[["eye1_d", "eye2_d"]].values), abs_yaw=d.yaw.abs().median(), fixed_joint=100 * (d.eye1_fix_valid * d.eye2_fix_valid).mean(), adaptive_joint=100 * j.mean(),
                     A_median=np.median(A[j]) if j.any() else np.nan, A_iqr=np.subtract(*np.percentile(A[j], [75, 25])) if j.any() else np.nan, **{q: 100 * (cause == q).mean() for q in ("no face", "lid closure", "low contrast", "pair mismatch")}))
    for w in range(len(d) // T):
        u, m = U[w * T:(w + 1) * T], M[w * T:(w + 1) * T]; x = S.net_input(u[None], m[None]); J = m.prod(1) > 0; r = dict(video=name, window=w + 1, A=np.median(u.sum(1)[J]) if J.any() else np.nan)
        for t, q, gp in (("default", .7, 15), ("lenient", .5, 30)): ok, f, gap, why = quality_gate(m[:, 0], m[:, 1], q, gp); r |= {t: ok, "joint": 100 * f, "gap": gap}
        for n, ms in nets.items(): r[n] = "/".join(S.CLASSES[int(k.predict(x, verbose=0).argmax())][0] for k in ms)
        win.append(r)
s, w = pd.DataFrame(summ), pd.DataFrame(win); s.to_csv(os.path.join(HERE, "results", "video_summary.csv"), index=False, float_format="%.3f"); w.to_csv(os.path.join(HERE, "results", "video_windows.csv"), index=False, float_format="%.3f"); json.dump(noise, open(os.path.join(HERE, "results", "video_noise.json"), "w"))
print(s.round(2).to_string()); print(w.round(3).to_string()); print(noise)
