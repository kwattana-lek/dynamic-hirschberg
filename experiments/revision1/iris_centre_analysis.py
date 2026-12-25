"""Iris-centre accuracy on Columbia Gaze (results/iris_centre_raw.csv.gz): within-person linear fit against the known
horizontal gaze angle, per eye, head yaw and scale; residual SD in iris diameters and equivalent degrees (147 deg per
diameter); 95% CI by resampling people. Also A_c = sum over eyes of the iris-centre position: all people look at the
same target with both eyes, so its within-person SD across gaze directions is an apparent (false) change of alignment."""
import os, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); d = pd.read_csv(os.path.join(HERE, "results", "iris_centre_raw.csv.gz")); K = 147.06; R = {}; rng = np.random.default_rng(0)
def dm(x, c): return x[c] - x.groupby(["subj", "V", "P"])[c].transform("mean")
d["A_mesh"], d["A_iris"] = d.eye1_mesh_x + d.eye2_mesh_x, d.eye1_iris_x + d.eye2_iris_x
def stats(x, m):
    h = dm(x, "H").values; res, sl, rr = [], [], []
    for e in ("eye1", "eye2"):
        y = dm(x, f"{e}_{m}_x").values; k = (h * y).sum() / (h * h).sum(); sl.append(abs(k)); res.append((y - k * h)); rr.append(abs(np.corrcoef(h, y)[0, 1]))
    r = np.concatenate(res); n = len(h) / (len(h) - len(x.groupby(["subj", "V", "P"])) - 1)
    a = dm(x, f"A_{m}").values; return [np.mean(sl), np.mean(rr), np.sqrt((r ** 2).mean() * n), 1.4826 * np.median(np.abs(r)) * np.sqrt(n), np.sqrt((a ** 2).mean() * n)]
def boot(x, m, B=100):
    g = {s: q for s, q in x.groupby("subj")}; ids = list(g); o = []
    for _ in range(B): o.append(stats(pd.concat([g[s].assign(subj=i) for i, s in enumerate(rng.choice(ids, len(ids)))]), m))
    return np.percentile(o, [2.5, 97.5], 0)
for sc in (.5, .25, .125):
    for yaw in (0, 15, 30):
        x = d[(d.scale == sc) & (d.P.abs() == yaw)]
        for m in ("mesh", "iris"):
            s, ci = stats(x, m), boot(x, m); q = R[f"{m} | iris {x.eye1_mesh_d.median():.0f}px | yaw {yaw}"] = dict(images=len(x), slope=s[0], r=s[1], residual_sd=s[2], residual_sd_deg=s[2] * K, residual_robust=s[3], A_sd=s[4], A_sd_deg=s[4] * K, A_sd_deg_ci=(ci[:, 4] * K).tolist(), residual_sd_ci=ci[:, 2].tolist())
            print(sc, yaw, m, {a: np.round(b, 4) for a, b in q.items()})
json.dump(R, open(os.path.join(HERE, "results", "iris_centre_analysis.json"), "w"), indent=2, default=float)
# reflex availability on Columbia
import gzip, sys; sys.path.insert(0, os.path.join(HERE, "..", "..", "src")); from dh_adaptive import select_pair
C = json.load(gzip.open(os.path.join(HERE, "results", "columbia_candidates.json.gz"))); o = {}
for sc in (.5, .25, .125):
    q = [r for r in C if r["scale"] == sc and r["face"]]; o[sc] = dict(n=len(q), fixed=100 * np.mean([r["fix"][0][1] and r["fix"][1][1] for r in q]), adaptive=100 * np.mean([all(z is not None for z in select_pair(*[np.array(c).reshape(-1, 3) for c in r["cand"]])) for r in q]))
print(o); json.dump(o, open(os.path.join(HERE, "results", "columbia_reflex.json"), "w"))
