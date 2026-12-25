"""
Revision 1: tests of the temporal classifier outside its own generator, and ablation of the signal definition.

Unit conversion (literature means): Hirschberg ratio 12.9 deg/mm (Schaeffel 2002, SD ~1.36), horizontal iris
diameter 11.4 mm (Tengtrisorn 2022, SD ~0.6) -> 1 iris diameter = 147 deg; PD = 100 tan(angle).

PHYS: an independently structured generator, parameterised in degrees / prism dioptres from published values.
  angle kappa 3.9 +- 2.7 deg per eye, interocular r = 0.90 (Schaeffel 2002); individual Hirschberg ratio and iris
  size; deviation 10-60 PD; smooth (logistic) onset/offset; episode and interval durations log-normal (median 2 s
  and 3 s); variable deviation size between and during episodes; AR(1) noise; saccades with fixation intervals
  0.3-3 s; gaze gain mismatch between the eyes; missing frames clustered, and more likely during gaze shifts.
PARAM: the original generator with every parameter range moved outside the training range (held-out parameters).
REALNOISE: original clean trajectories + noise residuals and validity masks taken from the real clip Strabismus 6.

A  train on original (saved CNN-only, 5 seeds) -> test on original / PARAM / PHYS / REALNOISE
B  train on PHYS -> test on PHYS / original / PARAM / REALNOISE; train on the union -> all
C  sensitivity by deviation size (PD), PHYS, with specificity on PHYS-Healthy
D  signal ablation (CNN-only and RF, retrained; original data and PHYS): u1,u2 signed (default); binocular index A;
   unsigned |u1|,|u2|; one eye; image-coordinate sum (no temporal sign convention); and a two-threshold rule on A
Baselines RF are included throughout. Output: results/generalization.json
"""
import os, sys, json, numpy as np, pandas as pd
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "experiments", "v2")]
import tensorflow as tf, run_synthetic_v2 as S, generate_synthetic_v2 as G
from sklearn.metrics import f1_score, recall_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
T = 300; HR, HR_SD, IRIS, IRIS_SD = 12.9, 1.36, 11.4, 0.6
pd2deg = lambda p: np.degrees(np.arctan(np.asarray(p) / 100)); deg2pd = lambda a: 100 * np.tan(np.radians(a))


def phys_seq(rng, cls, pd_range=(10, 60)):
    hr = np.clip(rng.normal(HR, HR_SD), 9, 17) * np.clip(rng.normal(1, .03, 2), .9, 1.1); iris = np.clip(rng.normal(IRIS, IRIS_SD), 10, 13)
    k = rng.multivariate_normal([3.9, 3.9], 2.7 ** 2 * np.array([[1, .9], [.9, 1]]))
    # conjugate gaze (deg): fixations of 0.3-3 s, saccades of ~2 frames, eyes not perfectly yoked (vergence / gain mismatch)
    g = np.zeros(T); t = 0; lev = rng.normal(0, 5); sac = np.zeros(T, bool)
    while t < T:
        n = int(rng.uniform(9, 90)); g[t:t + n] = lev; new = np.clip(lev * .5 + rng.normal(0, 5), -20, 20)
        if t + n < T: sac[max(0, t + n - 1):t + n + 2] = True
        t += n; lev = new
    g = np.convolve(np.pad(g, 1, mode="edge"), [.25, .5, .25], "valid"); mis = rng.normal(0, .05)
    a = np.stack([k[0] + g * (1 + mis), k[1] - g * (1 - mis)], 1)
    env = np.zeros(T); size = rng.uniform(*pd_range)
    if cls == "Constant": env = 1 + np.interp(np.arange(T), np.linspace(0, T - 1, 8), rng.normal(0, .08, 8))
    if cls == "Intermittent":
        for _ in range(500):
            env = np.zeros(T); t = -rng.uniform(0, 150)
            while t < T:
                t += rng.lognormal(np.log(90), .6); d = rng.lognormal(np.log(60), .6); tau = rng.uniform(2, 8); x = np.arange(T)
                env = np.maximum(env, rng.uniform(.8, 1.2) / (1 + np.exp(-np.clip((x - t) / tau, -50, 50))) / (1 + np.exp(np.clip((x - t - d) / tau, -50, 50)))); t += d
            if (env < .2).sum() >= 20 and (env > .5).sum() >= 20: break
    e = int(rng.integers(2)); a[:, e] += float(rng.choice([-1, 1])) * pd2deg(size) * env
    u = a / hr / iris                                                      # deg -> mm -> iris diameters
    sg, rho = rng.uniform(.005, .02), rng.uniform(0, .8); w = rng.normal(0, 1, (T, 2)); n = np.zeros((T, 2)); n[0] = w[0]
    for i in range(1, T): n[i] = rho * n[i - 1] + np.sqrt(1 - rho ** 2) * w[i]
    u = u + sg * n; m = np.ones((T, 2))
    for _ in range(rng.poisson(3)): s0 = rng.integers(0, T - 12); m[s0:s0 + rng.integers(3, 12)] = 0
    m[sac & (rng.random(T) < .4)] = 0
    for j in range(2):
        for _ in range(rng.poisson(1.5)): s0 = rng.integers(0, T - 25); m[s0:s0 + rng.integers(3, 25), j] = 0
        m[rng.random(T) < rng.uniform(0, .08), j] = 0
    u[m == 0] = 0
    return u.astype("float32"), m.astype("float32"), size


def phys_set(seed, n, **kw):
    rng = np.random.default_rng(seed); U, M, Y, Z = [], [], [], []
    for k, c in enumerate(S.CLASSES):
        for _ in range(n): u, m, z = phys_seq(rng, c, **kw); U.append(u); M.append(m); Y.append(k); Z.append(z)
    return np.stack(U), np.stack(M), np.array(Y), np.array(Z)


# held-out parameters: every range disjoint from (or beyond) the training range
def param_set(seed, n):
    old = G._trapezoid, G._intermittent
    def inter(rng, amp):
        for _ in range(1000):
            env = np.zeros(T)
            for _ in range(int(rng.integers(1, 3))):                       # 1-2 episodes per 10 s, longer plateaus and slower ramps
                env = np.maximum(env, G._trapezoid(rng.integers(-40, T - 9), rng.integers(31, 50), rng.integers(76, 130), rng.integers(31, 50)))
            if (env < .1).sum() >= 20 and (env > .5).sum() >= 20: return amp * env
        raise RuntimeError
    G._intermittent = inter
    r = G.generate_set(seed, n, sigma=(.021, .03), gaze=.22, n_gaze_shifts=(3, 5), drop=(.11, .18), burst_p=.5, blinks=(3, 5),
                       amp_int=(.21, .30), amp_const=(.26, .35), kappa=(.05, .08))
    G._trapezoid, G._intermittent = old
    return r[0], r[1], r[2], None


def realnoise_set(seed, n):
    """clean generator trajectories + residuals and masks of random 300-frame segments of the real clip Strabismus 6"""
    df = pd.read_csv(os.path.join(ROOT, "experiments", "v2", "results", "real_video", "Strabismus_252652595_signal.csv"))
    u = df[["eye1_u", "eye2_u"]].values; m = df[["eye1_valid", "eye2_valid"]].values.astype("float32"); res = np.zeros_like(u)
    for e in range(2):
        x = pd.Series(np.where(m[:, e] > 0, u[:, e], np.nan)); res[:, e] = (x - x.rolling(15, center=True, min_periods=3).median()).fillna(0)
    rng = np.random.default_rng(seed); U, M, y, _ = G.generate_set(seed, n, sigma=(0, 0), drop=(0, 0), burst_p=0, blinks=(0, 0))
    for i in range(len(y)):
        s = rng.integers(0, len(u) - T + 1); r, mm = res[s:s + T], m[s:s + T]
        if rng.random() < .5: r, mm = r[::-1], mm[::-1]
        U[i] = (U[i] + r) * mm; M[i] = mm
    return U.astype("float32"), M, y, None


SIG = {"Signed u1, u2 (default)": lambda U, M: np.concatenate([U, M], -1),
       "Binocular index A": lambda U, M: S.net_input(U, M, "binocular"),
       "Unsigned |u1|, |u2|": lambda U, M: np.concatenate([np.abs(U), M], -1),
       "One eye only (u1)": lambda U, M: np.stack([U[..., 0], M[..., 0]], -1),
       "Image-coordinate sum (u1 - u2)": lambda U, M: np.stack([(U[..., 0] - U[..., 1]) * M[..., 0] * M[..., 1], M[..., 0] * M[..., 1]], -1)}


def feats1(x, m):                                                           # same 10 statistics for any set of signals
    X = np.where(m > 0, x, np.nan); out = []
    for j in range(X.shape[-1]):
        c = X[..., j]; th = np.array_split(c, 3, 1); t = np.arange(T)
        sl = [np.polyfit(t[~np.isnan(r)], r[~np.isnan(r)], 1)[0] if (~np.isnan(r)).sum() > 2 else 0 for r in c]
        out += [np.nanmean(c, 1), np.nanstd(c, 1), np.nanmin(c, 1), np.nanmax(c, 1)] + [np.nanmean(h, 1) for h in th] + [sl, np.nanmax(np.abs(np.diff(c, axis=1)), 1), np.nanpercentile(c, 90, 1) - np.nanpercentile(c, 10, 1)]
    return np.nan_to_num(np.stack(out, 1))
def rf_feats(name, U, M):
    X = SIG[name](U, M); c = X.shape[-1] // 2; return feats1(X[..., :c], X[..., c:])


def rule_feats(U, M, tau):                                                  # fraction of valid frames with |A - A0| > tau
    A = np.where(M[..., 0] * M[..., 1] > 0, U.sum(-1), np.nan); A = pd.DataFrame(A.T).rolling(9, center=True, min_periods=1).median().values.T
    v = ~np.isnan(A); return (np.abs(np.nan_to_num(A) - .04) > tau).sum(1) / np.maximum(v.sum(1), 1)
def fit_rule(U, M, y):
    best = (-1,)
    for tau in np.arange(.02, .16, .005):
        f = rule_feats(U, M, tau)
        for lo in (.02, .05, .1, .15, .2):
            for hi in (.7, .8, .9, .95, .98):
                s = f1_score(y, np.where(f < lo, 0, np.where(f > hi, 2, 1)), average="weighted")
                if s > best[0]: best = (s, tau, lo, hi)
    return best[1:]
def rule_pred(r, U, M): f = rule_feats(U, M, r[0]); return np.where(f < r[1], 0, np.where(f > r[2], 2, 1))

wf = lambda y, p: float(f1_score(y, p, average="weighted")); rec = lambda y, p: recall_score(y, p, average=None, labels=[0, 1, 2]).tolist()


def main():
    import warnings; warnings.filterwarnings("ignore")
    R = {}; d = np.load(os.path.join(ROOT, "data", "synthetic_v2", "synthetic_v2.npz")); U, M, y = d["u"], d["mask"], d["y"]; ix = np.arange(len(y))
    tr, tmp = train_test_split(ix, test_size=.3, stratify=y, random_state=42); va, te = train_test_split(tmp, test_size=.5, stratify=y[tmp], random_state=42)
    Up, Mp, yp, zp = phys_set(3000, 500)
    tests = {"Original (fresh)": G.generate_set(5000, 200)[:3], "Held-out parameters": param_set(6100, 200)[:3], "Physiological generator": phys_set(6200, 200)[:3], "Real noise and masks": realnoise_set(6300, 200)[:3]}
    from tensorflow.keras.models import load_model
    X = S.net_input(U, M); Xp = S.net_input(Up, Mp)
    nets = {"Original": [load_model(os.path.join(ROOT, "experiments", "v2", "results", "models", f"CNN-only_seed{s}.keras")) for s in S.SEEDS],
            "Physiological": [S.train(S.cnn_only, Xp[tr], yp[tr], Xp[va], yp[va], s)[0] for s in S.SEEDS],
            "Both": [S.train(S.cnn_only, np.concatenate([X[tr], Xp[tr]]), np.r_[y[tr], yp[tr]], np.concatenate([X[va], Xp[va]]), np.r_[y[va], yp[va]], s)[0] for s in S.SEEDS]}
    F, Fp = S.f_temporal(U, M), S.f_temporal(Up, Mp); mk = lambda A, b: [RandomForestClassifier(300, random_state=s, n_jobs=-1).fit(A, b) for s in S.SEEDS]
    rfs = {"Original": mk(F[tr], y[tr]), "Physiological": mk(Fp[tr], yp[tr]), "Both": mk(np.concatenate([F[tr], Fp[tr]]), np.r_[y[tr], yp[tr]])}
    rules = {"Original": fit_rule(U[tr], M[tr], y[tr]), "Physiological": fit_rule(Up[tr], Mp[tr], yp[tr])}; R["rules"] = {k: list(map(float, v)) for k, v in rules.items()}
    R["cross"] = {}
    for tn, (a, m, b) in tests.items():
        r = R["cross"][tn] = {}; ft = S.f_temporal(a, m); xi = S.net_input(a, m)
        for k in nets:
            P = [n.predict(xi, verbose=0).argmax(1) for n in nets[k]]; r[f"CNN | {k}"] = {"wf1": S.ms([wf(b, p) for p in P]), "recall": np.mean([rec(b, p) for p in P], 0).tolist()}
            P = [n.predict(ft) for n in rfs[k]]; r[f"RF | {k}"] = {"wf1": S.ms([wf(b, p) for p in P]), "recall": np.mean([rec(b, p) for p in P], 0).tolist()}
        for k in rules: r[f"Rule | {k}"] = {"wf1": [wf(b, rule_pred(rules[k], a, m)), 0]}
        print(tn, {k: round(v["wf1"][0], 3) for k, v in r.items()}, flush=True)
    # C detection by size
    R["size"] = {}
    H = phys_set(6400, 400)[0:3]; hs = H[2] == 0
    for lo, hi in [(5, 10), (10, 15), (15, 20), (20, 30), (30, 45), (45, 60)]:
        a, m, b, _ = phys_set(6500 + lo, 200, pd_range=(lo, hi)); r = R["size"][f"{lo}-{hi}"] = {}
        for k in nets:
            P = np.stack([n.predict(S.net_input(a, m), verbose=0).argmax(1) for n in nets[k]])
            r[k] = {"detected_int": S.ms((P[:, b == 1] > 0).mean(1)), "detected_const": S.ms((P[:, b == 2] > 0).mean(1))}
        print(lo, hi, {k: (round(v["detected_int"][0], 2), round(v["detected_const"][0], 2)) for k, v in r.items()}, flush=True)
    R["specificity_phys"] = {k: S.ms([(n.predict(S.net_input(H[0][hs], H[1][hs]), verbose=0).argmax(1) == 0).mean() for n in nets[k]]) for k in nets}; print(R["specificity_phys"], flush=True)
    # D signal ablation
    R["ablation"] = {}
    for dn, (a, m, b), in {"Original": (U, M, y), "Physiological": (Up, Mp, yp)}.items():
        r = R["ablation"][dn] = {}
        for nme, fn in SIG.items():
            Z = fn(a, m); P = []
            for s in S.SEEDS: P.append(S.train(S.cnn_only, Z[tr], b[tr], Z[va], b[va], s)[0].predict(Z[te], verbose=0).argmax(1))
            q = rf_feats(nme, a, m); Pr = [n.predict(q[te]) for n in mk(q[tr], b[tr])]
            r[nme] = {"CNN": S.ms([wf(b[te], p) for p in P]), "RF": S.ms([wf(b[te], p) for p in Pr]), "CNN_recall": np.mean([rec(b[te], p) for p in P], 0).tolist()}
            print(dn, nme, r[nme], flush=True)
        r["Threshold rule on A"] = {"rule": wf(b[te], rule_pred(rules[dn], a[te], m[te]))}; print(dn, r["Threshold rule on A"], flush=True)
    json.dump(R, open(os.path.join(HERE, "results", "generalization.json"), "w"), indent=2, default=float); print("DONE")

if __name__ == "__main__": main()
