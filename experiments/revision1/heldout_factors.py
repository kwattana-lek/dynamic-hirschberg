"""One factor at a time outside the training range (all other parameters nominal). Saved CNN-only (5 seeds) and RF
trained on the original data; 3 test sets of 300 sequences per factor. Output: results/heldout_factors.json"""
import os, json, warnings, numpy as np
from concurrent.futures import ThreadPoolExecutor
import generalization as X
warnings.filterwarnings("ignore"); G, S, T = X.G, X.S, X.T
from tensorflow.keras.models import load_model
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
def slow(rng, amp):
    for _ in range(1000):
        env = np.zeros(T)
        for _ in range(int(rng.integers(1, 3))): env = np.maximum(env, G._trapezoid(rng.integers(-40, T - 9), rng.integers(31, 50), rng.integers(76, 130), rng.integers(31, 50)))
        if (env < .1).sum() >= 20 and (env > .5).sum() >= 20: return amp * env
def short(rng, amp):
    for _ in range(1000):
        env = np.zeros(T)
        for _ in range(int(rng.integers(1, 3))): env = np.maximum(env, G._trapezoid(rng.integers(-5, T - 9), rng.integers(2, 5), rng.integers(8, 15), rng.integers(2, 5)))
        if (env < .1).sum() >= 20 and (env > .5).sum() >= 10: return amp * env
C = {"Nominal": {}, "Larger deviations (0.21-0.35)": dict(amp_int=(.21, .30), amp_const=(.26, .35)), "Smaller deviations (0.04-0.08)": dict(amp_int=(.04, .08), amp_const=(.04, .08)),
     "Baseline offset 0.05-0.08": dict(kappa=(.05, .08)), "Noise SD 0.021-0.03": dict(sigma=(.021, .03)), "Gaze level up to 0.22, 3-5 shifts/5 s": dict(gaze=.22, n_gaze_shifts=(3, 5)),
     "Dropout 11-18%, more blinks and bursts": dict(drop=(.11, .18), burst_p=.5, blinks=(3, 5)), "Longer, slower episodes": slow, "Brief episodes (0.4-0.8 s)": short}
d = np.load(os.path.join(X.ROOT, "data", "synthetic_v2", "synthetic_v2.npz")); U, M, y = d["u"], d["mask"], d["y"]; tr, _ = train_test_split(np.arange(len(y)), test_size=.3, stratify=y, random_state=42)
nets = [load_model(os.path.join(X.ROOT, "experiments", "v2", "results", "models", f"CNN-only_seed{s}.keras")) for s in S.SEEDS]; F = S.f_temporal(U[tr], M[tr]); rf = [RandomForestClassifier(300, random_state=s, n_jobs=4).fit(F, y[tr]) for s in S.SEEDS]
R, o = {}, G._intermittent
for n, c in C.items():
    G._intermittent = c if callable(c) else o; sets = [G.generate_set(8000 + r, 100, **({} if callable(c) else c))[:3] for r in range(3)]
    P = [(b, m.predict(S.net_input(a, k), verbose=0).argmax(1)) for a, k, b in sets for m in nets]; Q = [(b, m.predict(f)) for a, k, b in sets for f in [S.f_temporal(a, k)] for m in rf]
    R[n] = {"CNN": S.ms([X.wf(b, p) for b, p in P]), "CNN_recall": np.mean([X.rec(b, p) for b, p in P], 0).tolist(), "RF": S.ms([X.wf(b, p) for b, p in Q]), "RF_recall": np.mean([X.rec(b, p) for b, p in Q], 0).tolist()}
    print(n, {k: np.round(v, 3).tolist() for k, v in R[n].items()}, flush=True)
json.dump(R, open(os.path.join(X.HERE, "results", "heldout_factors.json"), "w"), indent=2)
