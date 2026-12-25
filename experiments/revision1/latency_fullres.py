"""Per-frame time (median, ms) at native resolution and 1920 px on one 4K clip. Output: results/latency_fullres.json"""
import os, sys, json, time, numpy as np, cv2, mediapipe as mp
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "..", "src"))
from dh_measure import measure_frame
from dh_adaptive import measure_adaptive
c = cv2.VideoCapture(os.path.join(os.environ["DH_FULLRES_DIR"], "252652595.mp4")); F = [c.read()[1] for _ in range(60)]; out = {}
for w in (3840, 1920):
    fm = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True); t = {"landmarks": [], "fixed": [], "adaptive": []}
    for f in F:
        q = f if w == 3840 else cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_AREA); a = time.perf_counter(); r = fm.process(cv2.cvtColor(q, cv2.COLOR_BGR2RGB)).multi_face_landmarks; b = time.perf_counter()
        if not r: continue
        measure_frame(q, r[0]); d = time.perf_counter(); measure_adaptive(q, r[0]); e = time.perf_counter(); [t[k].append(1000 * v) for k, v in zip(t, (b - a, d - b, e - d))]
    out[w] = {k: round(float(np.median(v)), 2) for k, v in t.items()}
json.dump(out, open(os.path.join(H, "results", "latency_fullres.json"), "w")); print(out)
