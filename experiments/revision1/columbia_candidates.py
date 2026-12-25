"""Columbia Gaze (56 people; 5 head yaws x 3 vertical x 7 horizontal gaze angles, known). For every image and image
scale: fixed-threshold measurement and all adaptive reflex candidates. DH_COLUMBIA_DIR = dataset folder (research-use
licence, not redistributed). Output: results/columbia_candidates.json.gz (numbers only)."""
import os, sys, re, glob, json, gzip, numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "src")); FM = None; SCALES = [1.0, 0.5, 0.25, 0.125]
def work(f):
    global FM
    import cv2, mediapipe as mp
    from dh_measure import measure_frame; from dh_adaptive import candidates, geometry
    cv2.setNumThreads(1); FM = FM or mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)
    s, P, V, H = map(int, re.match(r"(\d+)_2m_(-?\d+)P_(-?\d+)V_(-?\d+)H", os.path.basename(f)).groups()); im0 = cv2.imread(f); out = []
    for sc in SCALES:
        im = im0 if sc == 1 else cv2.resize(im0, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA); r = FM.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        if not r.multi_face_landmarks: out.append(dict(subj=s, P=P, V=V, H=H, scale=sc, face=0)); continue
        L = r.multi_face_landmarks[0]; a = measure_frame(im, L); G = geometry(im, L)
        out.append(dict(subj=s, P=P, V=V, H=H, scale=sc, face=1, d=[round(g[1], 2) for g in G], s=[int(g[2]) for g in G], fix=[[round(a[f"{e}_u"], 5), a[f"{e}_valid"], a[f"{e}_peak"]] for e in ("eye1", "eye2")],
                        cand=[np.round(candidates(im, g[0], g[1]), 4).tolist() for g in G]))
    return out
if __name__ == "__main__":
    fs = sorted(glob.glob(os.path.join(os.environ["DH_COLUMBIA_DIR"], "*", "*.jpg")))
    with ProcessPoolExecutor(9) as ex: R = [x for r in ex.map(work, fs, chunksize=20) for x in r]
    json.dump(R, gzip.open(os.path.join(HERE, "results", "columbia_candidates.json.gz"), "wt")); print(len(R))
