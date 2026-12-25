"""Full-resolution versions of the 13 stock clips: both reflex detectors, unchanged settings, at three image widths
(native 1920-4096 px, 1920 px, 580 px). Frames are streamed, never all held in memory. Same columns as video_frames.csv.
DH_FULLRES_DIR: folder with <clip id>.mov/.mp4. Output: results/fullres/<group>_<clip>_<width>.csv.
Optional DH_SHEET_DIR: eye crops with the detected reflexes for visual checking (local only, never published).
Usage: python video_fullres.py <clip id> [...]   (clips are independent and can be run in parallel)"""
import os, sys, numpy as np, pandas as pd, cv2, mediapipe as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "..", "src"), HERE]
from dh_measure import measure_frame, IRIS
from dh_adaptive import measure_adaptive, geometry
DIR = os.environ["DH_FULLRES_DIR"]; OUT = os.path.join(HERE, "results", "fullres"); os.makedirs(OUT, exist_ok=True); SHEET = os.environ.get("DH_SHEET_DIR")
IDS = pd.read_csv(os.path.join(HERE, "..", "real_video", "dreamstime_video_ids.csv"), dtype=str).set_index("dreamstime_id").group
LID = {"eye1": (159, 145), "eye2": (386, 374)}; M3 = np.array([[0, 0, 0], [0, -330, -65], [-225, 170, -135], [225, 170, -135], [-150, -150, -125], [150, -150, -125]], float); I3 = [1, 152, 33, 263, 61, 291]


def row_of(im, L, i):
    a, b = measure_frame(im, L), measure_adaptive(im, L); h, w = im.shape[:2]; r = dict(frame=i, face=int(L is not None), w=w, h=h)
    for e in IRIS: r |= {f"{e}_{k}": v for k, v in dict(d=b[f"{e}_d"], fix_u=a[f"{e}_u"], fix_valid=a[f"{e}_valid"], peak=a[f"{e}_peak"], ad_u=b[f"{e}_u"], ad_valid=b[f"{e}_valid"], contrast=b[f"{e}_contrast"]).items()}
    if L:
        P = np.array([[p.x * w, p.y * h] for p in L.landmark]); _, rv, _ = cv2.solvePnP(M3 * [1, -1, -1], P[I3], np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1.]]), None)
        r["yaw"] = cv2.RQDecomp3x3(cv2.Rodrigues(rv)[0])[0][1]
        for e, (u, l) in LID.items(): r[f"{e}_open"] = np.linalg.norm(P[u] - P[l]) / b[f"{e}_d"]
    return r, b


def crop(im, L, b):
    o = []
    for e, (c, d, s) in zip(IRIS, geometry(im, L)):
        x0, y0 = int(c[0] - .75 * d), int(c[1] - .75 * d); n = int(1.5 * d); p = im[max(0, y0):y0 + n, max(0, x0):x0 + n]
        p = cv2.resize(p, (150, 150), interpolation=cv2.INTER_AREA)
        if b[f"{e}_valid"]: x = 75 - s * b[f"{e}_u"] * 100; cv2.line(p, (int(x), 0), (int(x), 22), (0, 255, 0), 1); cv2.line(p, (int(x), 128), (int(x), 150), (0, 255, 0), 1)
        o.append(p)
    return np.hstack(o)


for cid in sys.argv[1:]:
    path = [os.path.join(DIR, f) for f in os.listdir(DIR) if f.startswith(cid)][0]; cap = cv2.VideoCapture(path); fps = cap.get(5); n = int(cap.get(7)); W = int(cap.get(3))
    idx = np.round(np.arange(0, n / fps, 1 / 30) * fps).astype(int); idx = idx[idx < n]; widths = {"native": W, "1920": 1920, "580": 580}; widths = {k: v for k, v in widths.items() if k == "native" or v < W}
    fm = {k: mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True) for k in widths}; rows = {k: [] for k in widths}; crops = []; pick = set(np.linspace(0, len(idx) - 1, 10).astype(int)[1:9]); j, out = -1, 0
    while out < len(idx):
        if not cap.grab(): break
        j += 1; m = np.count_nonzero(idx[out:out + 4] == j)
        if not m: continue
        ok, im = cap.retrieve()
        if not ok: break
        for _ in range(m):
            for k, v in widths.items():
                q = im if k == "native" else cv2.resize(im, (v, round(im.shape[0] * v / W)), interpolation=cv2.INTER_AREA); f = min(1, 1920 / q.shape[1])
                z = q if f == 1 else cv2.resize(q, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)   # landmark input only; the networks reduce it further anyway
                r = fm[k].process(cv2.cvtColor(z, cv2.COLOR_BGR2RGB)); L = r.multi_face_landmarks[0] if r.multi_face_landmarks else None; ro, b = row_of(q, L, out); rows[k].append(dict(group=IDS[cid], clip=cid) | ro)
                if SHEET and k == "native" and out in pick: crops.append(crop(q, L, b) if L else np.zeros((150, 300, 3), np.uint8))
            out += 1
    for k in widths: pd.DataFrame(rows[k]).to_csv(os.path.join(OUT, f"{IDS[cid]}_{cid}_{k}.csv"), index=False, float_format="%.5f")
    if SHEET and crops: s = np.hstack(crops); cv2.putText(s, cid, (4, 16), 0, .5, (0, 255, 255), 1); cv2.imwrite(os.path.join(SHEET, f"{cid}.png"), s)
    print(cid, len(rows["native"]), {k: round(100 * np.mean([r["eye1_ad_valid"] * r["eye2_ad_valid"] for r in v]), 1) for k, v in rows.items()}, {k: round(100 * np.mean([r["eye1_fix_valid"] * r["eye2_fix_valid"] for r in v]), 1) for k, v in rows.items()}, flush=True)
