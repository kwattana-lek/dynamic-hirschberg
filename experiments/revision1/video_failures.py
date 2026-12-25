"""Failure analysis of the 13 stock clips: per 30-fps frame, both detectors plus possible causes of failure
(iris size, head yaw/pitch from the landmarks, eye opening, sharpness, brightness). Adaptive contrast is stored.
DH_VIDEO_DIR as in experiments/v2. Output: results/video_frames.csv; contact sheet of eye crops to DH_SHEET (local only)."""
import os, sys, numpy as np, pandas as pd, cv2, mediapipe as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "..", "src"), os.path.join(HERE, "..", "v2")]
from dh_measure import measure_frame, IRIS
from dh_adaptive import measure_adaptive
from measure_videos import read_resampled, VID
LID = {"eye1": (159, 145, 33, 133), "eye2": (386, 374, 263, 362)}; rows, sheet = [], []
M3 = np.array([[0, 0, 0], [0, -330, -65], [-225, 170, -135], [225, 170, -135], [-150, -150, -125], [150, -150, -125]], float); I3 = [1, 152, 33, 263, 61, 291]
for g in ("Normal", "Strabismus"):
    for f in sorted(os.listdir(os.path.join(VID, g))):
        if not f.endswith(".mp4"): continue
        fr, _, _ = read_resampled(os.path.join(VID, g, f)); crops = []
        with mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True) as fm:
            for i, im in enumerate(fr):
                r = fm.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); L = r.multi_face_landmarks[0] if r.multi_face_landmarks else None
                a, b = measure_frame(im, L), measure_adaptive(im, L); h, w = im.shape[:2]
                row = dict(group=g, clip=f[:-4], frame=i, face=int(L is not None), w=w, h=h)
                for e in IRIS: row |= {f"{e}_{k}": v for k, v in dict(d=b[f"{e}_d"], fix_u=a[f"{e}_u"], fix_valid=a[f"{e}_valid"], peak=a[f"{e}_peak"], ad_u=b[f"{e}_u"], ad_valid=b[f"{e}_valid"], contrast=b[f"{e}_contrast"]).items()}
                if L:
                    P = np.array([[p.x * w, p.y * h] for p in L.landmark]); ok, rv, tv = cv2.solvePnP(M3 * [1, -1, -1], P[I3], np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1.]]), None)
                    ang = cv2.RQDecomp3x3(cv2.Rodrigues(rv)[0])[0]; row |= dict(yaw=ang[1], pitch=ang[0], roll=ang[2])
                    for e, (u, l, o, n) in LID.items():
                        row[f"{e}_open"] = np.linalg.norm(P[u] - P[l]) / b[f"{e}_d"]; c = P[IRIS[e][0]]; d = b[f"{e}_d"]
                        x0, x1, y0, y1 = [int(round(v)) for v in (c[0] - d, c[0] + d, c[1] - d, c[1] + d)]; roi = im[max(0, y0):y1, max(0, x0):x1]
                        if roi.size: G = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY); row[f"{e}_sharp"] = cv2.Laplacian(G, cv2.CV_64F).var(); row[f"{e}_mean"] = G.mean()
                        if i in (len(fr) // 5, len(fr) // 2, 4 * len(fr) // 5) and roi.size: crops.append(cv2.resize(roi, (150, 150), interpolation=cv2.INTER_CUBIC))
                rows.append(row)
        crops += [np.zeros((150, 150, 3), np.uint8)] * (6 - len(crops)); s = np.hstack(crops[:6]); cv2.putText(s, f"{g[0]} {f[:-4]}", (4, 14), 0, .45, (0, 255, 255), 1); sheet.append(s); print(g, f, len(fr), flush=True)
pd.DataFrame(rows).to_csv(os.path.join(HERE, "results", "video_frames.csv"), index=False, float_format="%.5f")
if os.environ.get("DH_SHEET"): cv2.imwrite(os.environ["DH_SHEET"], np.vstack(sheet))
