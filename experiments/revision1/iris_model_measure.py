"""Iris-centre localisation on real people with known gaze angle: Columbia Gaze, 56 people, 5 head yaws, 3 x 7 gaze
directions, three image scales. Face Mesh with iris refinement (used by DH) vs the standalone MediaPipe Iris model.
Stored: iris centre along the eye-corner axis, measured from the corner midpoint, in iris diameters, temporal direction
positive (as u). An error of the iris centre enters u one to one. Output: results/iris_centre_raw.csv.gz"""
import os, sys, re, glob, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "src")); Z = None
COR = {"eye1": (33, 133), "eye2": (263, 362)}                             # outer, inner corner
def work(f):
    global Z
    import cv2, mediapipe as mp
    from dh_measure import IRIS
    cv2.setNumThreads(1)
    if Z is None:
        import tensorflow as tf
        it = tf.lite.Interpreter(os.path.join(os.path.dirname(mp.__file__), "modules/iris_landmark/iris_landmark.tflite"), num_threads=1); it.allocate_tensors()
        Z = (mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True), it)
    fm, it = Z; s, P, V, H = map(int, re.match(r"(\d+)_2m_(-?\d+)P_(-?\d+)V_(-?\d+)H", os.path.basename(f)).groups()); im0 = cv2.imread(f, cv2.IMREAD_REDUCED_COLOR_2); rows = []
    for sc in (1, .5, .25):
        im = im0 if sc == 1 else cv2.resize(im0, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA); h, w = im.shape[:2]
        r = fm.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); row = dict(subj=s, P=P, V=V, H=H, scale=sc / 2)
        if not r.multi_face_landmarks: rows.append(row); continue
        Q = np.array([[p.x * w, p.y * h] for p in r.multi_face_landmarks[0].landmark])
        for e, (o, n) in COR.items():
            c = (Q[o] + Q[n]) / 2; ax = (Q[o] - Q[n]) / np.linalg.norm(Q[o] - Q[n]); S = 2.3 * np.linalg.norm(Q[o] - Q[n]); k = 64 / S
            t = cv2.warpAffine(im, np.array([[k, 0, 32 - k * c[0]], [0, k, 32 - k * c[1]]]), (64, 64), flags=cv2.INTER_LINEAR) if k > .5 else cv2.resize(cv2.warpAffine(im, np.array([[4 * k, 0, 128 - 4 * k * c[0]], [0, 4 * k, 128 - 4 * k * c[1]]]), (256, 256)), (64, 64), interpolation=cv2.INTER_AREA)
            fl = e == "eye2"; t = t[:, ::-1] if fl else t
            it.set_tensor(it.get_input_details()[0]["index"], (cv2.cvtColor(t.copy(), cv2.COLOR_BGR2RGB)[None] / 255.).astype(np.float32)); it.invoke()
            I = min([it.get_tensor(d["index"]).reshape(-1, 3)[:, :2] for d in it.get_output_details()], key=len).copy()
            if fl: I[:, 0] = 64 - I[:, 0]
            I = (I - 32) / k + c; cc, a, b = IRIS[e]; d = np.linalg.norm(Q[a] - Q[b])
            row |= {f"{e}_mesh_x": (Q[cc] - c) @ ax / d, f"{e}_mesh_d": d, f"{e}_iris_x": (I[0] - c) @ ax / np.ptp(I[:, 0]), f"{e}_iris_d": np.ptp(I[:, 0])}
        rows.append(row)
    return rows
if __name__ == "__main__":
    fs = sorted(glob.glob(os.path.join(os.environ["DH_COLUMBIA_DIR"], "*", "*.jpg")))
    with ProcessPoolExecutor(8) as ex: pd.DataFrame([x for r in ex.map(work, fs, chunksize=20) for x in r]).to_csv(os.path.join(HERE, "results", "iris_centre_raw.csv.gz"), index=False, float_format="%.5f")
