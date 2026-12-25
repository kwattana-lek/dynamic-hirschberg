"""
Adaptive corneal-reflex detector (first revision).

The fixed-threshold detector in dh_measure.py accepts a reflex only if the smoothed grey maximum is >= 200, so it
misses reflexes that are clearly visible but dimmer. This detector uses LOCAL CONTRAST and binocular consistency:
  1. the grey patch around each iris centre is reduced to a canonical iris diameter of 36 px (never enlarged);
  2. slight Gaussian smoothing and a white top-hat keep only small bright spots;
  3. up to 5 local maxima within +-0.35 iris diameters are candidates, with their contrast in grey levels;
  4. a pair (one candidate per eye) is chosen by summed contrast, penalised by the difference in VERTICAL offset
     between the eyes: one light source gives reflexes at the same height in both eyes. The horizontal offsets are
     never compared, because their difference is the misalignment to be measured;
  5. an eye is valid if its contrast >= c_min, and the pair is valid if the vertical offsets agree within dv_max.
Displacement, sign convention and masks are those of dh_measure. Constants were chosen on Columbia Gaze subjects 1-14.
"""
import numpy as np, cv2
from dh_measure import IRIS

CANON, HALF, TOPHAT, N_CAND = 36.0, 0.35, 0.25, 5
C_MIN, DV_MAX, W_V = 30.0, 0.08, 400.0


def candidates(img, c, d):
    """Local maxima of the top-hat: array of (dx, dy, contrast); dx, dy = reflex minus iris centre in iris diameters."""
    if not np.isfinite(d) or d < 4: return np.zeros((0, 3))
    h, w = img.shape[:2]; r = 0.75 * d; x1, y1, x2, y2 = int(max(0, c[0] - r)), int(max(0, c[1] - r)), int(min(w, c[0] + r + 1)), int(min(h, c[1] + r + 1))
    p = img[y1:y2, x1:x2]
    if min(p.shape[:2]) < 5: return np.zeros((0, 3))
    f = min(1.0, CANON / d); g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if f < 1: g = cv2.resize(g, (max(5, round(g.shape[1] * f)), max(5, round(g.shape[0] * f))), interpolation=cv2.INTER_AREA)
    fx, fy = g.shape[1] / p.shape[1], g.shape[0] / p.shape[0]; dd = d * f; g = cv2.GaussianBlur(g, (0, 0), 0.6)
    ks = max(3, int(round(TOPHAT * dd)) | 1); th = g - cv2.morphologyEx(g, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))
    cx, cy = (c[0] - x1 + .5) * fx - .5, (c[1] - y1 + .5) * fy - .5; Y, X = np.mgrid[:g.shape[0], :g.shape[1]]
    ok = (np.abs(X - cx) <= HALF * dd) & (np.abs(Y - cy) <= HALF * dd) & (th >= cv2.dilate(th, np.ones((3, 3)))) & (th > 5); out = []
    for i in np.argsort(-th[ok])[:N_CAND]:
        y, x = Y[ok][i], X[ok][i]; ya, xa = max(0, y - 1), max(0, x - 1); q = th[ya:y + 2, xa:x + 2]; yy, xx = np.mgrid[ya:ya + q.shape[0], xa:xa + q.shape[1]]; s = q.sum()
        out.append(((float((xx * q).sum() / s) - cx) / dd, (float((yy * q).sum() / s) - cy) / dd, float(th[y, x])))
    return np.array(out).reshape(-1, 3)


def select_pair(a, b, c_min=C_MIN, dv_max=DV_MAX, w_v=W_V):
    """Indices of the chosen candidates (or None per eye)."""
    A, B = a[a[:, 2] >= c_min], b[b[:, 2] >= c_min]
    if len(A) and len(B):
        dv = np.abs(A[:, None, 1] - B[None, :, 1]); s = A[:, None, 2] + B[None, :, 2] - w_v * dv; s[dv > dv_max] = -np.inf
        if np.isfinite(s).any(): i, j = np.unravel_index(s.argmax(), s.shape); return A[i], B[j]
        return None, None
    return (A[0] if len(A) else None), (B[0] if len(B) else None)


def geometry(img, L):
    h, w = img.shape[:2]; P = np.array([[p.x * w, p.y * h] for p in L.landmark]); mid = (P[468, 0] + P[473, 0]) / 2
    return [(P[c], float(np.linalg.norm(P[a] - P[b])), np.sign(P[c][0] - mid) or 1.0) for c, a, b in IRIS.values()]


def measure_adaptive(img, face_landmarks, **kw):
    out = {}
    if face_landmarks is None:
        for e in IRIS: out.update({f"{e}_u": 0.0, f"{e}_valid": 0, f"{e}_d": np.nan, f"{e}_contrast": np.nan})
        return out
    G = geometry(img, face_landmarks); K = [candidates(img, c, d) for c, d, _ in G]; S = select_pair(*K, **kw)
    for e, (c, d, s), k, q in zip(IRIS, G, K, S):
        out.update({f"{e}_u": float(-s * q[0]) if q is not None else 0.0, f"{e}_valid": int(q is not None), f"{e}_d": d, f"{e}_contrast": float(k[:, 2].max()) if len(k) else 0.0})
    return out
