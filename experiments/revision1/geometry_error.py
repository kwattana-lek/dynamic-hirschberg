"""Error budget of the uncalibrated index A = u1 + u2 in degrees and prism dioptres, from a 3-D two-eye model.
Eye: corneal centre of curvature C, entrance pupil at distance K from C along the optical axis; K = 1/(HR per rad).
Visual axis rotated from the optical axis by angle kappa. Reflex: virtual image at C + (R/2) * unit(light direction).
Perspective pinhole camera. True deviation = rotation of eye 1 away from the common fixation target.
Published values: HR 12.9+-1.36 deg/mm; kappa 3.9+-2.7 deg, r = 0.90 (Schaeffel 2002); iris 11.4+-0.6 mm; R = 7.8 mm; PD 62 mm."""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); HR, IR, R, IPD = 12.9, 11.4, 7.8, 62.0; UNIT = HR * IR   # deg per iris diameter
rot = lambda a: np.array([np.sin(a), 0, -np.cos(a)])                       # a > 0: toward +x; camera at origin side (-z direction from the face)
def A(dev=0., D=500., yaw=0., light=(0., 0.), target=None, kappa=(3.9, 3.9), hr=(HR, HR), iris=IR, gaze=None, foreshorten=False):
    """dev deg exo(+) of eye 1. Eye positions rotate with head yaw. target: 3-D point fixated (default camera). returns A in iris diameters"""
    y = np.radians(yaw); cam = np.zeros(3); tgt = cam if target is None else np.array(target, float); L = np.array([light[0], 0, light[1]], float); u = []
    for e, sd in enumerate((-1, 1)):
        C = np.array([sd * IPD / 2 * np.cos(y), 0, D + sd * IPD / 2 * np.sin(y)]); v = tgt - C; va = np.arctan2(v[0], -v[2])
        oa = va + np.radians(sd * kappa[e]) + (np.radians(sd * dev) if e == 0 else 0)   # pupil axis lies temporal of the visual axis
        K = np.degrees(1) / hr[e]; p = C + K * rot(oa); l = L - C; g = C + R / 2 * l / np.linalg.norm(l)
        x = lambda q: q[0] / q[2]; d = iris / C[2]
        if foreshorten: d *= np.cos(oa - np.arctan2(-C[0], C[2]))
        u.append(sd * (x(p) - x(g)) / d)
    return sum(u)
deg = lambda a: a * UNIT; pd = lambda a: 100 * np.tan(np.radians(deg(a))); out = {"deg_per_iris_diameter": UNIT}
b = A()
rows = {}
def add(n, f): rows[n] = {"bias_deg_dev0": deg(f(0) - b), "bias_deg_dev20PD": deg(f(np.degrees(np.arctan(.2))) - A(np.degrees(np.arctan(.2))))}
for yw in (10, 20, 30): add(f"head yaw {yw}, fixating camera, 50 cm", lambda d, yw=yw: A(d, yaw=yw)); add(f"head yaw {yw}, foreshortened iris", lambda d, yw=yw: A(d, yaw=yw, foreshorten=True) - A(d, foreshorten=True) + A(d))
for D in (300, 1000): add(f"distance {D/10:.0f} cm, fixating camera", lambda d, D=D: A(d, D=D))
for o in (10, 50, 100): add(f"light {o} mm beside camera, 50 cm", lambda d, o=o: A(d, light=(o, 0)))
for x in (100, 200): add(f"target {x} mm beside camera (gaze {np.degrees(np.arctan(x/500)):.0f} deg)", lambda d, x=x: A(d, target=(x, 0, 0)))
for z in (1000, 6000): add(f"distant target {z/1000:.0f} m behind camera", lambda d, z=z: A(d, target=(0, 0, -z)))
add("foreshortened iris (no correction)", lambda d: A(d, foreshorten=True))
for k, v in rows.items(): v |= {a.replace("deg", "pd", 1): 100 * np.tan(np.radians(v[a])) for a in list(v)}
out["systematic"] = rows
rng = np.random.default_rng(0); n = 20000
def sample(dev, kap=True, hrv=True, irv=True):
    k = rng.multivariate_normal([3.9, 3.9], 2.7 ** 2 * np.array([[1, .9], [.9, 1]])) if kap else (3.9, 3.9)
    h = np.clip(rng.normal(HR, 1.36), 9, 17) if hrv else HR; i = rng.normal(IR, .6) if irv else IR
    return deg(A(dev, kappa=k, hr=(h, h), iris=i) - b), deg(A(dev, kappa=k, hr=(h, h), iris=i) - A(0, kappa=k, hr=(h, h), iris=i))
mc = {}
for p in (0, 10, 20, 40):
    t = np.degrees(np.arctan(p / 100))
    for nme, kw in {"all": {}, "kappa only": dict(hrv=False, irv=False), "HR and iris only": dict(kap=False)}.items():
        s = np.array([sample(t, **kw) for _ in range(n // 4)]); E = s - t
        mc[f"{p}PD | {nme}"] = {"absolute_sd_deg": float(E[:, 0].std()), "absolute_sd_pd": float(100 * np.tan(np.radians(E[:, 0].std()))), "change_sd_deg": float(E[:, 1].std()), "change_sd_pd": float(100 * np.tan(np.radians(E[:, 1].std()))), "absolute_bias_deg": float(E[:, 0].mean()), "change_bias_deg": float(E[:, 1].mean())}
out["between_person"] = mc; out["amplitude_equivalents_pd"] = {str(a): float(pd(a)) for a in (.04, .08, .2, .25)}
json.dump(out, open(os.path.join(HERE, "results", "geometry_error.json"), "w"), indent=2)
for k, v in rows.items(): print(f"{k:48s}", {a: round(b, 2) for a, b in v.items()})
for k, v in mc.items(): print(f"{k:28s}", {a: round(b, 2) for a, b in v.items()})
print(out["deg_per_iris_diameter"], out["amplitude_equivalents_pd"])
