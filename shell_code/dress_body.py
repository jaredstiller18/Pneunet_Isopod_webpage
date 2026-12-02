"""Put the collars, brackets and plates on the real body (d004_outside.stl) in its cast, flat rest pose.
    python dress_body.py <body.stl> <carriers.json> <plates_dir> <out_dir>
Body frame: x along the body (head toward +x), y across, z up. Collars sit on the base top over their carrier cells;
plates are placed with the flat pose from the plate build, fitted so every clip lands on its bracket pin."""
import csv, json, sys, os
import numpy as np, trimesh
BODY, CARR, PD, OUT = sys.argv[1:5]; os.makedirs(OUT, exist_ok=True)
body = trimesh.load(BODY); C = json.load(open(CARR)); rep = json.load(open(f"{PD}/report.json"))
FIT_ONLY = "--fit-only" in sys.argv
cc = {} if FIT_ONLY else {r["plate"]: r for r in csv.DictReader(open(f"{PD}/collars.csv"))}
NAMES = ["head", "pe1", "pe2", "pe3", "pe4", "pe5", "pe6", "pe7", "pl1", "pl2", "pl3", "pl4", "pl5", "pleotelson"]
yc, zb = C["width"] / 2, C["base_top"]
def collar_to_body(n):                                                  # collar frame: X across, Y toward head, z up
    M = np.eye(4); M[:3, :3] = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]        # (X, Y, z) -> (y, x, z): a swap, so flip X too
    M[:3, 0] = [0, -1, 0]; M[:3, 3] = [C["carriers"][n]["centre"], yc, zb]; return M
parts = {"body": body}; pins_body = {}
for n in NAMES[:-1]:
    ci = rep["plates"][n]["clip"]; dy = ci.get("riser_shift_toward_head", 0.0)
    if FIT_ONLY:                                                         # nominal pin targets: carrier centre, plate height over the paper
        pins_body[n] = np.array([C["carriers"][n]["centre"] + dy, zb + rep["plate_height"][n] - ci["axis_below_crest_underside"] - 1.1]); continue
    g = trimesh.load(f"{PD}/assembled/collar_{n}_assembled.stl"); g.apply_transform(collar_to_body(n)); parts[f"collar_{n}"] = g
    pins_body[n] = np.array([C["carriers"][n]["centre"] + float(cc[n].get("riser_offset_toward_head", dy) or dy), zb + float(cc[n]["pin_axis_above_collar_base"])])
if not FIT_ONLY and os.path.exists(f"{PD}/assembled/pleotelson_clamp_assembled.stl"):
    g = trimesh.load(f"{PD}/assembled/pleotelson_clamp_assembled.stl"); M = np.eye(4); M[:3, 0] = [0, -1, 0]; M[:3, 1] = [1, 0, 0]
    M[:3, 3] = [6.0, yc, zb]; g.apply_transform(M); parts["collar_pleotelson"] = g
# model pins (flat pose), in the model's (Y, Z) plane
P0 = {n: np.array(rep["flat_pose"][n]) for n in NAMES}
def model_pin(n):
    ci = rep["plates"][n]["clip"]; p = np.array([0, ci["r_axis"] * np.cos(ci["phr"]), ci["r_axis"] * np.sin(ci["phr"]), 1.0])
    return (P0[n] @ p)[1:3]
src = np.array([model_pin(n) for n in NAMES[:-1]]); dst = np.array([pins_body[n] for n in NAMES[:-1]])
ms, md = src.mean(0), dst.mean(0); U, S, Vt = np.linalg.svd((src - ms).T @ (dst - md))
best = None
for sg in (1, -1):                                                       # allow the mirror: the model's ring runs the other way round
    R2 = Vt.T @ np.diag([1, sg]) @ U.T; res = np.linalg.norm((src - ms) @ R2.T + md - dst, axis=1)
    if best is None or res.mean() < best[1].mean(): best = (R2, res)
R2, res = best
F = np.eye(4); F[:3, :3] = [[0, R2[0, 0], R2[0, 1]], [1, 0, 0], [0, R2[1, 0], R2[1, 1]]]
if np.linalg.det(F[:3, :3]) < 0: F[1, 0] = -1                            # keep it a proper rotation (plates are symmetric across x)
t = md - R2 @ ms; F[:3, 3] = [t[0], yc, t[1]]
fit_pins = {n: (src[i] - ms) @ R2.T + md for i, n in enumerate(NAMES[:-1])}
over = {n: dict(pin_axis_above_collar_base=round(float(fit_pins[n][1] - zb), 3), riser_shift_toward_head=round(float(fit_pins[n][0] - C["carriers"][n]["centre"]), 3)) for n in NAMES[:-1]}
pci = rep["plates"]["pleotelson"].get("clip")
if pci:                                                                  # pleotelson pins on the tail-block clamp
    over["pleotelson"] = []
    for st in pci["stations"]:
        q = (P0["pleotelson"] @ np.array([0, st["r_axis"] * np.cos(st["phr"]), st["r_axis"] * np.sin(st["phr"]), 1.0]))[1:3]
        bq = (q - ms) @ R2.T + md
        over["pleotelson"].append(dict(x=round(float(bq[0]), 3), pin_axis_above_collar_base=round(float(bq[1] - zb), 3), group=st["group"],
                                       riser_in=st["riser_in"], pin_tip=st["pin_tip"]))
json.dump(over, open(f"{OUT}/pin_overrides.json", "w"), indent=1)
if "--fit-only" in sys.argv:
    print(json.dumps(dict(residual_mm={n: round(float(r), 3) for n, r in zip(NAMES[:-1], res)}, overrides=over), indent=1)); sys.exit()
place = {}
for n in NAMES:
    g = trimesh.load(f"{PD}/{n}.stl"); g.apply_transform(F @ P0[n])
    parts[n] = g; place[n] = g
def iv(a, b):
    try: return float(trimesh.boolean.intersection([a, b], engine="manifold").volume)
    except Exception: return float("nan")
def rot_about_pin(g, n, ang):
    px, pz = pins_body[n]; M = trimesh.transformations.rotation_matrix(ang, [0, 1, 0], point=[px, yc, pz]); h = g.copy(); h.apply_transform(M); return h
TILT = {}
# the pleotelson is rigid on the tail block: put its front under pl5's lip at the same relative turn as the model
def iv(a, b):
    try: return float(trimesh.boolean.intersection([a, b], engine="manifold").volume)
    except Exception: return float("nan")
pin_err = {}
for n in NAMES[:-1]:                                                     # where each clip ends up vs its bracket pin
    ci = rep["plates"][n]["clip"]; mp = (F @ P0[n] @ np.array([0, ci["r_axis"] * np.cos(ci["phr"]), ci["r_axis"] * np.sin(ci["phr"]), 1.0]))[[0, 2]]
    pin_err[n] = round(float(np.linalg.norm(mp - pins_body[n])), 3)
checks = {"clip_to_pin_error_mm": pin_err,
          "plate_vs_body_mm3": {n: round(iv(place[n], body), 3) for n in NAMES},
          "plate_vs_neighbour_mm3": {f"{a}|{b}": round(iv(place[a], place[b]), 3) for a, b in zip(NAMES[:-1], NAMES[1:])},
          "collar_bracket_vs_body_mm3": {k[7:]: round(iv(g, body), 3) for k, g in parts.items() if k.startswith("collar_")},
          "plate_vs_other_collars_mm3": {}}
for n in NAMES:
    for k, g in parts.items():
        if not k.startswith("collar_"): continue
        v = iv(place[n], g)
        if v > 0.01: checks["plate_vs_other_collars_mm3"][f"{n}~{k}"] = round(v, 3)
gap = {}
for n in NAMES[:-1]:                                                     # clearance from each plate's underside to the cells at rest
    pts = place[n].vertices; sel = (np.abs(pts[:, 1] - yc) < 11.0)
    q = pts[sel]; hits = body.ray.intersects_location(np.c_[q[:, 0], q[:, 1], q[:, 2] - 0.01], np.tile([0, 0, -1.0], (len(q), 1)), multiple_hits=False)[0]
    if len(hits): gap[n] = round(float(np.min(q[:, 2][:len(hits)] - hits[:, 2])) if len(hits) == len(q) else float("nan"), 2)
print(json.dumps(checks, indent=1))
scene = trimesh.Scene()
cols = {"body": [235, 215, 190, 255]}
for k, g in parts.items():
    g = g.copy(); c = cols.get(k, [120, 135, 150, 255] if k.startswith("collar") else ([150, 150, 145, 255] if k in ("head", "pleotelson") else ([215, 140, 60, 255] if k.startswith("pe") else [60, 130, 210, 255])))
    g.visual.face_colors = c; scene.add_geometry(g, node_name=k, geom_name=k)
scene.export(f"{OUT}/d004_dressed.glb"); scene.export(f"{OUT}/d004_dressed.3mf")
trimesh.util.concatenate(list(parts.values())).export(f"{OUT}/d004_dressed.stl")
json.dump(dict(checks=checks), open(f"{OUT}/dress_report.json", "w"), indent=1)
