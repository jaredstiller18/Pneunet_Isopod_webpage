"""Orthographic painter's-algorithm renders of the dressed body (one global depth sort, so parts occlude correctly).
    python render_views.py <dressed.glb> <out_prefix>"""
import sys, numpy as np, trimesh
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
S = trimesh.load(sys.argv[1]); OUT = sys.argv[2]
NAMES = ["head", "pe1", "pe2", "pe3", "pe4", "pe5", "pe6", "pe7", "pl1", "pl2", "pl3", "pl4", "pl5", "pleotelson"]
YC = S.geometry["body"].bounds[:, 1].mean()
BODY, HW = np.array([.93, .88, .80]), np.array([.36, .39, .44])
def scheme_alt(k):
    if k == "body": return BODY
    if k.startswith("collar"): return HW
    return np.array([.86, .78, .63]) if NAMES.index(k) % 2 == 0 else np.array([.50, .49, .47])
def scheme_uniform(k):
    if k == "body": return BODY
    if k.startswith("collar"): return HW
    return np.array([.70, .68, .64])
def scheme_mono(k): return np.array([.74, .73, .71])
def render(ax, el, az, colour, cut=False, title=""):
    el, az = np.radians(el), np.radians(az)
    c = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])         # view direction (into the scene)
    r = np.cross(c, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, c)
    Lt = -c + 0.7 * u - 0.35 * r; Lt /= np.linalg.norm(Lt)
    polys, cols, depth = [], [], []
    for k, g in S.geometry.items():
        if cut and k in NAMES:                                           # remove the half of each shell facing the camera
            side = -1.0 if c[1] > 0 else 1.0
            g = g.slice_plane([0, YC, 0], [0, -side, 0], cap=True)
            if g is None or len(g.faces) == 0: continue
        tri = g.vertices[g.faces]; n = g.face_normals
        vis = (n @ c) < 0.05
        tri, n = tri[vis], n[vis]
        shade = 0.28 + 0.72 * np.clip(n @ Lt, 0, 1) + 0.12 * np.clip(-(n @ c), 0, 1) ** 8
        col = np.clip(colour(k)[None] * shade[:, None], 0, 1)
        polys.append(np.stack([tri @ r, tri @ u], -1)); cols.append(col); depth.append((tri @ c).mean(1))
    P = np.concatenate(polys); Cc = np.concatenate(cols); Dp = np.concatenate(depth); o = np.argsort(-Dp)
    ax.add_collection(PolyCollection(P[o], facecolors=Cc[o], edgecolors=Cc[o], linewidths=0.15, antialiased=False))
    lo, hi = P.reshape(-1, 2).min(0), P.reshape(-1, 2).max(0); pad = 0.04 * (hi - lo).max()
    ax.set_xlim(lo[0] - pad, hi[0] + pad); ax.set_ylim(lo[1] - pad, hi[1] + pad); ax.set_aspect("equal"); ax.axis("off")
    if title: ax.set_title(title, fontsize=13)
VIEWS = [(0, -90, "side"), (28, -50, "3/4 front-left"), (30, -130, "3/4 rear-left"), (68, -90, "from above")]
for name, colour, cut in [("alternating", scheme_alt, False), ("uniform", scheme_uniform, False), ("mono", scheme_mono, False),
                          ("cutaway", scheme_alt, True), ("cutaway_mono", scheme_mono, True)]:
    fig, axs = plt.subplots(2, 2, figsize=(22, 13))
    for ax, (el, az, t) in zip(axs.ravel(), VIEWS):
        render(ax, el, az, colour, cut, t)
    fig.suptitle({"alternating": "d004 dressed - plates in alternating tones", "uniform": "d004 dressed - plates one colour",
                  "mono": "d004 dressed - everything one colour", "cutaway": "cutaway: near half of every shell removed",
                  "cutaway_mono": "cutaway, one colour"}[name], fontsize=16)
    plt.tight_layout(); fig.savefig(f"{OUT}_{name}.png", dpi=80); plt.close(fig); print(name)
