"""Fourteen isopod plates (v2): stop-rule spec + overlapping, sliding joints + Bathynomus-style detail.

Spec held exactly (from plate_specs.csv):
  * transverse profile revolved about the roll axis, nominal underside crest at R = 65.1 mm, thickness T outward
  * front edge to rear edge at the crest = plate_full_mm; head flange 13.4 mm down the front face
  * nothing of any plate comes inside the nominal underside (pockets only go OUTWARD)
Joints (new):
  * each joint is modelled as a rotation of the rear plate b about the hinge line J (the paper, 30 mm under the crest,
    on the seam plane). At full curl the plates meet edge to edge (the spec); uncurling turns b about J until its front
    edge has slid S = rod_from_rear(a) - 2 mm under the plate ahead (the stop rule).
  * the plate ahead (a) gets a raised rear lip: its shell is pushed OUTWARD over a pocket exactly as deep as the
    envelope of b's top surface over that whole sweep, plus clearance C. Built tail first, so a pocket clears the
    real (lipped, ornamented) plate under it. The step this makes is the thickened posterior margin of the animal.
  * posterolateral corners sweep back over the next plate (the tergite "tips"); the lip pocket runs under them too.
Ornament: outward relief / shallow grooves on the exposed part only (never on the front zone that slides under the
plate ahead, never in the lip's step), faded before the flank feet.

Frame: origin at the ring centre, X across the body (roll axis), plate middle on +Y, front edge toward +Z.
    python make_plates_v2.py [--profile plate_profile_60mm.csv] [--T 2.0] [--C 0.4] [--res 0.35] [--out stl_v2] [--check]
"""
import csv, json, os, sys
import numpy as np, trimesh
from shapely.geometry import Polygon as SPoly
from scipy.ndimage import maximum_filter1d, uniform_filter1d

args = sys.argv[1:]
opt = lambda k, d: type(d)(args[args.index(k) + 1]) if k in args else d
T, C, RES, OUT, PROFILE = opt("--T", 2.0), opt("--C", 0.4), opt("--res", 0.35), opt("--out", "stl_v2"), opt("--profile", "")
CHECK = "--check" in args
BAR, FIT = opt("--bar", 3.2), opt("--fit", 0.2)                      # rod (bar) diameter; clip bore = BAR + FIT
CLIP_W, CLIP_WALL, CLIP_GAP = 3.2, 1.3, opt("--clip-gap", 2.9)
# collar risers (collars_and_rods.csv: cells 22.27 mm wide inside the collar): riser inner face clears the cell wall plus
# its 2 mm side bulge at 30 psi by 0.5 mm; the pin runs outward from the riser through the clip
RISER_IN, RISER_T, RISER_L = opt("--riser-in", 22.27 / 2 + 2.0 + 0.5), opt("--riser-t", 2.4), 4.0
RISER_OUT = RISER_IN + RISER_T
CLIP_X = opt("--clip-x", RISER_OUT + 0.3 + CLIP_W / 2)
PIN_TIP = CLIP_X + CLIP_W / 2 + 0.6
# Staggered clips: neighbouring plates hang their clips at different widths, so a plate's clip web (which reaches
# forward under its own front) never sits under the clip of the plate ahead when the body is flat.
STAGGER = "--no-stagger" not in args
PLEO_ST = [(float(v.split(":")[0]), (v.split(":") + ["B"])[1]) for v in opt("--pleo-stations", "").split(",") if v]   # "s:group,..."   # pleotelson clip stations (from its front), for mounting on the tail block
RISER_IN_B = opt("--riser-in-b", PIN_TIP + 0.36)
def geo(n, grp=None):
    odd = (grp == "B") if grp else (STAGGER and n in ("pe1", "pe3", "pe5", "pe7", "pl2", "pl4", "pleotelson"))
    ri_ = RISER_IN_B if odd else RISER_IN; ro_ = ri_ + RISER_T; cx_ = ro_ + 0.3 + CLIP_W / 2
    return dict(riser_in=ri_, riser_out=ro_, clip_x=cx_, pin_tip=cx_ + CLIP_W / 2 + 0.6, group="B" if odd else "A")
R, H_PLATE, FLANGE, STOP_GAP, TIP = 65.1, 30.0, 13.4, 2.0, 2.6
SLOPE = opt("--slope", 0.85)   # lip step: < 1 keeps its underside self-supporting (<= 45 deg) when printed standing on the front face
RJ = R - H_PLATE                                                         # hinge line radius (the paper), default
CARRIERS = opt("--carriers", "")                                         # body file: per-joint carrier spacing on the paper

NAMES = ["head", "pe1", "pe2", "pe3", "pe4", "pe5", "pe6", "pe7", "pl1", "pl2", "pl3", "pl4", "pl5", "pleotelson"]
L = dict(zip(NAMES, [31.8, 29.7, 25.6, 18.0, 16.9, 19.9, 23.5, 25.0, 21.1, 16.2, 17.1, 26.1, 30.9, 90.4]))
ROD_F = dict(zip(NAMES[:-1], [15.9, 15.0, 14.6, 8.2, 6.2, 7.8, 10.1, 12.5, 10.8, 7.1, 5.0, 10.1, 16.9]))
ROD_R = {n: L[n] - ROD_F[n] for n in ROD_F}
TARGET = [20, 27, 19, 10, 13, 14, 20, 21, 15, 11, 9, 25, 28]          # joint targets at 30 psi (proposal Table 1), for the report

# ---------------- transverse profile ----------------
if PROFILE and os.path.exists(PROFILE):
    rows = [r for r in csv.reader(l for l in open(PROFILE) if not l.startswith("#")) if r][1:]
    px, py = np.array([[float(a), float(b)] for a, b in rows]).T; PROFILE_SRC = PROFILE
else:
    A = np.array([[x ** 2, x ** 4, x ** 6] for x in (15.0, 25.0, 30.0)]); cf = np.linalg.solve(A, [4.4, 13.9, 21.68])
    px = np.linspace(-30, 30, 2001); py = -(cf[0] * px ** 2 + cf[1] * px ** 4 + cf[2] * px ** 6)
    PROFILE_SRC = "reconstructed (x^2,x^4,x^6 through 4.4@15, 13.9@25, 21.68@30)"
sp = np.r_[0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]
NU = int(np.ceil(sp[-1] / RES)) | 1
uu = np.linspace(0, sp[-1], NU); X = np.interp(uu, sp, px); Y = np.interp(uu, sp, py)
dX, dY = np.gradient(X), np.gradient(Y); nl = np.hypot(dX, dY); NX, NY = -dY / nl, dX / nl
if NY[NU // 2] < 0: NX, NY = -NX, -NY
RIN = R + Y

def ss(e0, e1, v):
    t = np.clip((v - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)
def ridge(d, w, h): return h * np.cos(np.clip(d / w, 0, 1) * np.pi / 2) ** 2
def dist_to(xg, sg, cx, cs):
    d = np.full(xg.shape, np.inf)
    for i in range(len(cx) - 1):
        ax, as_, vx, vs = cx[i], cs[i], cx[i + 1] - cx[i], cs[i + 1] - cs[i]
        t = np.clip(((xg - ax) * vx + (sg - as_) * vs) / (vx * vx + vs * vs + 1e-12), 0, 1)
        d = np.minimum(d, np.hypot(xg - ax - t * vx, sg - as_ - t * vs))
    return d

# ---------------- joint kinematics ----------------
def rest_angle(S):
    """turn of b about J that carries b's front edge (crest underside) S mm along a's underside past the seam"""
    lo, hi = 0.0, 1.2
    for _ in range(60):
        th = (lo + hi) / 2; z, y = H_PLATE * np.sin(th), RJ + H_PLATE * np.cos(th)
        lo, hi = (th, hi) if R * np.arctan2(z, y) < S else (lo, th)
    return (lo + hi) / 2
# The body is cast straight, so uncurled means FLAT: the carriers (rods) back on a straight line. Each joint then opens
# by the angle between its two rods on the ring, plus a margin. (Pleotelson: rigid on the block, no rod; use its target.)
# Per-joint hinge radius. The paper is inextensible, so at full curl the arc between two carriers (their spacing on the
# flat body) subtends the same angle as the rods on the 65.1 mm ring: r_paper = R * spacing / (rod arc). With a real
# body this replaces the nominal 30 mm plate height; plate height over the paper = R - r_paper.
RJB = {NAMES[k + 1]: RJ for k in range(13)}
if CARRIERS:
    _sp = json.load(open(CARRIERS))["spacing"]
    for k in range(12):
        a, b = NAMES[k], NAMES[k + 1]; RJB[b] = R * _sp[b] / (ROD_R[a] + ROD_F[b])
    RJB["pleotelson"] = float(np.median([RJB[NAMES[k + 1]] for k in range(12)]))
PLATE_H = {n: R - np.mean([RJB[m] for m in ([n] if n in RJB else []) + ([NAMES[NAMES.index(n) + 1]] if NAMES.index(n) < 13 else [])]) for n in NAMES}
FLAT_MARGIN = np.radians(opt("--flat-margin", 1.5))
def slide_of(th, b):
    rj = RJB[b]; hh = R - rj; z, y = hh * np.sin(th), rj + hh * np.cos(th); return R * np.arctan2(z, y)
THETA = {}
for k in range(13):
    a, b = NAMES[k], NAMES[k + 1]
    THETA[b] = ((ROD_R[a] + ROD_F[b]) / R if b in ROD_F else np.radians(TARGET[k])) + FLAT_MARGIN
SLIDE = {b: slide_of(th, b) for b, th in THETA.items()}

FINS = [(0.0, 7.6, 6.0), (15.4, 7.4, 5.0), (-15.4, 7.4, 5.0)]          # telson + one pair of uropods: three big rounded fins
def tips(n, x):                                                          # rear-edge extension per column
    ax = np.abs(x)
    if n == "pleotelson":                                                # tail fan: telson + two pairs of rounded uropod lobes
        return np.max([H * np.sqrt(np.clip(1 - ((x - xc) / w) ** 2, 0, 1)) for xc, w, H in FINS], axis=0)
    return TIP * ss(16.0, 26.5, ax)                                      # swept-back posterolateral corners

built = {}                                                               # name -> dict(sg, ob) for the pocket of the plate ahead

from scipy.spatial import cKDTree
CLIP_REACH = {}; BAND_PTS = {}; CLIP_MESH = {}
_dense = np.linspace(0, NU - 1, NU * 12)
_PX, _PR = np.interp(_dense, np.arange(NU), X), np.interp(_dense, np.arange(NU), RIN)
_PNX, _PNY = np.interp(_dense, np.arange(NU), NX), np.interp(_dense, np.arange(NU), NY)
_TREE = cKDTree(np.c_[_PX, _PR])
def pocket(a, b, s_rows):
    """normal offset field e(u, s) of plate a's shell: for every point of b's top surface, over the whole sweep from
    curled to rest, find where it lies relative to a's nominal underside (closest point on the profile, so the full
    cross-section is respected, flanks included) and push a's shell out past it by C."""
    Bs, Bob = built[b]["sg"], built[b]["ob"]
    reach = SLIDE[b] + TIP + 3.0
    NS = 90
    ub, sb_ = [], []
    S = np.zeros((NU, NS)); OB = np.zeros((NU, NS))
    for u in range(NU):
        smax = min(Bs[u].max(), reach + 2.0); S[u] = np.linspace(0, smax, NS); OB[u] = np.interp(S[u], Bs[u], Bob[u])
    xb = X[:, None] + NX[:, None] * OB; rb = RIN[:, None] + NY[:, None] * OB; al = -S / R
    EB = np.zeros((NU, NS))
    for u in range(NU): EB[u] = np.interp(S[u], Bs[u], built[b]["e"][u])
    rbi = RIN[:, None] + NY[:, None] * EB                                # b's underside (for clearance over this plate's clips)
    RJ_ = RJB[b]
    z0, y0 = (rb * np.sin(al)).ravel(), (rb * np.cos(al) - RJ_).ravel(); xb = np.repeat(xb.ravel()[None], 1, 0)[0]
    z0i, y0i = (rbi * np.sin(al)).ravel(), (rbi * np.cos(al) - RJ_).ravel()
    req = np.full(s_rows.shape, -np.inf)
    G = geo(a); band = (np.abs(xb) >= G['riser_in'] - 0.5) & (np.abs(xb) <= G['pin_tip'] + 0.8)          # clip, pin and riser top
    clip_reach = np.inf
    for th in np.linspace(0, THETA[b], 150):
        c, s_ = np.cos(th), np.sin(th); z, y = z0 * c + y0 * s_, -z0 * s_ + y0 * c + RJ_
        psi, rad = np.arctan2(z, y), np.hypot(z, y)
        s_at = L[a] - psi * R
        d, k = _TREE.query(np.c_[xb, rad])
        sgn = (xb - _PX[k]) * _PNX[k] + (rad - _PR[k]) * _PNY[k]           # signed distance along a's normal
        ua = np.clip(np.round(_dense[k]).astype(int), 0, NU - 1)
        low = band
        if low.any():
            zi, yi = z0i * c + y0i * s_, -z0i * s_ + y0i * c + RJ_
            clip_reach = min(clip_reach, float(s_at[low].min()))
            BAND_PTS.setdefault(a, []).append(np.c_[(L[a] - np.arctan2(zi, yi) * R)[low], np.hypot(zi, yi)[low]])
        keep = sgn > -1.0
        ua, s_at, q = ua[keep], s_at[keep], sgn[keep] + C
        sr = s_rows[ua]                                                   # rows of the matching columns
        j = np.argmin(np.abs(sr - s_at[:, None]), axis=1)
        inside = (s_at >= sr[:, 0] - 0.5) & (s_at <= sr[np.arange(len(sr)), -1] + 0.5)
        np.maximum.at(req, (ua[inside], j[inside]), q[inside])
    req = np.where(np.isfinite(req), req, -1e9)
    req = maximum_filter1d(maximum_filter1d(req, 3, axis=1), 3, axis=0)
    E = np.zeros_like(s_rows)
    for u in range(NU):
        sr = s_rows[u]; D = req[u][None, :] - SLOPE * (RIN[u] / R) * np.abs(sr[:, None] - sr[None, :]); E[u] = np.clip(D.max(1), 0, None)   # true slope = SLOPE on every column
    E = np.maximum(uniform_filter1d(uniform_filter1d(E, 3, axis=0), 3, axis=1), E)
    if b in CLIP_MESH:                                                   # b's own clip (ring + web) also sweeps under this plate
        V = CLIP_MESH[b].sample(6000) if len(CLIP_MESH[b].faces) else np.zeros((0, 3))
        V = np.vstack([V, CLIP_MESH[b].vertices])
        rv = np.hypot(V[:, 1], V[:, 2]); alv = np.arctan2(V[:, 2], V[:, 1]) - L[b] / (2 * R)
        zc0, yc0 = rv * np.sin(alv), rv * np.cos(alv) - RJ_
        inb = (np.abs(V[:, 0]) >= G['riser_in'] - 0.5) & (np.abs(V[:, 0]) <= G['pin_tip'] + 0.8)
        for th in np.linspace(0, THETA[b], 150):
            c, s_ = np.cos(th), np.sin(th); z, y = zc0 * c + yc0 * s_, -zc0 * s_ + yc0 * c + RJ_
            BAND_PTS.setdefault(a, []).append(np.c_[(L[a] - np.arctan2(z, y) * R)[inb], np.hypot(z, y)[inb]])
    CLIP_REACH[a] = clip_reach
    return E

def ornament(n, xg, sg, ramp):
    Ln = L[n]; s_e = (SLIDE[n] + 1.0) if n != "head" else 0.0
    lat = ss(27.0, 23.5, np.abs(xg)); expo = ss(s_e, s_e + 1.0, sg) * (1 - ramp)
    rear = Ln + tips(n, xg)
    h = np.zeros_like(xg)
    if n != "pleotelson":
        sb = rear - 1.3 - 0.35 * (1 - np.cos(2 * np.pi * xg / 9.0))        # scalloped bead on the rear margin
        h = np.maximum(h, 0.5 * ss(sb - 0.8, sb, sg))
    E = Ln - s_e if n not in ("head", "pleotelson") else 0.0          # head and tail get their own relief
    if E > 6.0:                                                          # swept ridges from the crest out to the flanks
        t = np.linspace(0, 1, 40)
        for k, (x0, x1, f) in enumerate([(2.5, 21.0, 1.0), (7.0, 15.0, 0.55)]):
            if k == 1 and E < 11: break
            s0 = s_e + 1.0; s1 = s0 + f * (Ln - 2.6 - s0)
            cs = s0 + (s1 - s0) * (1 - (1 - t) ** 2.2); cx = x0 + (x1 - x0) * t
            for sgn in (1, -1): h = np.maximum(h, ridge(dist_to(xg, sg, sgn * cx, cs), 1.1, 0.55))
    if E > 4.0:                                                          # midline keel
        kh = 0.7 if n == "pleotelson" else 0.35
        h = np.maximum(h, ridge(np.abs(xg), 1.3, kh) * ss(s_e + 0.5, s_e + 2.0, sg) * ss(Ln - 0.3, Ln - 2.5, sg))
    if E > 8.0:                                                          # tubercle row
        for xt in (7.0, 13.5):
            for sgn in (1, -1):
                d = np.hypot(xg - sgn * xt, sg - (Ln - 3.6)); h = np.maximum(h, 0.5 * np.sqrt(np.clip(1 - (d / 1.25) ** 2, 0, 1)))
    if n == "pleotelson":                                                # three big ribs fanning out from the shield into the fins
        t = np.linspace(0, 1, 60); s0 = s_e + 6.0
        for xc, w, H in FINS:
            cs = s0 + (Ln + 0.75 * H - s0) * t; cx = xc * t ** 1.6
            taper = 1.0 - 0.35 * t                                       # widest at the root
            d = dist_to(xg, sg, cx, cs)
            h = np.maximum(h, ridge(d, 2.6, 1.1) * ss(s0 - 1.0, s0 + 6.0, sg))
    # epimeral suture: a shallow groove setting the flank off from the dome, swept outward toward the rear
    xs = 18.0 + 2.5 * np.clip((sg - s_e) / max(E, 1), 0, 1)
    groove = ridge(np.abs(np.abs(xg) - xs), 1.1, 0.45) * ss(s_e, s_e + 1.5, sg)
    out = h * lat * expo - groove * expo
    if n == "pleotelson":                                                # shield margin: a groove where the fins start
        out -= ridge(np.abs(sg - Ln), 1.1, 0.45) * (np.abs(xg) < 23.5)
    out = np.maximum(out, -0.45)                                         # grooves never take the wall under 1.55 mm
    if n == "head": out = np.minimum(out, 0)                             # head relief is done in head_relief()
    return out

def head_relief(xg, sg, ob_lip):
    """the head as a dome: the top rises from the front edge into a rounded cap and meets the rear lip;
    big faceted eyes low on the sides; long antennae embossed from the front edge back along the flanks"""
    prof = np.clip(1 - (xg / 27.5) ** 2, 0, 1) ** 0.8
    top = T + 4.2 * prof * ss(-4.0, 10.0, sg)
    ob = np.maximum(ob_lip, top)
    add = np.zeros_like(xg)
    for sgn in (1, -1):                                                  # antennae: beaded lines sweeping back past the eyes
        t = np.linspace(0, 1, 80)
        cx = sgn * (4.5 + 24.0 * np.sin(t * np.pi / 2) ** 1.3); cs = 0.6 + 27.0 * t ** 1.15
        d = dist_to(xg, sg, cx, cs); add = np.maximum(add, ridge(d, 1.1, 0.6))
        segL = np.r_[0, np.cumsum(np.hypot(np.diff(cx), np.diff(cs)))]
        for sk in np.arange(1.4, segL[-1], 2.9):                         # segment nodes
            bx, bs = np.interp(sk, segL, cx), np.interp(sk, segL, cs)
            add = np.maximum(add, 0.9 * np.sqrt(np.clip(1 - (np.hypot(xg - bx, sg - bs) / 1.05) ** 2, 0, 1)))
        ex, es, ax_, as_ = sgn * 21.0, 8.5, 5.0, 4.4                    # compound eye, faceted
        q = ((xg - ex) / ax_) ** 2 + ((sg - es) / as_) ** 2
        dome = 2.4 * np.sqrt(np.clip(1 - q, 0, 1)) + 0.5 * ss(1.35, 1.0, q)
        p = 1.9; gy = (sg - es) / (p * np.sqrt(3) / 2); row = np.round(gy); col = np.round((xg - ex) / p - 0.5 * (row % 2))
        cx_, cy_ = (col + 0.5 * (row % 2)) * p + ex, row * p * np.sqrt(3) / 2 + es
        fac = 0.45 * np.sqrt(np.clip(1 - (np.hypot(xg - cx_, sg - cy_) / 0.85) ** 2, 0, 1)) * (q < 0.8)
        add = np.where(q < 1.35, np.maximum(add * (q > 1.0), dome + fac), add)
    return ob + add * ss(27.5, 25.5, np.abs(xg))

def build(n):
    rear = L[n] + tips(n, X); NV = int(np.ceil(rear.max() / RES)) + 1
    sg = rear[:, None] * np.linspace(0, 1, NV)[None, :]; xg = np.repeat(X[:, None], NV, 1)
    i = NAMES.index(n)
    e = pocket(n, NAMES[i + 1], sg) if i < 13 else np.zeros_like(sg)
    de = np.gradient(e, axis=1) / np.gradient(sg, axis=1) * (R / RIN[:, None])
    ramp = ss(0.15, 0.6, np.abs(uniform_filter1d(de, 3, axis=1)))
    ramp = maximum_filter1d(ramp, 5, axis=1)
    # top skin = the underside rolled outward by a T-radius disc (in the s-e plane): the wall stays T thick through the
    # step without overshooting it
    ds = np.gradient(sg, axis=1).mean(1, keepdims=True) * (RIN[:, None] / R)        # true row spacing per column
    O = e + T; K = int(np.ceil(T / ds.min())) + 1
    for k in range(1, K + 1):
        dk = np.sqrt(np.clip(T ** 2 - (k * ds) ** 2, 0, None)); live = (k * ds) <= T
        for sh in (k, -k):
            es = np.roll(e, sh, axis=1)
            if sh > 0: es[:, :sh] = -1e9
            else: es[:, sh:] = -1e9
            O = np.maximum(O, np.where(live, es + dk, -1e9))
    h = ornament(n, xg, sg, ramp)
    ob = O + h
    if n == "head": ob = head_relief(xg, sg, ob); h = ob - O
    built[n] = dict(sg=sg, ob=ob, e=e)
    phi = (L[n] / R) / 2 - sg / R
    def pts(off):
        x = X[:, None] + NX[:, None] * off; r = RIN[:, None] + NY[:, None] * off
        return np.stack([np.broadcast_to(x, phi.shape), r * np.cos(phi), r * np.sin(phi)], -1).reshape(-1, 3)
    V = np.vstack([pts(e), pts(ob)]); off = NU * NV
    I = np.arange(NU)[:, None] * NV + np.arange(NV)[None, :]
    a_, b_, c_, d_ = I[:-1, :-1].ravel(), I[1:, :-1].ravel(), I[1:, 1:].ravel(), I[:-1, 1:].ravel()
    F = [np.c_[a_, c_, b_], np.c_[a_, d_, c_], np.c_[a_, b_, c_] + off, np.c_[a_, c_, d_] + off]
    def strip(e0, flip):
        return [np.c_[e0[:-1], e0[1:], e0[1:] + off], np.c_[e0[:-1], e0[1:] + off, e0[:-1] + off]] if flip else \
               [np.c_[e0[:-1], e0[1:] + off, e0[1:]], np.c_[e0[:-1], e0[:-1] + off, e0[1:] + off]]
    F += strip(I[:, 0], True) + strip(I[:, -1], False) + strip(I[0, :], False) + strip(I[-1, :], True)
    m = trimesh.Trimesh(V, np.vstack(F), process=True)
    if m.volume < 0: m.invert()
    trimesh.repair.fix_normals(m)
    if n == "head": m = add_flange(m)
    clipinfo = None
    if n in ROD_F or (n == "pleotelson" and PLEO_ST):
        Vk = np.vstack([pts(np.full_like(e, -15.0)), pts(ob - 0.02)])          # the plate filled inward: stems may not poke out on top
        K = trimesh.Trimesh(Vk, np.vstack(F), process=True)
        if K.volume < 0: K.invert()
        if n == "pleotelson":
            cl = [make_clips(n, st, grp) for st, grp in PLEO_ST]; clips = trimesh.boolean.union([c_[0] for c_ in cl], engine="manifold")
            clipinfo = dict(cl[0][1]); clipinfo["stations"] = [c_[1] for c_ in cl]
        else:
            clips, clipinfo = make_clips(n)
        clips = trimesh.boolean.intersection([clips, K], engine="manifold")
        CLIP_MESH[n] = clips
        m = trimesh.boolean.union([m, clips], engine="manifold")
    return m, dict(e=e, h=h, sg=sg, clip=clipinfo)

def make_clips(n, station_override=None, grp=None):
    """two LEGO-style C clips under the plate at its rod station, coaxial along X"""
    G_ = geo(n, grp); CLIP_X = G_["clip_x"]
    from shapely.geometry import Point, box
    ri0 = (BAR + FIT) / 2; ro0 = ri0 + CLIP_WALL
    r_ax0 = np.interp(np.linspace(CLIP_X - CLIP_W / 2, CLIP_X + CLIP_W / 2, 9), X, RIN).min() - ri0 - 1.0
    k = R / r_ax0; station = station_override if station_override is not None else ROD_F[n]; xr = ri0; r_lim = r_ax0; st0 = station
    if n in BAND_PTS:                                                    # the next plate's front sweeps over this clip at flat:
        Pb = np.vstack(BAND_PTS[n]); reach = Pb[:, 0].min()             # keep the ring under it, and the stem ahead of it
        foot = (Pb[:, 0] > station - (ro0 + 0.6) * k) & (Pb[:, 0] < station + (ro0 + 0.6) * k)
        if foot.any(): r_lim = min(r_ax0, Pb[foot, 1].min() - 0.5 - ro0)
        xr = min(ri0, (reach - 0.5 - station) / k)
        if xr < -ro0 + 1.0:                                              # no room: move the whole clip forward instead
            station = reach - 0.5 - (ri0 - 0.0) * k; xr = ri0
    phr = (L[n] / R) / 2 - station / R                                   # clip station angle in the plate frame
    er, et = np.array([0, np.cos(phr), np.sin(phr)]), np.array([0, -np.sin(phr), np.cos(phr)])
    ri, ro = (BAR + FIT) / 2, (BAR + FIT) / 2 + CLIP_WALL
    xs = np.linspace(CLIP_X - CLIP_W / 2, CLIP_X + CLIP_W / 2, 9)
    r_under = np.interp(xs, X, RIN)                                      # nominal underside across the clip width
    r_axis = min(r_under.min() - ri - 1.0, r_lim)                      # >= 1 mm of stem over the bar; ring under the next plate's sweep
    top = np.interp(xs, X, RIN + NY * (T + 1.5)).max() - r_axis + 1.0     # stem tall enough; trimmed to the plate later
    # Profile in (x = toward the rear = UP when printed standing on the front face, y = radially out toward the shell).
    # Opening faces the rear (up), so both jaws grow upward off the ring; the ring's underside is carried to the shell
    # by a 45-degree line tangent to it, so nothing starts in mid-air. The plate snaps on by sliding forward over the pin.
    # printed standing on the front face, "up" in this profile is tilted toward +y by delta = station / R, so the web's
    # underside is laid at 40 deg from the true vertical (normal 50 deg from straight down)
    delta = station / R; a_ = np.radians(140.0) + delta
    d_ = np.array([np.cos(a_), np.sin(a_)]); n_ = np.array([-np.sin(a_), np.cos(a_)]); Tp = ro * n_
    far = Tp + d_ * (top + 2.0 - Tp[1]) / d_[1]
    web = SPoly([tuple(Tp), tuple(far), (xr, far[1]), (xr, max(ri, 0.0)), (min(xr, 0.0), 0)]).buffer(0)
    c = Point(0, 0).buffer(ro, 96).union(web)
    slot = SPoly([(ri * 0.2, -CLIP_GAP / 2), (ro + 0.5, -CLIP_GAP / 2 - 0.7), (ro + 0.5, CLIP_GAP / 2 + 0.7), (ri * 0.2, CLIP_GAP / 2)])
    c = c.difference(slot).difference(Point(0, 0).buffer(ri, 96)).buffer(0)
    if c.geom_type != 'Polygon': c = max(c.geoms, key=lambda g: g.area)
    c = c.simplify(0.005)
    out = []
    for sgn in (1, -1):
        g = trimesh.creation.extrude_polygon(c, CLIP_W)
        M = np.eye(4); M[:3, 0] = -et; M[:3, 1] = er; M[:3, 2] = [1, 0, 0]
        M[:3, 3] = np.array([sgn * CLIP_X - CLIP_W / 2, 0, 0]) + r_axis * er
        g.apply_transform(M); out.append(g)
    info = dict(station_from_front=round(float(station), 2), spec_rod_from_front=st0,
                riser_shift_toward_head=round(float((st0 - station) * r_axis / R), 2), phr=float(phr), r_axis=float(r_axis), axis_radius=round(float(r_axis), 2), axis_below_crest_underside=round(float(R - r_axis), 2),
                clip_x=[round(CLIP_X - CLIP_W / 2, 2), round(CLIP_X + CLIP_W / 2, 2)], bore=BAR + FIT, gap=CLIP_GAP, **{k: v for k, v in G_.items() if k != "clip_x"}, clip_centre=G_["clip_x"])
    return trimesh.boolean.union(out, engine="manifold"), info

def add_flange(m):
    pf = (L["head"] / R) / 2; top = RIN + 0.6
    poly = SPoly(np.r_[np.c_[X, top], np.c_[X[::-1], RIN[::-1] - FLANGE]]).buffer(0)
    fl = trimesh.creation.extrude_polygon(poly, T)
    M = np.eye(4); M[:3, 1] = [0, np.cos(pf), np.sin(pf)]; M[:3, 2] = -np.array([0, -np.sin(pf), np.cos(pf)])
    fl.apply_transform(M)
    parts = [m, fl]
    return trimesh.boolean.union(parts, engine="manifold")

# ---------------- build, tail first ----------------
os.makedirs(OUT, exist_ok=True)
meshes, fields, report = {}, {}, {}
for n in reversed(NAMES):
    m, f = build(n); meshes[n], fields[n] = m, f
for n in NAMES:
    m, f = meshes[n], fields[n]; ic = NU // 2
    e_c, h_c, s_c = f["e"][ic], f["h"][ic], f["sg"][ic]
    lip = s_c[e_c > 0.05]
    report[n] = dict(spec_arc=L[n], crest_front_to_rear=round(float(s_c[-1] - s_c[0]), 3),
                     smooth_front_zone=round(SLIDE.get(n, 0.0) + (1.0 if n != "head" else 0.0), 1),
                     lip_from=round(float(lip.min()), 1) if len(lip) else None, lip_step_at_rear=round(float(e_c[-1]), 2),
                     max_relief=round(float(f["h"].max()), 2), min_wall=round(float(T - max(0, -f["h"].min())), 2),
                     watertight=bool(m.is_watertight), mass_PLA_g=round(m.volume / 1000 * 1.24, 1), rod_from_front=ROD_F.get(n))
ROOM = dict(zip(NAMES[:-1], [12.4, 10.4, 8.3, 4.9, 11.1, 7.0, 8.9, 6.2, 6.9, 13.9, 15.4, 9.2, 13.4]))
for n in ROD_F:
    ci = fields[n]["clip"]; ci["straight_cross_rod_bottom_below_crest"] = round(ci["axis_below_crest_underside"] + BAR / 2, 2)
    ci["cell_roof_at_rest_below_crest"] = ROOM[n]; ci["straight_cross_rod_clears_roof_at_rest"] = bool(ci["straight_cross_rod_bottom_below_crest"] < ROOM[n])
    report[n]["clip"] = ci
if fields["pleotelson"]["clip"]: report["pleotelson"]["clip"] = fields["pleotelson"]["clip"]
for k in range(13):
    b = NAMES[k + 1]; report[b]["joint_ahead"] = dict(slide_mm=round(SLIDE[b], 1), uncurl_deg=round(float(np.degrees(THETA[b])), 1), target_deg=TARGET[k])
for n in NAMES: print(n, report[n])

# ---------------- assembly: curled, and rest (every joint opened to its stop) ----------------
def clean(m):
    """export copy without the zero-volume slivers the trims leave on the cut planes"""
    g = m.copy(); g.merge_vertices(digits_vertex=5)
    area = g.area_faces; g.update_faces(area > 1e-7); g.update_faces(g.unique_faces()); g.remove_unreferenced_vertices()
    parts = g.split(only_watertight=False)
    keep = [p for p in parts if len(p.faces) > 20]
    return trimesh.util.concatenate(keep) if len(keep) > 1 else keep[0]
def export_clean(m, path):
    """write, read back, and drop any zero-volume face pairs the float32 STL rounding exposed"""
    clean(m).export(path); r = trimesh.load(path)
    parts = r.split(only_watertight=False)
    if len(parts) > 1:
        keep = [p for p in parts if len(p.faces) > 20]; (keep[0] if len(keep) == 1 else trimesh.util.concatenate(keep)).export(path)
    return trimesh.load(path)
def rotx(a, about=(0, 0, 0)):
    M = np.eye(4); M[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    p = np.array(about, float); M[:3, 3] = p - M[:3, :3] @ p; return M
A, seam, a_front = {}, {}, 0.0
for n in NAMES:
    ph = L[n] / R; A[n] = rotx(a_front - ph / 2); a_front -= ph; seam[n] = a_front
P = {"head": A["head"]}
for k in range(13):
    a, b = NAMES[k], NAMES[k + 1]; sgm = seam[a]
    Jk = rotx(THETA[b], about=(0, RJB[b] * np.cos(sgm), RJB[b] * np.sin(sgm)))
    P[b] = P[a] @ np.linalg.inv(A[a]) @ Jk @ A[b]
def pins_hw(n):
    """the collar's pins and the top of its risers, in the plate frame (for the clearance checks and the assembly views)"""
    ci = fields[n]["clip"]; parts = []
    for st in ci.get("stations", [ci]):
      phr, ra = st["phr"], st["r_axis"]; RISER_IN, RISER_OUT, PIN_TIP = st["riser_in"], st["riser_out"], st["pin_tip"]
      er, et = np.array([0, np.cos(phr), np.sin(phr)]), np.array([0, -np.sin(phr), np.cos(phr)])
      for sgn in (1, -1):
        p = trimesh.creation.cylinder(radius=BAR / 2, height=PIN_TIP - RISER_OUT + 0.5, sections=48)
        p.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
        p.apply_translation([sgn * (RISER_OUT - 0.5 + PIN_TIP) / 2, 0, 0]); p.apply_translation(ra * er); parts.append(p)
        rb = trimesh.creation.box([RISER_T, RISER_L, 10.2]); M = np.eye(4); M[:3, 0] = [1, 0, 0]; M[:3, 1] = et; M[:3, 2] = er
        M[:3, 3] = np.array([sgn * (RISER_IN + RISER_T / 2), 0, 0]) + (ra - 2.9) * er; rb.apply_transform(M); parts.append(rb)
    return trimesh.boolean.union(parts, engine="manifold")
CLIPPED = [n for n in NAMES if fields[n]["clip"]]
HW = {n: pins_hw(n) for n in CLIPPED}
P0 = {"head": A["head"]}
for k in range(13):
    a, b = NAMES[k], NAMES[k + 1]; sgm = seam[a]
    P0[b] = P0[a] @ np.linalg.inv(A[a]) @ rotx(THETA[b] - FLAT_MARGIN, about=(0, RJB[b] * np.cos(sgm), RJB[b] * np.sin(sgm))) @ A[b]
def posed(Ms, hw=False):
    out = {n: meshes[n].copy().apply_transform(Ms[n]) for n in NAMES}
    if hw: out.update({n + "_pins": HW[n].copy().apply_transform(Ms[n]) for n in CLIPPED})
    return out
curled, rest = posed(A), posed(P)
cur_hw, rest_hw = posed(A, True), posed(P, True)
trimesh.util.concatenate(list(rest_hw.values())).export(f"{OUT}/assembly_rest_with_pins.stl")
# print-ready copies: each plate standing on its flat front face (the head on its face flange), centred on the bed origin.
# Standing this way every surface is within 45 deg of vertical (lip steps at SLOPE < 1, clip stems gusseted at 45 deg)
# except the pleotelson's rear half, which needs tree supports under its curl.
os.makedirs(f"{OUT}/print", exist_ok=True); placed_print = []
for n in NAMES:
    g = clean(meshes[n]); pf = (L[n] / R) / 2
    g.apply_transform(trimesh.geometry.align_vectors([0, -np.sin(pf), np.cos(pf)], [0, 0, -1]))
    lo, hi = g.bounds; g.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    g = export_clean(g, f"{OUT}/print/{n}.stl"); placed_print.append((n, g))
try:                                                                     # one 3MF with all fourteen laid out on a 256 mm bed
    sc = trimesh.Scene(); xcur, ycur, rowh = -118.0, -118.0, 0.0
    for n, g in placed_print:
        lo, hi = g.bounds; w, d = hi[0] - lo[0], hi[1] - lo[1]
        if xcur + w > 118: xcur, ycur, rowh = -118.0, ycur + rowh + 6, 0.0
        gg = g.copy(); gg.apply_translation([xcur - lo[0], ycur - lo[1], 0]); sc.add_geometry(gg, node_name=n, geom_name=n)
        xcur += w + 6; rowh = max(rowh, d)
    sc.export(f"{OUT}/print/plates_bed.3mf")
except Exception as ex: print("3mf export skipped:", ex)
trimesh.util.concatenate(list(curled.values())).export(f"{OUT}/assembly_curled.stl")
for n in NAMES: export_clean(meshes[n], f"{OUT}/{n}.stl")
trimesh.util.concatenate(list(rest.values())).export(f"{OUT}/assembly_rest.stl")
checks = {}
if CHECK:
    def iv(m1, m2): return float(trimesh.boolean.intersection([m1, m2], engine="manifold").volume)
    worst = {}
    for k in range(13):
        a, b = NAMES[k], NAMES[k + 1]; sgm = seam[a]; vols = []
        for t in np.linspace(0, 1, 7):
            g = curled[b].copy(); g.apply_transform(rotx(t * THETA[b], about=(0, RJB[b] * np.cos(sgm), RJB[b] * np.sin(sgm))))
            gp = cur_hw[b + "_pins"].copy() if b in HW else None
            if gp is not None: gp.apply_transform(rotx(t * THETA[b], about=(0, RJB[b] * np.cos(sgm), RJB[b] * np.sin(sgm))))
            v = iv(curled[a], g) + iv(cur_hw[a + "_pins"], g) + (iv(curled[a], gp) if gp is not None else 0.0)
            vols.append(round(v, 3))
        worst[f"{a}|{b}"] = vols
    checks["sweep_overlap_mm3 (0..rest in 6 steps)"] = worst
    checks["rest_pose_overlap_mm3"] = {f"{NAMES[i]}|{NAMES[j]}": round(iv(rest[NAMES[i]], rest[NAMES[j]]), 3)
                                       for i in range(14) for j in range(i + 1, min(i + 3, 14))}
    checks["own_clip_vs_own_pins_mm3"] = {n: round(iv(meshes[n], HW[n]), 3) for n in CLIPPED}
    print(json.dumps(checks, indent=1))
json.dump(dict(geometry=dict(riser_in=RISER_IN, riser_t=RISER_T, riser_l=RISER_L, bar=BAR, fit=FIT, clip_x=CLIP_X, clip_w=CLIP_W, pin_tip=PIN_TIP), profile=PROFILE_SRC, T=T, clearance=C, R=R, hinge_radius={b: round(v, 3) for b, v in RJB.items()}, plate_height={n: round(float(v), 3) for n, v in PLATE_H.items()}, flat_pose={n: P0[n].tolist() for n in NAMES}, curled_pose={n: A[n].tolist() for n in NAMES}, plates=report, checks=checks), open(f"{OUT}/report.json", "w"), indent=1)
