"""Collars and their brackets (stands), as separate print parts, from collars_and_rods.csv and the plate build's report.json.

Collar: a rectangular band round the base of the carrier cell (inside dims from the csv), WALL thick, 3 mm tall, with a
foot on each side carrying a socket. Bracket: a riser that plugs into the socket (tenon), a 45-degree outboard gusset
and the pin (diameter BAR) that the plate's clip snaps onto. Brackets are the part you reprint to change plate height.
One bracket file per plate: print TWO (left and right are the same part turned round).
Pin height = the plate's clip axis: 30 mm plate height over the paper minus the axis depth under the crest underside,
from the collar base, which sits FLOOR_HALF above the paper (25.1 mm tallest roof at rest - 24 mm cell cap = 1.1 mm).
    python make_collars.py collars_and_rods.csv <plates>/report.json <out> [--wall 1.6] [--floor-half 1.1] [--fit 0.0] [--joint 0.12]
Writes <out>/print_collars/collar_<plate>.stl (flat, as printed), <out>/print_brackets/bracket_<plate>.stl (lying on the
riser's inner face, pin up), <out>/assembled/collar_<plate>_assembled.stl (collar + both brackets, body frame:
collar base on z = 0, X across the body, Y along it, origin at the carrier centre), 3MF beds, and collars.csv.
"""
import csv, json, os, sys
import numpy as np, trimesh
from shapely.geometry import Polygon
args = sys.argv[1:]; CSV, REP, OUT = args[0], args[1], args[2]
opt = lambda k, d: type(d)(args[args.index(k) + 1]) if k in args else d
WALL, FLOOR_HALF, FIT, JOINT, H_PLATE = opt("--wall", 1.6), opt("--floor-half", 1.1), opt("--fit", 0.0), opt("--joint", 0.12), 30.0
rep = json.load(open(REP)); geo = rep["geometry"]
RIN, RT, RL, BAR, TIP = geo["riser_in"], geo["riser_t"], geo["riser_l"], geo["bar"], geo["pin_tip"]
TEN_X, TEN_Y, TEN_Z = 1.6, 3.0, 2.2                                      # tenon under the riser, flush with its inner face
GUS_X, GUS_Z = 3.0, 7.0
rows = [r for r in csv.DictReader(open(CSV)) if r["collar_inside_length_mm"]]
OVR = json.load(open(opt("--pins", ""))) if "--pins" in args else None
for d in ("print_collars", "print_brackets", "assembled"): os.makedirs(f"{OUT}/{d}", exist_ok=True)
def box(x0, x1, y0, y1, z0, z1):
    b = trimesh.creation.box([x1 - x0, y1 - y0, z1 - z0]); b.apply_translation([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]); return b
U = lambda ps: trimesh.boolean.union(ps, engine="manifold")
D = lambda a, b: trimesh.boolean.difference([a, b], engine="manifold")

def bracket(z_axis, Hc, dy=0.0):
    """right-hand bracket (+X side) in the body frame"""
    ps = [box(RIN, RIN + RT, dy - RL / 2, dy + RL / 2, Hc, z_axis + BAR / 2 + 0.8),                 # riser
          box(RIN, RIN + TEN_X, dy - TEN_Y / 2, dy + TEN_Y / 2, Hc - TEN_Z, Hc + 0.01)]             # tenon
    g = trimesh.creation.extrude_polygon(Polygon([(RIN + RT - 0.01, 0), (RIN + RT + GUS_X, 0), (RIN + RT - 0.01, GUS_Z)]), RL)
    M = np.eye(4); M[:3, 0] = [1, 0, 0]; M[:3, 1] = [0, 0, 1]; M[:3, 2] = [0, -1, 0]; g.apply_transform(M)
    lo, hi = g.bounds; g.apply_translation([0, dy - (lo[1] + hi[1]) / 2, Hc]); ps.append(g)
    L0, L1 = RIN + RT - 0.5, TIP                                          # pin, with a 0.4 mm 45-deg lead-in at the tip
    prof = np.array([[0, 0], [BAR / 2, 0], [BAR / 2, L1 - L0 - 0.4], [BAR / 2 - 0.4, L1 - L0], [0, L1 - L0]])
    pin = trimesh.creation.revolve(prof, sections=64)                     # about +Z
    pin.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])); pin.apply_translation([L0, dy, z_axis])
    ps.append(pin)
    m = U(ps)
    return m

END_WALL = opt("--end-wall", 0.8)                                       # collar ends sit in the 1.0 mm slots between cells
def collar(Li, Wi, Hc, dy=0.0):
    xo, yo = Wi / 2 + WALL, Li / 2 + END_WALL
    fy = max(min(yo, 3.5), RL / 2 + 1.0)
    ps = [box(-xo, xo, -yo, yo, 0, Hc)]
    for s in (1, -1):
        X = lambda a, b: (min(s * a, s * b), max(s * a, s * b))
        ps.append(box(*X(xo - 0.5, RIN + RT + GUS_X + 0.2), min(-fy, dy - RL / 2 - 0.8), max(fy, dy + RL / 2 + 0.8), 0, Hc))   # foot (outside the body width)
    m = U(ps)
    m = D(m, box(-Wi / 2, Wi / 2, -Li / 2, Li / 2, -1, Hc + 1))
    for s in (1, -1):                                                      # sockets, JOINT clearance per side
        X = lambda a, b: (min(s * a, s * b), max(s * a, s * b))
        m = D(m, box(*X(RIN - JOINT, RIN + TEN_X + JOINT), dy - TEN_Y / 2 - JOINT, dy + TEN_Y / 2 + JOINT, Hc - TEN_Z - 0.2, Hc + 1))
    return m

def lay_out(parts, gap=5.0, half=118.0):
    sc, x, y, rowh = trimesh.Scene(), -half, -half, 0.0
    for name, g in parts:
        lo, hi = g.bounds; w, d = hi[0] - lo[0], hi[1] - lo[1]
        if x + w > half: x, y, rowh = -half, y + rowh + gap, 0.0
        gg = g.copy(); gg.apply_translation([x - lo[0], y - lo[1], -lo[2]]); sc.add_geometry(gg, node_name=name, geom_name=name); x += w + gap; rowh = max(rowh, d)
    return sc

table, bed_c, bed_b = [], [], []
for r in rows:
    n = r["plate"]; Li, Wi, Hc = float(r["collar_inside_length_mm"]) + FIT, float(r["collar_inside_width_mm"]) + FIT, float(r["collar_height_mm"])
    ci = rep["plates"][n]["clip"]; assert abs(float(r["rod_from_plate_front_edge_mm"]) - ci["spec_rod_from_front"]) < 0.05, n
    dy = ci.get("riser_shift_toward_head", 0.0)
    z_axis = rep.get("plate_height", {}).get(n, H_PLATE) - ci["axis_below_crest_underside"] - FLOOR_HALF
    if OVR and n in OVR: dy, z_axis = OVR[n]["riser_shift_toward_head"], OVR[n]["pin_axis_above_collar_base"]   # fitted to a real body
    RIN, TIP = ci.get("riser_in", geo["riser_in"]), ci.get("pin_tip", geo["pin_tip"])
    c = collar(Li, Wi, Hc, dy); b = bracket(z_axis, Hc, dy)
    bl = b.copy(); bl.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1], point=[0, dy, 0]))   # left one: same part turned round
    trimesh.util.concatenate([c, b, bl]).export(f"{OUT}/assembled/collar_{n}_assembled.stl")
    c.export(f"{OUT}/print_collars/collar_{n}.stl"); bed_c.append((f"collar_{n}", c))
    bp = b.copy(); bp.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 1, 0]))   # inner face down, pin up
    lo, hi = bp.bounds; bp.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    bp.export(f"{OUT}/print_brackets/bracket_{n}.stl"); bed_b += [(f"bracket_{n}_R", bp), (f"bracket_{n}_L", bp)]
    fitcheck = trimesh.boolean.intersection([c, U([b, bl])], engine="manifold").volume
    table.append(dict(plate=n, riser_offset_toward_head=round(dy, 3), collar_inside=f"{Li:.2f} x {Wi:.2f}", collar_outside=f"{Li + 2 * WALL:.2f} x {Wi + 2 * WALL:.2f}",
                      pin_axis_above_collar_base=round(z_axis, 2), pin_axis_above_paper=round(z_axis + FLOOR_HALF, 2),
                      bracket_height=round(z_axis + BAR / 2 + 0.8 - Hc + TEN_Z, 2), riser_x=f"±{RIN:.2f}..{RIN + RT:.2f}", pin_x=f"±{RIN + RT:.2f}..{TIP:.2f}",
                      tenon_socket_overlap_mm3=round(float(fitcheck), 4), collar_watertight=bool(c.is_watertight), bracket_watertight=bool(b.is_watertight),
                      collar_g=round(c.volume / 1000 * 1.24, 2), bracket_g=round(b.volume / 1000 * 1.24, 2)))
    print(table[-1])
if OVR and "pleotelson" in OVR:                                          # tail-block clamp for the pleotelson + its brackets
    BL, BW, BH = opt("--block-length", 12.0), float(rows[0]["collar_inside_width_mm"]) + FIT, opt("--block-height", 7.02)
    TOP, SK = 1.6, 5.0
    xo = BW / 2 + WALL; x0c = BL / 2                                     # clamp frame: origin over the block centre, Y toward the head
    sts = OVR["pleotelson"]; ys = [st["x"] - x0c for st in sts]
    ps = [box(-xo, xo, -BL / 2, BL / 2 - 0.2, 0, TOP)]                   # top plate on the block top (z = 0 is the block top here)
    for s_ in (1, -1):
        X = lambda a, b: (min(s_ * a, s_ * b), max(s_ * a, s_ * b))
        ps.append(box(*X(BW / 2, xo), -BL / 2, BL / 2 - 0.2, -SK, TOP))   # skirts down the block sides
        rmax = max(st["riser_in"] for st in sts) + RT + GUS_X + 0.2
        ps.append(box(*X(xo - 0.5, rmax), min(ys) - RL / 2 - 0.8, max(ys) + RL / 2 + 0.8, 0, 3.0))   # feet
    clamp = U(ps)
    brs = []
    for st, yy in zip(sts, ys):
        RIN, TIP = st["riser_in"], st["pin_tip"]
        for s_ in (1, -1):
            X = lambda a, b: (min(s_ * a, s_ * b), max(s_ * a, s_ * b))
            clamp = D(clamp, box(*X(RIN - JOINT, RIN + TEN_X + JOINT), yy - TEN_Y / 2 - JOINT, yy + TEN_Y / 2 + JOINT, 3.0 - TEN_Z - 0.2, 4.0))
        b = bracket(st["pin_axis_above_collar_base"], 3.0, yy); bl = b.copy(); bl.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1], point=[0, yy, 0]))
        brs += [b, bl]
        bp = b.copy(); bp.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 1, 0])); lo, hi = bp.bounds
        bp.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
        nm = f"bracket_pleotelson_{'front' if yy == max(ys) else 'rear'}"; bp.export(f"{OUT}/print_brackets/{nm}.stl"); bed_b += [(nm + "_R", bp), (nm + "_L", bp)]
        table.append(dict(plate=f"pleotelson ({nm.split('_')[-1]})", riser_offset_toward_head=round(yy, 3), collar_inside=f"{BL:.2f} x {BW:.2f} (tail block)", collar_outside="",
                          pin_axis_above_collar_base=st["pin_axis_above_collar_base"], pin_axis_above_paper="", bracket_height=round(st["pin_axis_above_collar_base"] + BAR / 2 + 0.8 - 3.0 + TEN_Z, 2),
                          riser_x=f"±{RIN:.2f}..{RIN + RT:.2f}", pin_x=f"±{RIN + RT:.2f}..{TIP:.2f}", tenon_socket_overlap_mm3=round(float(trimesh.boolean.intersection([clamp, U([b, bl])], engine="manifold").volume), 4),
                          collar_watertight=bool(clamp.is_watertight), bracket_watertight=bool(b.is_watertight), collar_g=round(clamp.volume / 1000 * 1.24, 2), bracket_g=round(b.volume / 1000 * 1.24, 2)))
    trimesh.util.concatenate([clamp] + brs).export(f"{OUT}/assembled/pleotelson_clamp_assembled.stl")
    cp = clamp.copy(); cp.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])); cp.apply_translation([0, 0, -cp.bounds[0, 2]])   # top plate on the bed
    cp.export(f"{OUT}/print_collars/clamp_pleotelson.stl"); bed_c.append(("clamp_pleotelson", cp))
lay_out(bed_c).export(f"{OUT}/print_collars/collars_bed.3mf"); lay_out(bed_b).export(f"{OUT}/print_brackets/brackets_bed.3mf")
with open(f"{OUT}/collars.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
