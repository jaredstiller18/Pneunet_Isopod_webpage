"""Slice print-oriented parts and flag islands: regions in a layer that touch nothing in the layer below
(allowing 0.3 mm of lateral overhang per layer)."""
import sys, glob, numpy as np, trimesh
from shapely.ops import unary_union
LH = 0.12
def islands(path, skip_below=0.2):
    m = trimesh.load(path); zmax = m.bounds[1, 2]
    zs = np.arange(LH / 2, zmax, LH)
    secs = m.section_multiplane(plane_origin=[0, 0, 0], plane_normal=[0, 0, 1], heights=zs)
    prev, bad = None, []
    for z, s in zip(zs, secs):
        if s is None: prev = None; continue
        polys = list(s.polygons_full)
        if prev is not None and z > skip_below:
            grown = prev.buffer(0.3)
            for p in polys:
                if p.area > 0.05 and not p.intersects(grown): bad.append((round(float(z), 2), round(p.area, 2), np.round(p.centroid.coords[0], 1).tolist()))
        prev = unary_union(polys) if polys else None
    return bad
for f in sys.argv[1:]:
    b = islands(f); print(f.split("/")[-1], "islands:", len(b), b[:6])
