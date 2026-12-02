Isopod shell code (Python 3; pip install numpy scipy trimesh manifold3d shapely rtree mapbox_earcut matplotlib)

make_plates_v2.py   the 14 plates: profile revolve, pockets/lips, clips, ornament, collision sweep, print-ready export
make_collars.py     collars, brackets, tail-block clamp (+ 3MF beds)
dress_body.py       fits everything to a body STL (pin fit, overlap checks, dressed GLB/3MF)
island_check.py     slices print files at 0.12 mm and reports any layer that starts in mid-air
render_views.py     the alternating / mono / cutaway renders
d004_carriers.json  cells and carrier spacing read from d004_outside.stl

Run order for d004 (as delivered):
  python make_plates_v2.py --res 0.35 --out d004_out --carriers d004_carriers.json --pleo-stations 34.9:B,41.3:A --check
  python dress_body.py d004_outside.stl d004_carriers.json d004_out d004_dressed --fit-only
  python make_collars.py collars_and_rods.csv d004_out/report.json d004_out --pins d004_dressed/pin_overrides.json
  python dress_body.py d004_outside.stl d004_carriers.json d004_out d004_dressed
  python island_check.py d004_out/print/*.stl d004_out/print_collars/*.stl d004_out/print_brackets/*.stl
Useful knobs: --profile plate_profile_60mm.csv (real cross-section), --T, --C (clearance), --fit, --clip-gap,
  --flat-margin, --slope (make_plates_v2.py); --floor-half, --joint, --end-wall (make_collars.py)
