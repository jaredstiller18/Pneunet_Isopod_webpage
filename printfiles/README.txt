d004 ISOPOD - PLATES, COLLARS AND BRACKETS FITTED TO d004_outside.stl
=======================================================================

WHAT'S HERE
  assembly/d004_dressed.glb / .3mf   the body with every part in place, cast flat (rest) - open to inspect
  01_plates/   14 plates, already standing on their front faces; plates_bed.3mf = all on one 256 mm bed
  02_collars/  13 collars + clamp_pleotelson (tail-block clamp); collars_bed.3mf
  03_brackets/ 13 bracket files (print 2 of each) + bracket_pleotelson_front / _rear (2 of each); brackets_bed.3mf
  parts_list.csv  58 parts, about 117 g PLA.   collars.csv  every collar, pin height and riser offset.

HOW IT WAS FITTED TO THE BODY
  - Cells read from the STL (20 cells, base top 7.02 mm). Collars matched to carrier cells by length:
    head c20, pe1 c18, pe2 c16, pe3 c15, pe4 c14, pe5 c13, pe6 c12, pe7 c11, pl1 c10, pl2 c9, pl3 c8, pl4 c7, pl5 c5.
  - The paper does not stretch, so carrier spacing on this body fixes how far the paper curls under the 65.1 mm plate
    ring: 28.3-31.7 mm (avg 30.3). Plates therefore ride ~34-36 mm over the paper, not the nominal 30, and each joint
    uses its own hinge radius. All pockets, slides and clip positions were rebuilt with these.
  - Clips alternate widths (A: x 16.3-19.5, B: x 23.2-26.4) so one plate's clip web never sits under the next plate's clip
    when the body is flat. Brackets come in the two matching widths.
  - Bracket pins are set exactly where each clip lands in the flat pose (riser offsets under 0.4 mm, except pl5 4.9 mm).
  - The pleotelson clips onto two pin pairs on a clamp over the tail block (two pins = it can't rotate: rigid, as specified).

CHECKED ON THE DRESSED BODY
  - Every clip sits on its pin (within 0.005 mm); no plate touches the body, a collar/bracket, or its neighbours (flat pose)
  - Every joint swept curled -> flat: zero overlap between plates, pins and riser tops
  - All 43 print files: single watertight bodies, 0 islands when sliced at 0.12 mm

PRINT (X1 Carbon, PLA): 0.12 mm layers, Arachne walls, brim on plates, tree supports on the pleotelson only.
ASSEMBLE: collars over their cells; clamp over the tail block; brackets into sockets (A-width brackets on head, pe2, pe4,
  pe6, pl1, pl3, pl5; B-width on pe1, pe3, pe5, pe7, pl2, pl4); plates head first, each slid forward onto its pins.

KNOW BEFORE PRINTING
  - Collar insides are exactly the CSV sizes = the cell sizes: snug, no clearance (use --fit to add some).
    Collar end walls are 0.8 mm to fit the 1.0 mm slots between cells.
  - Collar base assumed 1.1 mm above the paper (paper line isn't in an outside-only STL).
  - At rest the plates sit 13-19 mm above the cell tops: that's the room the cells need to inflate under the ring.
  - The pleotelson tip hangs 3.5 mm below the body's underside behind the tail: clamp the tail block raised, not flat on a table.
  - The clamp's skirts cover the tail block's sides; if your fixture grips there, tell me and I'll move it.
