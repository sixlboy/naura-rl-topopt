import time, numpy as np
from naura_topopt.official3d import voxel as V, electric as el
from naura_topopt.official3d.spec import default_spec
sp = default_spec(); hd = sp.design_resolution_m
ref = V.solid_cylinder(hd, sp.diameter_m, sp.height_m, sp.envelope_diameter_m, sp.electrode_radius_m)
n0 = int(ref.n_cells)
env = V.cylinder_envelope(hd, sp.diameter_m, sp.height_m, sp.envelope_diameter_m, sp.electrode_radius_m)
for a in (0.5, 0.8):
    raw = V.barrel(hd, sp.diameter_m, sp.height_m, a, sp.envelope_diameter_m, sp.electrode_radius_m)
    proj, rep = raw.match_cell_count(n0, envelope=env, freeze=raw.meta.get("fixed"))
    refp, _ = V.solid_cylinder(hd, sp.diameter_m, sp.height_m, sp.envelope_diameter_m, sp.electrode_radius_m).match_cell_count(n0, envelope=env)
    R_ref = None
    for k in (5, 2, 1):
        g = proj.coarsen(k) if k > 1 else proj
        g0 = refp.coarsen(k) if k > 1 else refp
        t0 = time.time()
        s = el.solve_electric(g, 1.0); s0 = el.solve_electric(g0, 1.0)
        print("a=%+.2f k=%d h=%.2fmm cells=%7d  R=%9.5e  R/R0=%.4f  (analytic %.4f)  %.1fs" % (
            a, k, g.h*1e3, g.n_cells, s.resistance_Ohm, s.resistance_Ohm/s0.resistance_Ohm,
            V.barrel_resistance_factor(a), time.time()-t0))
