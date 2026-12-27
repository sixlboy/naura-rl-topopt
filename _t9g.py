import time, numpy as np
from naura_topopt.official3d import voxel as V
from naura_topopt.official3d.spec import default_spec
sp = default_spec(); h = sp.design_resolution_m
g0 = V.solid_cylinder(h, sp.diameter_m, sp.height_m, sp.envelope_diameter_m, sp.electrode_radius_m)
n_target = int(g0.n_cells)
print("target", n_target, "V=%.4f mm3" % (g0.volume*1e9))
env = V.cylinder_envelope(h, sp.diameter_m, sp.height_m, sp.envelope_diameter_m, sp.electrode_radius_m)
for a in (0.5, -0.5, 0.8):
    t0=time.time()
    raw = V.barrel(h, sp.diameter_m, sp.height_m, a, sp.envelope_diameter_m, sp.electrode_radius_m)
    g, rep = raw.match_cell_count(n_target, envelope=env, freeze=raw.meta["fixed"])
    print("a=%+.2f raw=%d (%.2f%%) -> %d exact=%s removed=%d added=%d sweeps=%d comps=%d %.1fs" % (
        a, raw.n_cells, 100*(raw.n_cells/n_target-1), g.n_cells, rep["exact"],
        rep["removed"], rep["added"], rep["sweeps"], int(g.component_sizes().size), time.time()-t0))
    iso = g.isolated_cells()
    print("      V=%.4f mm3  thin=%.3f  isolated=%d" % (g.volume*1e9, g.thin_fraction(1), iso))
