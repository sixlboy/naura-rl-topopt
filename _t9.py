import json, time
from pathlib import Path
from naura_topopt.official3d import phase9 as P
from naura_topopt.official3d.spec import default_spec

sp = default_spec()
root = Path("runs")

t0=time.time()
d = P.run_electric(sp, root)
print("electric %.1fs" % (time.time()-t0))
h = d["headroom"]
for k in ("resistance_factor_required","passes_required","planar_pitch_required_m",
          "planar_packing_feasible","achievable","R_max_Ohm","P_min_W"):
    print("  ", k, h.get(k))
print("verdict", d["verdict"], "P_rad_lim", d["radiative_capacity_at_limit_W"])
