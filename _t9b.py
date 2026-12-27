import time
from pathlib import Path
from naura_topopt.official3d import phase9 as P
from naura_topopt.official3d.spec import default_spec
sp = default_spec(); root = Path("runs")
t0=time.time(); d = P.run_radiation(sp, root); print("radiation %.1fs" % (time.time()-t0))
for r in d["view_factor_benchmarks"]:
    print("  %-14s num=%.6f ana=%s env=%.4f" % (r["label"], r["F_numeric"],
          ("%.6f"%r["F_analytic"]) if r["F_analytic"]==r["F_analytic"] else "   nan", r["F_env_mean"]))
print("shield ratio", d["shielded_over_unshielded"])
for o in d["cylinder_occlusion"]:
    print("  h=%.2fmm facets=%d self=%.4f occl=%.3f%% Pb1=%.2f Ptot=%.2f A=%.4e" % (
        o["h_m"]*1e3, o["facets"], o["self_view_mean"], 100*o["occlusion_loss_fraction"],
        o["P_band1_W"], o["P_total_W"], o["area_m2"]))
