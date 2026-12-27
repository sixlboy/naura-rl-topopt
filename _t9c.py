import time
from pathlib import Path
from naura_topopt.official3d import phase9 as P
from naura_topopt.official3d.spec import default_spec
sp = default_spec(); root = Path("runs")
t0=time.time(); d = P.run_thermal(sp, root); print("thermal %.1fs" % (time.time()-t0))
for op in d["operating_points"]:
    print("  P=%7.1f W  Tmax=%8.2f K (%7.1f C)  Tmean=%7.1f  std=%6.1f  Prad=%7.2f  imb=%.2e  iters=%d  %s" % (
        op["power_W"], op["T_max_K"], op["T_max_C"], op["T_mean_K"], op["T_std_K"],
        op["P_rad_W"], op["energy_imbalance"], op["outer_iterations"], op["status"]))
tr = d["transient"]
print("transient: steady=%s Tmax=%.1f n=%d" % (tr["steady_reached"], tr["T_max_K"], len(tr["history"])))
