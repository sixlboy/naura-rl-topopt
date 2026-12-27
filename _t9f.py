import time, json
from pathlib import Path
from naura_topopt.official3d import phase9 as P
from naura_topopt.official3d.spec import default_spec
sp = default_spec(); root = Path("runs")
t0=time.time(); d = P.run_eval(sp, root); print("eval %.1fs" % (time.time()-t0))
for s in d["structures"]:
    vp = s["volume_projection"] or {}
    print("  %-14s design=%d solve=%d V=%7.2f R=%9.4e Rs=%9.4e 3Dex=%+5.2f%% Tmax=%7.1f Tstd=%5.2f P03=%6.2f A=%6.1f conn=%s" % (
        s["name"], s["design_cells"], s["solve_cells"], s["volume_m3"]*1e9, s["resistance_Ohm"],
        s["R_series_Ohm"], 100*s["three_d_excess"], s["T_max_K"], s["T_std_K"],
        s["P_rad_band1_W"], s["area_m2"]*1e6, s["connectivity_ok"]))
print("\nmesh table")
for r in d["resistance_mesh_table"]:
    print("  %-14s h=%.2f R/R0=%.4f series/R0=%.4f ana=%.4f | series_err=%+6.2f%% model_err=%+6.2f%%" % (
        r["structure"], r["h_m"]*1e3, r["R_over_billet"], r["R_series_over_billet"],
        r["R_analytic_over_billet"], 100*r["series_error"], 100*r["model_error_vs_analytic"]))
