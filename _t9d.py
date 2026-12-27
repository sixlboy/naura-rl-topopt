import time, json
from pathlib import Path
from naura_topopt.official3d import phase9 as P
from naura_topopt.official3d.spec import default_spec
sp = default_spec(); root = Path("runs")
t0=time.time(); d = P.run_evaporation(sp, root); print("evap %.1fs" % (time.time()-t0))
print(json.dumps(d["audit"], indent=2, ensure_ascii=False)[:2200])
