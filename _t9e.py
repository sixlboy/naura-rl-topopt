import time, json
from pathlib import Path
from naura_topopt.official3d import phase9 as P
from naura_topopt.official3d.spec import default_spec
sp = default_spec(); root = Path("runs")
t0=time.time(); d = P.run_verify(sp, root); print("verify %.1fs" % (time.time()-t0))
s = d["summary"]; print(json.dumps(s, indent=2, ensure_ascii=False))
for k in ("PASS","INFO","FAIL","BLOCKED"):
    pass
