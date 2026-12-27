"""Fill the corrected-SAC status placeholder in PROJECT_STATUS.md from REAL
analysis JSON.  No number is typed by hand; the placeholder is replaced once.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "PROJECT_STATUS.md"
ANALYSIS = ROOT / "reports" / "corrected_sac_analysis.json"
PLACEHOLDER = "{{CORRECTED_TRAINING_STATUS}}"


def main() -> int:
    txt = STATUS.read_text(encoding="utf-8")
    if not ANALYSIS.exists():
        raise SystemExit("analysis JSON missing; run analyze_corrected_experiments.py")
    a = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    by = a["by_method"]
    parts = []
    for m in ("sac_full", "sac_pbrs_v2", "sac_physics_v2",
              "sac_pbrs", "sac_physics", "random", "global_search"):
        if m not in by:
            continue
        st = by[m]["stats"]["best_screen_R_Ohm"]
        if st.get("mean") is None:
            continue
        tag = "" if m in ("sac_full", "sac_pbrs_v2", "sac_physics_v2",
                          "random", "global_search") else "（v1 作废）"
        parts.append(f"{m}{tag} n={st['n']} R={st['mean']}±{st['std']} Ω")
    q = a["five_questions"]
    verdicts = "; ".join(
        f"Q{i}={q[k].get('verdict', 'see report')}"
        for i, k in enumerate(("q1_effective_information", "q2_beats_random",
                               "q3_lower_100v_risk",
                               "q4_official_feasible_structure"), 1))
    status = (
        f"训练已于 {a['generated_at']} 完成分析："
        + " / ".join(parts)
        + f"。五问判定：{verdicts}。"
        + "结论以多种子分布为准，v2 为进入判定的修正模型，v1 因课程/标签缺陷作废，"
        + "详见 reports/corrected_sac_delivery.md。"
    )
    if PLACEHOLDER in txt:
        txt = txt.replace(PLACEHOLDER, status)
    else:
        # Idempotent refresh: re-running after a verdict correction must not
        # leave a stale five-question line in PROJECT_STATUS.md.
        txt, n = re.subn(r"^- 状态：`训练已于[^\n]*$",
                         "- 状态：`" + status + "`", txt,
                         count=1, flags=re.MULTILINE)
        if n == 0:
            raise SystemExit("no status placeholder or existing status line found")
    STATUS.write_text(txt, encoding="utf-8")
    print(f"updated {STATUS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
