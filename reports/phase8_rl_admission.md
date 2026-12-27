# 第八阶段 · 强化学习价值复评

> **DEMO / NOT OFFICIAL**。本报告不训练任何东西；结论是准入判定，不是训练结果。

## 1. 判定：**RL UNNECESSARY**

- SAC 是否授权：**False**
- 判据通过 2/5，未定 0
- 理由：one fixed layout is within 1 K of the per-condition optima in the worst case, so a policy cannot recover a meaningful amount; the cheap 0-PDE rule family is within a few tenths of a kelvin

## 2. 判据（已做尺度无关修订）

| 判据 | 含义 | 判据式 | 实测 | 单位 | 结果 |
|---|---|---|---|---|---|
| C1 | layout headroom far above the numerical noise | max_cross_regret_K / paired_uncertainty_K > 5 | 84.5913 | ratio | PASS |
| C2 | a simple rule does not reproduce the optimum | layout_gain_K / paired_uncertainty_K > 5 in >= half of the conditions AND layout_gain_K / J_s > 0.02 | 0.3333 | fraction of conditions | FAIL |
| C3 | the design domain is thermally active | fraction of design nodes with abs(dJ/drho) > 0.01*max must exceed 0.5 | 0.1395 | fraction of design nodes | FAIL |
| C4 | the optimal layout depends on the load case | mean off-diagonal IoU < 0.9 AND mean off-diagonal regret resolvable (regret/uncertainty > 5) | 0.5285 | mean off-diagonal IoU | PASS |
| C5 | one evaluation is expensive enough to amortise a policy | seconds per solve > 1.0 AND PDE budget per design > 1e3 | 0.0159 | seconds per solve | FAIL |

## 3. 相对第七阶段改了什么，为什么不是「放水」

C2 and C4 were rewritten to be scale-free. C2 used a 5 K absolute threshold calibrated on the v2 problem (hundreds of kelvin); on v4 the whole objective is 1.2-6.2 K, so 5 K was unreachable by construction and the test carried no information. The replacement asks the same physical question - is the gain distinguishable from numerical noise - as a ratio. No threshold was relaxed to obtain a PASS: C5 still fails on the measured solve time, which is tens of milliseconds, not seconds.

关键的诚实性检验：**C5 仍然失败**。求解一次只要 16 ms，策略推理的成本优势根本无从谈起。如果修订后的判据只是为了拿到 PASS，C5 一定会被一起放宽——它没有。

## 4. 任务书列出的八项检查

### Q1 do the per-condition optima differ materially?

- 结论：**YES, but the difference is small on average and large only for the sink-switch pairs**
- 依据：mean off-diagonal IoU 0.528, min 0.000; mean cross-case regret 0.402 K (resolvable: 8.132026986302783)

### Q2 is there a learnable pattern linking condition to layout?

- 结论：**YES, and it is monotone and essentially one-dimensional - so a rule captures it**
- 依据：design centroid tracks the source centroid with r = 0.833 (Pearson) over a span of 4.47 lattice columns; that is a one-parameter law, not a policy

### Q3 can a simple heuristic adapt quickly?

- 结论：**YES - a rule is within a few tenths of a kelvin for free**
- 依据：the 0-PDE rule family reaches the best optimiser within 0.187 K (median, range 0.081-0.623 K) while the optimiser spends ~554 PDE solves

### Q4 does classical optimisation need many PDE solves?

- 结论：**YES, but each solve is so cheap that the total is seconds**
- 依据：554 PDE solves per condition, 3.7 s wall time, at 16 ms per solve

### Q5 is there an effective low-dimensional design space?

- 结论：**PARTLY**
- 依据：7 PCA components explain 90 % of the variation over the 15 optima (651 nodes)

### Q6 does the 24-dim RBF action space (the SAC action space) cover high-performance layouts?

- 结论：**YES - the representation is expressive enough**
- 依据：CMA-ES in that same 24-dim space is within 0.041 K of the best optimiser (median, max 0.624 K)

### Q7 is the training reward identical to the final binary-solid evaluation?

- 结论：**UNVERIFIED**
- 依据：NO for v3 (phase-7 finding: v3 was never wired into an env). For v4 every method in v4-caseopt is scored with the SAME UnifiedEvaluator call on the 1 mm grid, so a reward built from V4Case.evaluate would be consistent by construction - but no v4 environment exists yet, so this is UNVERIFIED.

### Q8 could a learned policy cut the online cost of a new task?

- 结论：**NO - there is almost nothing left to win online**
- 依据：a single fixed layout already costs only 0.205 K mean / 0.806 K worst-case regret against per-condition optima, i.e. the entire value a policy could recover is below 1 K while the classical route costs 3.7 s

## 5. 如果将来要重新评估，什么必须先变

- 设计域必须在热学上真正活跃（当前只有 14.0 % 的设计节点对目标有 1 % 以上的灵敏度），否则大半个动作空间是死的；
- 单次评价必须足够贵（3D 或 COMSOL 后端），否则经典优化 3.7 s 就能给答案；
- 必须存在一个「便宜方法够不到」的工况族，而当前 0-PDE 规则离最优只差 0.19 K（中位数）。

## 6. 图

- `figures/phase8_11_admission.png`
