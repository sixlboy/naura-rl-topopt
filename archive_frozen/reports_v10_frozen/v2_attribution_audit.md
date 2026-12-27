# v2 负结果归因审计（只读真实遥测）

> 本文件只读取既有 v1/v2 的 result JSON 与 telemetry.jsonl；不训练、不改物理、不造标签。

## 关键发现

- B: PBRS R-term is zero on >80% of steps; the calibrated interval covers all visited R, so no electrical progress signal remains.
- C: lambda_thermal reaches its configured upper bound while the thermal cost is constant=1 on every confirmed-over-temp design; the dual variable is not differentiating designs.
- C: aux heads receive real masked labels on every update, but the encoder/actor inputs are detached in sac_core.update; there is no shared-encoder gradient conflict by construction.

## 分组汇总（mean 或逐种子值）

| 组 | n | 最佳 R (Ω) | 合法率 | 去重几何 | Phi_R=0 率 | shaping=0 率 | λ_thermal | 热成本 | 接受率 | 回退次数 | PDE | 100V 求解 | 可行 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 3 | 0.0055254 | 0.6985 | 1e+03 | — | — | — | — | 0.699 | 0 | 2e+03 | 2e+01 | 0 |
| B | 3 | 0.0057793 | 0.7057 | 1e+03 | 0.91 | 0.893 | — | — | 0.706 | 0 | 2e+03 | 2e+01 | 0 |
| C | 3 | 0.0043569 | 0.6155 | 1e+03 | 0.866 | 0.916 | 50 | 1 | 0.616 | 0 | 2e+03 | 2e+01 | 0 |
| B_v1 | 3 | 0.0049482 | 0.7625 | 2e+03 | 0.91 | 0.888 | — | — | 0.763 | 0 | 2e+03 | 2e+01 | 0 |
| C_v1 | 3 | 0.0057725 | 0.672 | 1e+03 | 0.866 | 0.904 | 50 | 1 | 0.672 | 0 | 2e+03 | 2e+01 | 0 |

## 逐运行细节

### A

- `sac_full_s0_2000` seed=0：Phi_R mean=—、Phi_R=0 率=None、shaping 绝对值 max=None；λ_thermal max=None、t_hit 去重=0；接受率=0.0、投影修复率=None、近饱和动作率=None；最佳 R 回退=0 次。
- `sac_full_s1_2000` seed=1：Phi_R mean=—、Phi_R=0 率=None、shaping 绝对值 max=None；λ_thermal max=None、t_hit 去重=0；接受率=0.0、投影修复率=None、近饱和动作率=None；最佳 R 回退=0 次。
- `sac_full_s2_2000` seed=2：Phi_R mean=—、Phi_R=0 率=None、shaping 绝对值 max=None；λ_thermal max=None、t_hit 去重=0；接受率=0.0、投影修复率=None、近饱和动作率=None；最佳 R 回退=0 次。

### B

- `sac_pbrs_v2_s0_2000` seed=0：Phi_R mean=-0.01403219、Phi_R=0 率=0.9095、shaping 绝对值 max=0.21686779；λ_thermal max=None、t_hit 去重=6；接受率=0.999、投影修复率=None、近饱和动作率=0.0415；最佳 R 回退=0 次。
- `sac_pbrs_v2_s1_2000` seed=1：Phi_R mean=-0.01200878、Phi_R=0 率=0.871、shaping 绝对值 max=0.33014115；λ_thermal max=None、t_hit 去重=11；接受率=1.0、投影修复率=None、近饱和动作率=0.051458；最佳 R 回退=0 次。
- `sac_pbrs_v2_s2_2000` seed=2：Phi_R mean=-0.02874318、Phi_R=0 率=0.9485、shaping 绝对值 max=0.15251518；λ_thermal max=None、t_hit 去重=10；接受率=1.0、投影修复率=0.03836975、近饱和动作率=0.044083；最佳 R 回退=0 次。

### C

- `sac_physics_v2_s0_2000` seed=0：Phi_R mean=-0.01470611、Phi_R=0 率=0.9105、shaping 绝对值 max=0.21686779；λ_thermal max=50.0、t_hit 去重=6；接受率=0.999、投影修复率=0.02733818、近饱和动作率=0.043042；最佳 R 回退=0 次。
- `sac_physics_v2_s1_2000` seed=1：Phi_R mean=-0.01846917、Phi_R=0 率=0.818455、shaping 绝对值 max=0.33014115；λ_thermal max=50.0、t_hit 去重=6；接受率=1.0、投影修复率=0.01610365、近饱和动作率=0.085501；最佳 R 回退=0 次。
- `sac_physics_v2_s2_2000` seed=2：Phi_R mean=-0.05894412、Phi_R=0 率=0.869、shaping 绝对值 max=0.19661622；λ_thermal max=50.0、t_hit 去重=5；接受率=1.0、投影修复率=0.01882417、近饱和动作率=0.100542；最佳 R 回退=0 次。

### B_v1

- `sac_pbrs_s0_2000` seed=0：Phi_R mean=-0.01403219、Phi_R=0 率=0.9095、shaping 绝对值 max=0.21686779；λ_thermal max=None、t_hit 去重=7；接受率=0.999、投影修复率=None、近饱和动作率=0.040708；最佳 R 回退=0 次。
- `sac_pbrs_s1_2000` seed=1：Phi_R mean=-0.01200878、Phi_R=0 率=0.871、shaping 绝对值 max=0.33014115；λ_thermal max=None、t_hit 去重=14；接受率=1.0、投影修复率=None、近饱和动作率=0.044042；最佳 R 回退=0 次。
- `sac_pbrs_s2_2000` seed=2：Phi_R mean=-0.02874318、Phi_R=0 率=0.9485、shaping 绝对值 max=0.15251518；λ_thermal max=None、t_hit 去重=5；接受率=1.0、投影修复率=None、近饱和动作率=0.043833；最佳 R 回退=0 次。

### C_v1

- `sac_physics_s0_2000` seed=0：Phi_R mean=-0.01470611、Phi_R=0 率=0.9105、shaping 绝对值 max=0.21686779；λ_thermal max=50.0、t_hit 去重=6；接受率=0.999、投影修复率=None、近饱和动作率=0.043667；最佳 R 回退=0 次。
- `sac_physics_s1_2000` seed=1：Phi_R mean=-0.01846455、Phi_R=0 率=0.8185、shaping 绝对值 max=0.33014115；λ_thermal max=50.0、t_hit 去重=10；接受率=1.0、投影修复率=None、近饱和动作率=0.051875；最佳 R 回退=0 次。
- `sac_physics_s2_2000` seed=2：Phi_R mean=-0.05894412、Phi_R=0 率=0.869、shaping 绝对值 max=0.19661622；λ_thermal max=50.0、t_hit 去重=8；接受率=1.0、投影修复率=None、近饱和动作率=0.051958；最佳 R 回退=0 次。

## 边界

Attribution only: no result here is a formal reward, an official feasibility claim, or a substitute for the module-level A/B/C1/C2/C3 training ablation.
