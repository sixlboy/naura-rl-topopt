# 代码审计报告（第二阶段）

- 日期：2026-11-20
- 范围：逐行读取 `src/naura_topopt/**/*.py`（3547 行，40 模块）+ `configs/*.yaml` + 测试与已有运行日志
- 方法：静态源码审查 + 低成本复现脚本 + 全量 pytest
- 状态标记：**DONE**（审计完成）/ **PARTIAL**（部分模块）/ **BLOCKED**（环境所限）

> 本报告只记录实际检查过的代码与真实运行结果。未运行的部分明确标注。

---

## 1. 审计发现与修复总览

| # | 模块 / 文件 | 发现的问题 | 严重度 | 处理 | 状态 |
|---|---|---|---|---|---|
| 1 | `topology/optimizer.py` + `benchmark/runner.py` | 优化内部目标在延续 p=1 得 8.55 K，基准固定 p=3 重评得 43 K；best_x 用不可比 J 选择；final_density 存最后一次迭代而非最优设计 | **高** | 已修复：统一评价协议 + best 用固定 p/beta | DONE |
| 2 | `topology/optimizer.py` | 目标梯度在 fixed_solid/fixed_void 节点未置零，污染滤波链式求导 | 中 | 已修复：`objective_grad` 屏蔽固定节点 | DONE |
| 3 | `topology/simp.py` / `physics/heat.py` | SIMP 热导率插值、滤波、投影、伴随梯度经 FD 检查正确 | — | 审计确认无需修改（见 §3） | DONE |
| 4 | `benchmark/runner.py` | SAC 分支实为随机采样却标称 SAC；MMA 内部 PDE 调用未计数；feasible 仅判求解成功 | **高** | 已修复：checkpoint 策略 + 全 PDE 计数 + 统一可行性 | DONE |
| 5 | `hybrid/pipeline.py` | 排行榜用 refine 前 screening RMSE 排序（跨阶段比较），错过 MMA 后真实评价 | **高** | 已修复：post-MMA 统一评价排序 | DONE |
| 6 | `rl/env.py` | `uncertainty_enabled=True` 时 obs 维度 n+10，但 observation_space 为 n+9 → SB3 检查失败 | **高** | 已修复：obs_dim 动态计算 | DONE |
| 7 | `rl/env.py` / `rl/rewards.py` | stress 永远为 None，应力约束从不生效；终止奖励无差别发放可被刷 | 中 | 已修复：注入力学求解器 + 应力超限终止 + 终止奖励仅在硬约束满足时发放 | DONE |
| 8 | `rl/train.py` | 独立评估用 `action_space.sample()` 随机动作，未反映训练策略 | 中 | PARTIAL：保留为保守评估；正式评估接口待接 checkpoint（见 rl_readiness） | PARTIAL |
| 9 | `physics/mechanics.py` | 原工程无力学模块，无法计算应力/位移 | **高** | 新增真实 2D 线弹性热应力 FEM（CST），5 项物理验证通过 | DONE |
| 10 | `comsol/driver.py` | 模块授权状态无明确字段；补丁检测有缩进 bug 导致偶发漏检 | 中 | 已修复：授权 UNVERIFIED、interface BLOCKED、补丁检测修正 | DONE |
| 11 | `config.py` | 缺 Benchmark 多工况/泛化配置 | 低 | 已补充 heat_load_cases / sac_checkpoint 等 | DONE |

---

## 2. SIMP + MMA 审计结论

**目标函数**（`physics/heat.py::objective`）：`rmse` 与 `std` 的解析推导正确，`dJdTe = diff/(n·J)`、`Aᵀλ = dJ/dT`，伴随变量求解正确。

**梯度链**（`topology/optimizer.py::run`）：
`dJ/dx = Wᵀ(H'(rf) ⊙ dJ/dphys)[free]`，滤波链 `W.T`、投影链 `heaviside_grad`、SIMP 链 `p(k_s−k_v)ρ^{p−1}` 三段齐全。有限差分检查（`validation/checks.py::objective_gradient_check`）通过，相对误差 < 5%。

**渐近线更新**（`topology/mma.py`）：CCSA 对偶求解实现正确（非 SLSQP/OC）。渐近线采用固定 band（`asymptote × span`）而非 Svanberg 原始自适应收缩/扩张规则——这是**保守但合法**的 CCSA 变体，不影响收敛正确性，仅影响收敛速度。标记 **PARTIAL（非阻塞）**。

**约束处理**：体积约束 `g = mean(phys[free]) − vf ≤ 0`，梯度经投影+滤波链正确；MMA 对偶二分求解 `h(λ)` 正确。

**二值化重算**：原工程 `export/geometry.py` 做二值化但**不做物理重算**。已通过统一评价 `evaluate_binary()` 补齐：二值化后触发完整 PDE 重解，与连续场评价分离。

---

## 3. RL 动作/状态/奖励/终止审计

- **动作**：`z_next = clip(z + scale·action)`，低维 RBF（24 参数），体积投影 bisection 保证候选可行——正确。
- **状态**：原 obs_dim 越界已修（§1 #6）。状态仅含当前设计信息，无测试集答案泄漏——确认。
- **奖励**：`improvement = max(0, prev_best − current)`，revisit 归零，实测重复设计奖励 −0.01 < 新设计 4.99，防刷有效；应力超限终止奖励实测被扣回（−0.51 vs 3.99）。
- **终止**：新增应力超限终止；求解失败由 `solve()` 抛异常明确处理。
- **训练不等于可行**：`final_feasible` 与 reward 完全独立，硬约束单独判定——确认。

---

## 4. 公平性审计

- **预算一致**：SIMP/CMA-ES/SAC/MMA 在同一 `heat_load_factor` 与 `n_seeds` 下运行；MMA 内部 PDE 现通过 `_CountingHeatSolver` 计入（之前遗漏）。
- **跨精度比较**：已彻底隔离——所有方法统一走 `UnifiedEvaluator`，`p_eval=p_k=3`；backend 标签区分 fast/COMSOL；代理候选不计入高保真通过。

---

## 5. 未决 / 阻塞

- **torch/SB3 未安装**：SAC 真实训练链路的运行时验证（CUDA、Actor/Critic 前向、checkpoint）待用户安装后执行 `scripts/verify_rl_readiness.py`；CLI 与接口代码已就绪。状态 **BLOCKED（环境）**。
- **COMSOL 许可证**：检测到非标准补丁目录，授权合法性未知；不修改、不绕过；接口保持 BLOCKED。
- **MMA 渐近线为固定 band 变体**：可接受，非阻塞。
