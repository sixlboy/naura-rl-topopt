# 架构与数据流

## 设计表示层次

1. **设计参数 z**（RL 控制，16–32 维）→ RBFField → 全场密度 rho
2. **密度场 rho**（节点，nx×ny）→ SIMP 插值 k(rho) → 热传导 FV 求解 → 温度场 T
3. **温度场 T** → 指标（mean/std/range/rmse）→ 目标 J / 状态 / 奖励
4. **SIMP+MMA** 直接在全场密度上优化（伴随梯度）
5. **混合管线**：SAC 候选(z) → 快速筛选 → MMA 局部细化 → COMSOL 验证

## 热传导离散

节点中心有限体积，界面导热用谐平均 `g = 2·ka·kb/(ka+kb)·A/d`。
组装稀疏矩阵 `A(k)T = b`，Dirichlet 行列消去，边界对流/热流加入 b。
纯绝热且净热源非零会奇异 → DEMO 强制底边 Dirichlet 保证定解。

## 伴随梯度

`J(T)`，令 `Aᵀλ = ∂J/∂T`，则 `∂J/∂k_i = -λᵀ(∂A/∂k_i)T`。
再乘 SIMP `∂k/∂ρ`、投影 `∂H/∂ρf`、滤波 `Wᵀ` 得 `∂J/∂x`。
已用有限差分核对（见 validation 与 tests）。

## MMA

自实现保守可分凸近似（CCSA）：每个变量用上渐近线构造匹配 (f, ∇f) 的凸近似，
单约束对偶用二分求解乘子 λ。不是 SLSQP/L-BFGS-B/OC。

## 后端与数据流标记

`SimulationResult.data_validity` ∈ {demo_fast_solver, comsol_verified, invalid}。
只有 `solver_status == ok` 才可能 feasible；奖励不覆盖硬约束。
COMSOL 用 `design_fingerprint` 做输入哈希，缓存按哈希去重，超时/异常受控。

## 防数据泄漏

代理数据按 `family`（同设计族）分组划分 train/val/test；
归一化统计量只从 train 计算。RL 状态只含当前设计可观测量，不含测试答案。
