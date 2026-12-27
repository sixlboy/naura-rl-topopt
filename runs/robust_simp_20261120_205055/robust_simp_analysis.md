# 鲁棒 SIMP 三投影分析（DEMO / NOT OFFICIAL）

> 三投影来自同一设计变量场，J_robust = max(eroded, intermediate, dilated)。
> 所有数值为真实 PDE 重解；高保真 COMSOL BLOCKED（授权 UNVERIFIED）。

## 投影阈值与体积顺序

- `eroded`: eta=0.600, 体积分数=0.16340299715265455, J=48.96323672336733
- `intermediate`: eta=0.500, 体积分数=0.24357243632078926, J=31.44098032018152
- `dilated`: eta=0.400, 体积分数=0.3518449619650729, J=15.399320081240806

## 梯度与结果

- 中心有限差分最大相对误差：0.0004
- 鲁棒目标 J_robust：48.9632 K
- 名义分支二值实体统一 RMSE：54.6738 K
- 迭代数：2

阈值顺序验证：eta_eroded > eta_intermediate > eta_dilated，对应 体积 eroded <= intermediate <= dilated。
