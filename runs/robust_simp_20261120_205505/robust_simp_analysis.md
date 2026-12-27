# 鲁棒 SIMP 三投影分析（DEMO / NOT OFFICIAL）

> 三投影来自同一设计变量场，J_robust = max(eroded, intermediate, dilated)。
> 所有数值为真实 PDE 重解；高保真 COMSOL BLOCKED（授权 UNVERIFIED）。

## 投影阈值与体积顺序

- `eroded`: eta=0.600, 体积分数=0.2665527900230486, J=11.891154826136567
- `intermediate`: eta=0.500, 体积分数=0.345109861871503, J=11.27884518304288
- `dilated`: eta=0.400, 体积分数=0.4242794254703189, J=17.832468449983114

## 梯度与结果

- 中心有限差分最大相对误差：N/A
- 鲁棒目标 J_robust：17.8325 K
- 名义分支二值实体统一 RMSE：43.4276 K
- 迭代数：6

阈值顺序验证：eta_eroded > eta_intermediate > eta_dilated，对应 体积 eroded <= intermediate <= dilated。
