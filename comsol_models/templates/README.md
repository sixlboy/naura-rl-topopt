# COMSOL 模型模板目录

本目录用于存放可重建的 `.mph` 模板与参数映射说明。

当前状态：**BLOCKED**（本机未安装 COMSOL）。

`../scripts/build_model_mph.py` 提供 MPh 参数化建模入口，但因缺少官方几何，
节点树完整填充标记 `PARTIAL`。取得官方几何/材料/边界后：

1. 用 MPh 或 COMSOL GUI 建立基准模型，保存到此目录（如 `thermal_base.mph`）。
2. 在 `configs/comsol.yaml` 填写 comsol_root、模块需求。
3. 通过 `naura_topopt.comsol.backend.get_backend` 接入 verify/hybrid。

禁止用 DEMO 猜测冒充官方模型。禁止覆盖原始模板 MPH。
