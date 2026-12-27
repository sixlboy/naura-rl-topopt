# 官方赛题核查资料（research/official_problem）

本目录是对 **第十届集创赛"北方华创"企业命题**官方公开材料的原始证据与核查结论。
目的只有一个：**在写第九阶段任何一行代码之前，先把"题目到底要优化什么"用官方原文钉死。**

> 本目录**不修改**工程的任何物理模型、配置或实验结果。它是一个独立的只读证据区。

---

## 一句话结论

官方要优化的是 **一个直径 5 mm、高 15 mm 的实心纯钨圆柱坯料**：两端加 100 V 直流电，靠自身欧姆热升温，向包围它的室温黑体辐射，表面在 2000 K 以上蒸发减薄。
目标：**0–3 µm 波段穿出外接球的净辐射功率最大 + 寿命最长 + 全生命周期平均辐射功率最大（扣自遮挡）**。
约束：**体积严格相等**、**稳态与瞬态温度 < 3000 °C**、**结构整体无碎片**、**电极位置不动**。

历史讨论中的"盘旋/螺旋结构"**不是**初始形貌、**不是**目标形貌、**也不是**优化结果 —— 它是"表面初始起伏（一维正弦型，幅度 200 µm、周期 500 µm）"的**失效机理示意图**。

---

## 目录结构

```
research/official_problem/
├── original/            原始图片（逐字节保存）
│   ├── cdn_002.jpg          赛题正文长图 2266×18417（唯一有内容的图）
│   ├── cdn_001.webp         站头 logo（无内容）
│   ├── cdn_003.png          "报名入口"横幅（无内容）
│   └── cdn_004.webp         页脚 logo（无内容）
├── raw/                 页面 HTML、纯文本、下载清单
│   ├── nd_1010.html
│   ├── nd_1010_text.txt
│   ├── col_120.html         钉钉群号来源页
│   └── page_manifest.json   URL / 尺寸 / SHA256 / 下载时间
├── crops/
│   ├── part_001…019.png     正文 19 段（宽 2266 px 原样，段高 1100，重叠 120）
│   ├── part_020…026.png     横幅 5 段 + 2 张整图
│   └── detail/              24 张示意图与关键表格的原分辨率放大图
├── index/
│   ├── contact_sheet.png    总览缩略图（仅定位，不可读细节）
│   ├── crop_index.json      每张切图的原图精确像素坐标
│   ├── detail_panels.json   示意图的裁切坐标
│   ├── reading_log.md       逐张阅读状态
│   ├── curve_measurement.json  曲线周期/幅度像素测量
│   └── sanity_check.json    几何 / 欧姆 / 蒸发 三组量级自检
├── official_transcription.md   官方原文逐字转录（11 章节 + 16 字段提取）
├── morphology_analysis.md      形貌分析（对象/初始/螺旋/自由度/RL 控制什么）
├── scoring_analysis.md         评分标准逐项分析
├── project_gap_analysis.md     现有八阶段工程偏差审计
├── official_problem_review.html  离线可浏览的核查报告（入口）
├── fetch_official.py        抓取页面与图片（普通 HTTPS GET）
├── crop_official.py         按原始像素切图
├── crop_detail.py           示意图细节裁切
├── measure_curve.py         曲线周期/幅度像素测量
└── sanity_check.py          量级自检
```

---

## 怎么复现

```bash
cd .
E:/Apps/Python312/python.exe research/official_problem/fetch_official.py
E:/Apps/Python312/python.exe research/official_problem/crop_official.py
E:/Apps/Python312/python.exe research/official_problem/crop_detail.py
E:/Apps/Python312/python.exe research/official_problem/measure_curve.py
E:/Apps/Python312/python.exe research/official_problem/sanity_check.py
```

全部为低成本脚本（无训练、无仿真），总耗时 < 1 min。

阅读入口：**直接双击 `official_problem_review.html`**（纯相对路径，离线可看）。

---

## 已取得的官方材料 / 未取得的

| 材料 | 状态 |
|---|---|
| 赛题正文图片（全文 11 章） | ✅ 已取得 |
| 钉钉群号（北方华创：`165455006855`） | ✅ 已取得 |
| 赛题 PDF | ❌ 页面无链接 |
| DOCX / 附件 | ❌ 页面无附件 |
| 几何模型（STEP/STL） | ❌ 无 |
| 独立评分标准文件 | ❌ 评分表仅在图片内 |
| 2026-07-02 评分修订细节 | ❌ 仅在钉钉群内，未取得 |

---

## 三条必须先解决、否则不该开工的事

1. **100 V 与 5×15 mm 实心钨棒不自洽**。按文献 ρ_e(3000 K) ≈ 8.5×10⁻⁷ Ω·m 估算，R ≈ 6.5×10⁻⁴ Ω，100 V 下耗散 ≈ 1.5×10⁷ W，而 3000 °C 全表面辐射仅 ≈ 6.3×10² W，差 **2.5×10⁴ 倍**；要让器件平衡在 3273 K，端电压应约 **0.64 V**。→ 必须向官方确认（回路电压？限流？笔误？）。
2. **评分表版本不明**。官网 7 月 2 日微调过"性能达成度"，细节只在钉钉群。→ 所有分值引用须带 `SCORING_VERSION_UNVERIFIED`。
3. **"迭代 ≤500 次"中"一次"未定义**。这直接决定 500 次预算能否装下 RL（通常需 10⁴ 次交互）。→ 不问清楚，RL 的可行性判断没有意义。

---

## 与现有工程的关系

现有八阶段工程（v4：二维平板 + 三热源 + 双 Robin 冷板 + 温升最小）与本赛题**不是同一个物理问题**。
可迁移的是**工程底座**（模块化、审计体系、CLI、137 项单测、统一评价协议、报告生成器）；
必须替换的是**物理内核与目标**（`grep -ri "radiation|stefan|view factor|evaporat|joule" src/` 命中 0）。

详见 `project_gap_analysis.md`（20 项 KEEP / ADAPT / REPLACE / UNKNOWN）。

---

## 引用规范

引用本目录任何结论时，请带上：

- 原图定位：`〔part_0XX，原图 y≈a–b〕`
- 材料等级：`OFFICIAL_SOURCE_READ`（不是 `DEMO`）
- 若涉及评分分值：追加 `SCORING_VERSION_UNVERIFIED`
- 若涉及 100 V 工况下的数值：追加 `OPERATING_POINT_UNVERIFIED`
