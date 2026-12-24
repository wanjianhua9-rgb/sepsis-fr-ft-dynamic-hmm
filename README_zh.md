# 感染性休克四象限液体反应性—耐受性状态动态转移与状态分层液体效应

> 投稿 *Critical Care* 论文 **“Dynamic Four-Quadrant Fluid Responsiveness–Tolerance State Transitions and State-Stratified Fluid Effects in Septic Shock: A Three-Database Cross-Continental Hidden Markov and Causal Inference Study”** 的代码、汇总表与发表级图件
> *（MIMIC-IV 3.1 · eICU-CRD 2.0 · SICdb 1.0.8 · 4,618 + 3,439 + 1,139 例 · 97,096 个 6 小时 epoch · 缺失感知高斯 HMM + 交叉拟合 AIPW · MIT）*

![图形摘要](figures/Graphical_Abstract_Illustrated.jpg)

## 研究要点

四个可重复的液体反应性/耐受性状态：**Q1 FR+/FT+**、**Q2 FR+/FT−**（28 天死亡率最高：MIMIC-IV 56.9%、eICU-CRD 47.9%、SICdb 45.0%）、**Q3 FR−/FT+**、**Q4 FR−/FT−**。状态在 72 小时内高度动态，Q2（“淤滞性休克”）一旦形成接近不可逆。以 6 小时内 >500 mL 对比 ≤500 mL 的液体暴露做状态分层 AIPW，各状态 28 天死亡风险差均接近零——液体危害由“患者处于哪个状态”决定，而非单纯由液量决定。

## 仓库中的代码能做什么

| 脚本 | 作用 | 输入 | 输出 |
| :--- | :--- | :--- | :--- |
| `scripts/d2_extract_fr_ft_longitudinal.py` | 构建 12 × 6 小时（0–72 h）epoch（成人单纯感染性休克：24 h 内升压药、ICU ≥24 h） | `$MIMIC_IV_DIR`、`$EICU_CRD_DIR`（PhysioNet 授权） | `derived/` 患者级 epoch 表；`results/d2_strobe_counts.json` |
| `scripts/d2_hmm_causal_analysis_fast.py` | 缺失方差高斯 HMM（K = 2–6，BIC + 熵）、4 状态解码、6 小时转移矩阵、交叉拟合 AIPW（5 折、重叠权重）、阈值敏感性、CVP/感染部位亚组、E 值、IVW/DL 合并 | `derived/*_72h.csv` | `results/Table1`、`TableS1`–`TableS6`、`d2_verified_bundle.json` |
| `scripts/d2_generate_figures_pdf.py` | Figure 1–6、S1–S2（Times New Roman，矢量 PDF + 300 dpi PNG） | `results/d2_verified_bundle.json` | `figures/` |

所有路径由 `scripts/_paths.py` 从环境变量解析（`DERIVED_DIR`、`RESULTS_DIR`、`FIGURES_DIR`、`MIMIC_IV_DIR`、`EICU_CRD_DIR`、`SICDB_DIR`），脚本内无任何本机绝对路径。

**仅存档、本仓库不生成**：投稿版 Figure S3（SICdb 零样本验证 + Q1/Q2 升压药+限制性液体对比）、图形摘要美术稿，以及 Table S7/S8 与投稿版 Table 1/S1–S6，分别保留在 `figures/archive_submitted_v1/` 与 `results/archive_submitted_v1/`。

## 复现核验（2026-12-24）

环境：Python 3.9、pandas 2.3.3、scikit-learn 1.6.1、scipy、matplotlib。抽取阶段未重跑（本地未假定存在授权的 MIMIC/eICU 原始库），分析与绘图阶段用已有 epoch 表实跑。

| 环节 | 结果 |
| :--- | :--- |
| HMM + AIPW 分析 | 约 40 秒跑通，输出 7 张表与 bundle |
| 图件生成 | Figure 1–6、S1、S2（PDF + PNG）全部生成 |
| HMM 选择 K = 4 | 复现 |
| MIMIC-IV 与 eICU-CRD 转移矩阵一致性 | r = 1.000，p = 4.1e-24，复现 |
| 合并 28 天死亡风险差（>500 mL vs ≤500 mL） | Q1 −1.72%、Q2 −0.01%、Q3 −0.55%、Q4 +1.05% |

与投稿表的差异来自分析脚本在投稿后经过修改，而非随机种子：

| 指标 | 投稿版（`archive_submitted_v1/`） | 本代码重跑 |
| :--- | :--- | :--- |
| 进入 Q1 AIPW 的 MIMIC-IV epoch / 患者 | 18,553 / 3,057 | 13,478 / 2,492 |
| 状态切换 ≥1 次比例 | MIMIC 54.1%、eICU 63.6% | MIMIC 48.4%、eICU 59.7% |
| K = 2 时 BIC | 522,807.6 | 522,807.8 |

因此 `results/` 存放的是**代码实际产出**、且图件脚本可直接消费的表；投稿版表格原样保存在 `archive_submitted_v1/` 以便追溯。论文正文数字请引用文章或存档表。

## 目录结构

```text
sepsis-fr-ft-dynamic-hmm/
├── README.md / README_zh.md
├── LICENSE（MIT）、CITATION.cff、requirements.txt
├── run_all.sh（extract | analyse | figures | all）
├── config/paths.example.env
├── scripts/            # _paths.py + 抽取、HMM/因果、绘图
├── results/            # 代码产出的汇总表 + archive_submitted_v1/
└── figures/            # Figure1-6、S1-S2（PDF+PNG）、图形摘要 + archive_submitted_v1/
```

## 快速运行

```bash
pip install -r requirements.txt
cp config/paths.example.env config/paths.env      # 填写本机 PhysioNet 路径
set -a; source config/paths.env; set +a

bash run_all.sh extract     # 72 小时 epoch 抽取（需授权 MIMIC-IV / eICU-CRD）
bash run_all.sh analyse     # HMM + 状态分层 AIPW -> results/
bash run_all.sh figures     # Figure 1-6、S1、S2     -> figures/
```

## 数据合规

MIMIC-IV、eICU-CRD、SICdb 均为 PhysioNet 授权资源。本仓库不含任何患者个体记录：`derived/`、`data/`、`*.parquet`、`*.csv.gz` 及解码后的 epoch 表均已被 `.gitignore` 排除，`results/` 下全部为聚合表或参数 bundle。

## 引用

见 `CITATION.cff`，引用论文时请同时引用本仓库。
