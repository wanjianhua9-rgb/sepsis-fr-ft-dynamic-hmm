# 脓毒性休克动态休克–充血状态与状态分层静脉液体关联

> 投稿 *Critical Care* 论文 **“Dynamic Shock–Congestion States and State-Stratified Intravenous Fluid Associations in Septic Shock: A Hidden Markov and Sequential Target Trial Study”** 的完整可复现代码、汇总结果表与发表级图表仓库
> *（MIMIC-IV v3.1 · eICU-CRD v2.0 [美国 52 家医院] · SICdb v1.0.8 [奥地利萨尔茨堡大学医院] · 共 8,857 例 [4,618 + 3,439 + 800] · 94,447 个 6 小时时段 · 纯瞬时 6 通道缺失值感知前向滤波高斯 HMM + 28 协变量 ATO × 条件 IPCW 序贯目标试验模拟 · MIT 许可）*

作者：陈奕吉、谢迎庆、金家宝、熊世轩、夏亮、万剑华\*（南昌大学第一附属医院消化内科，江西南昌 330006；\*通讯作者 ndyfy07545@ncu.edu.cn）

![图形摘要](figures/Graphical_Abstract_Illustrated.png)

## 核心发现

1. **确定性纯瞬时 6 通道动态分型（`PC1–PC4`）**。把随时间累积的液体平衡从 HMM 发射模型中剔除，改用瞬时 Kotani 去甲肾上腺素等效剂量（`NEE`）与 `log-乳酸`、`MAP`、`log-尿量`、$\mathrm{PaO_2}/\mathrm{FiO_2}$、`CVP` 六个瞬时通道，实现多随机种子完全确定性收敛（**全种子 ARI = `1.000`**，**30 次 Bootstrap 中位 ARI = `0.953`**）。K=4 为最小状态占比仍达 **18.8%**、ARI=1.000 且留出似然最优的最大模型；K=5–6 出现崩塌（ARI `0.823–0.872`，最小占比 `11.4–11.6%`）。据此可实现跨美国 `eICU-CRD` 与欧洲 `SICdb` 的 **100% 冻结外部标化**（不重新拟合、不重新标准化）。
   - 四状态：**PC1** 血管活性药依赖无充血型；**PC2** 充血少尿型；**PC3** 血流动力学缓解/停药型；**PC4** 低血管活性药、前负荷反应、无充血型。
   - 互斥 24 小时 Landmark 院内死亡率在**三个数据库中均严格遵循 PC2 > PC1 > PC4 > PC3**（PC2 40.6%–59.8%；PC1 33.3%–38.1%；PC4 17.1%–19.4%；PC3 10.2%–13.1%），各状态人数之和严格等于队列 *N*。72 小时跨状态转换率分别为 85.3%（`MIMIC-IV`）、75.9%（`eICU-CRD`）、89.4%（`SICdb`）；外部转移矩阵非对角平均绝对误差仅 2.24 pp / 1.74 pp。

2. **跨库可复现的「液体 × 状态」异质性**。在严格窗口后时序分离下（*t−1* 时刻状态与 28 项协调滞后协变量 → *t* 时段内完成的 6 小时纯静脉液体暴露 → ≥6(*t+1*) 时刻结局），重叠权重（ATO × 条件 IPCW）估计的主动液体负荷（`>750` vs `≤750` mL/6 h）呈**双向性**：充血少尿型（PC2）风险更高，低血管活性药无充血型（PC4）更低。PC4 − PC2 差值：院内死亡 **−4.21 pp**（*P* = 0.0017）、ICU 死亡 **−4.24 pp**（*P* = 0.0007）、12 小时后血管活性药升级 **−6.01 pp**（*P* = 0.0150）；全局 3 自由度交互检验 *P* 分别为 0.0131、0.0057、0.0009，均通过 BH-FDR 校正。
   - 剂量分离对比（`>1000` vs `≤500` mL/6 h）方向一致且更强：PC4 − PC2 院内死亡 **−5.22 pp**（*P* = 0.0019）、ICU 死亡 **−4.66 pp**（*P* = 0.0025）、28 天死亡 **−4.95 pp**（*P* = 0.0363，全局 *P* = 0.0331）。

3. **稳健性**。上述状态依赖液体信号在软状态后验概率传播（$\pi_{t-1,k}$）、按活跃小时速率标准化（>125 mL/活跃小时，保留全部 **670** 例窗口内 ICU 死亡）、高确定性后验（≥0.80）、密集监测（≥4/6 通道）以及 100% 可观测零缺失三通道子空间（`MAP`、`log-NEE`、`log-UOP`）中均稳定存在；详见 Table S9、S12–S15。

## 数据来源（不在本仓库分发）

| 数据库 | 版本 | 角色 | 获取方式 |
|---|---|---|---|
| MIMIC-IV | 3.1 | 推导队列（n = 4,618） | PhysioNet 认证访问 |
| eICU-CRD | 2.0 | 外部验证，52 家美国医院（n = 3,439） | PhysioNet 认证访问 |
| SICdb | 1.0.8 | 外部验证，欧洲（n = 800） | PhysioNet / SICdb 认证访问 |

患者级 6 小时时段表、后验概率文件与 STROBE 抽取结果**均不公开**；仓库仅发布聚合统计表与图件。

## 流水线脚本

- `scripts/_paths.py`：所有输入/输出路径的唯一入口（全部走环境变量，无任何硬编码本机路径）。
- `scripts/d2_r1_extract_mimic_eicu.py`、`scripts/d2_r2_extract_sicdb.py`：从原始数据库抽取并做 STROBE 协调，生成 6 小时纵向时段表。
- `scripts/d2_hmm_causal_analysis_fast.py`：A 阶段单 Landmark 状态分层 AIPW 分析（历史脚本；约 40 秒产出存档版 Table S2/S4/S5/S6，须在 r12 之前运行——两者都会写 Table 1 与 Table S3，以 r12 结果为准）。
- `scripts/d2_r12_positive_hte_pipeline.py`：B 阶段主分析——纯瞬时 6 通道 HMM（K=2–6、5 折患者级交叉验证、16 种子与 30 次 Bootstrap ARI、7 项消融、从头拟合与样本外校准）+ 严格窗口后序贯目标试验（ATO × 条件 IPCW，统一 BH-FDR，MIMIC-IV 31 协变量等容量替换分解）。
- `scripts/d2_r12_generate_all_figures.py`：一键生成全部 19 张发表图（图形摘要 + 主图 1–4 + 附图 S1–S14），300 DPI PNG 与矢量 PDF。
- `run_all.sh`：按 `extract → analyse → figures` 顺序执行。

Word 稿件构建脚本未包含在本次发布中；投稿文档中的数值均可由 `results/` 复现。

## 快速开始

```bash
git clone https://github.com/wanjianhua9-rgb/sepsis-fr-ft-dynamic-hmm.git
cd sepsis-fr-ft-dynamic-hmm
python -m pip install -r requirements.txt

cp config/paths.example.env config/paths.env
# 编辑 MIMIC_IV_DIR / EICU_CRD_DIR / SICDB_DIR 后：
set -a; source config/paths.env; set +a

bash run_all.sh all        # 或 extract | analyse | figures
```

患者级中间产物写入 `DERIVED_DIR`（已 gitignore），聚合表写入 `RESULTS_DIR`，图件写入 `FIGURES_DIR`。完整跑通约需 1–3 小时，主要耗时在 HMM 选择（5 折患者级交叉验证、多种子重拟合与 Bootstrap ARI）。`config/paths.env` 切勿提交。

- **端到端已验证。** 在干净的代码环境下，`d2_r12_positive_hte_pipeline.py` 可逐字节复现全部 24 张表，`d2_r12_generate_all_figures.py` 可像素级复现全部 19 张图（2026-12-28 验证，分别耗时 27.5 分钟与 2 分钟）。

## 结果清单

**主要展示项**：Table 1（按互斥 24 小时 Landmark 状态分层的基线特征，N = 8,857）；Table 2（状态分层 ATO × 条件 IPCW 主动液体负荷，`>750` vs `≤750` mL/6 h）；Figure 1 状态发射谱与器官生物标志物；Figure 2 72 小时动态转换；Figure 3 状态分层 ATO 森林图；Figure 4 液体分解与外部验证。

**补充表**（`results/`）：S1、S1b、S2（协调版发射谱）、S3、S3b、S5b、S6（交互检验）、S7、S8、S9/S9a/S9b、S10/S10b、S11b、S12、S13/S13b、S14、S15，以及 `TableS9_Missingness_By_Database.csv`。

以下 **存档表** 仅作可审计保留，不由本仓库流水线生成：
- `TableS2_Emission_Profiles_MIMIC_eICU.csv`、`TableS4_State_Fluid_Effects_AIPW.csv`、`TableS5_Sensitivity_Fluid_Thresholds.csv`、`TableS6_Subgroup_CVP_and_Pulmonary.csv` —— A 阶段（`d2_hmm_causal_analysis_fast.py`）产物，正文已由序贯目标试验各表取代；
- `TableS11_Independent_External_HMM.csv` —— 已废弃的探索性重分析脚本产物，该脚本未随本仓库发布。

**补充图**（`figures/`）：S1 队列筛选与序贯目标试验设计；S2 HMM 模型选择；S3 缺失与保留；S4 72 小时轨迹（eICU-CRD、SICdb）；S5 协变量平衡（Love 图）；S6 状态分层 28 天死亡；S7 IPCW 上限与医院聚类敏感性；S8 非循环生理终点；S9 单 Landmark、权重标准化与等权估计；S10 未校正连续剂量–反应；S11 亚组交互检验；S12 血管活性药限制 vs 自由升级（Q2）；S13 HMM 缺失与累计液体平衡敏感性；S14 外部验证（冻结 vs 从头）。

## 数据与代码可用性

代码：本仓库（MIT）。聚合表与图件：已包含。患者级数据：不可再分发——请在完成所需培训与数据使用协议后，从 PhysioNet 获取 MIMIC-IV 3.1、eICU-CRD 2.0 与 SICdb 1.0.8，再按上述快速开始运行。

## 引用与许可

引用格式见 `CITATION.cff`，请同时引用论文与本研究仓库。许可为 MIT，详见 `LICENSE`。

英文版见 [`README.md`](README.md)。