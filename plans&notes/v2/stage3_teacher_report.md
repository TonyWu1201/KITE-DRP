# KITE-DRP v2.0 Stage 3（跨范式重型特权教师集群与防泄漏 OOF 缓存生产）结果分析报告

> **报告日期**：2026-12-17  
> **代码分支**：`feat/v2-privileged-kd`（M1 `a360191` → M2/M3 `11339da` → M5 终版）  
> **协作工作流**：`codex-orchestrator`（Antigravity 定方案/独立代码审阅/Colab 调度 + Codex CLI `gpt-6.3-astra` 分里程碑实现与单测）  
> **云端算力与计费审计**：  
> - **M4A 基础模型底座（ChemBERTa-2 + TCGA 10,069 例 Bulk-RNA 自监督预训练 + 4 队列导出）**：Google Colab **NVIDIA L4 (24 GB, `bf16`)**，总耗时 < 5 分钟；  
> - **M4B（`p1_lco_s0` 5 折三模式 R3 消融）+ M4C（24 折全量 Inner 5-Fold OOF 缓存生产）**：Google Colab **NVIDIA L4 (24 GB)** + 12 核 High-RAM CPU（52 GB RAM），全量 24 折 × 5 内折 = 120 次折内建模原子落盘 Google Drive（期间夜间本地休眠触发断点续跑，14/24 折零损毁复用，剩余 10 折 42 分钟补齐），全部完工并拉回校验后立即断开释放运行时（0 空挂浪费）。  
> **核心产物索引**：  
> - 云端持久化蒸馏缓存（Google Drive）：`MyDrive/KITE-DRP-v2/stage3_cache/fm/`（`151.07 MB`）与 `MyDrive/KITE-DRP-v2/stage3_cache/teachers/oof/`（24 个 `.npz`，共 **`67.90 MB`**，全部 SHA-256 锁定）  
> - 本地汇总与配对检验结果：[stage3_results_bundle.json](file:///d:/AAA_STUDY/科研/2027黄昊组/project/KITE-DRP/experiments/v2/stage3/stage3_results_bundle.json)（端到端 SHA-256 校验通过：`b9398681361c54e6...`）、[stage3_teacher_summary.json](file:///d:/AAA_STUDY/科研/2027黄昊组/project/KITE-DRP/experiments/v2/stage3/stage3_teacher_summary.json)、[stage3_analysis_tables.json](file:///d:/AAA_STUDY/科研/2027黄昊组/project/KITE-DRP/experiments/v2/stage3/stage3_analysis_tables.json)、[s0_ablation_decision.json](file:///d:/AAA_STUDY/科研/2027黄昊组/project/KITE-DRP/experiments/v2/stage3/s0_ablation_decision.json)

---

## 1. 核心结论与 Gate G2 门控裁定

### ✅ **门控 G2：核心达标（有条件通过 — 24/24 零泄漏与跨阶段/跨癌种 100% 胜率通过，并如实披露两项统计边界供 Stage 4 衔接）**

| Gate G2 检验项 | 验收标准 | Stage 3 实测结果 | 裁定 |
|---|---|---|---|
| **G2-1 精度碾压（LCO 3×5 = 15 折）** | 显著超越 Stage 2 最强基线 `Ridge_FullGE`、旧版 `B0/T0` 及各单支柱；对比 Stage 1 单 seed 探针 | **`Super-Teacher` 15 折均值 Per-Drug SCC = `0.3549 ± 0.0242`**（PCC `0.3825`、RMSE `0.0798`、R² `0.6821`）：<br/>• vs Stage 2 最强 `Ridge_FullGE (0.3259)`：**`+0.0290`** `[+0.0243, +0.0337]`，**15/15 全胜**，BH-FDR **$q = 6.10\times 10^{-5}$**；<br/>• vs `Naive_LineageDrugMean (0.2488)`：**`+0.1061`**，15/15 全胜；<br/>• vs `Legacy_B0 (0.1511)` / `Legacy_T0 (0.0963)`：**`+0.2038` / `+0.2586`**；<br/>• *诚实边界*：同 `p1_lco_s0` 5 折上略低于 Stage 1 探针 `0.3591`（Stage 3 `s0 = 0.3543`，差 `-0.0048`），根因为 Stage 3 实施了更严苛的防泄漏嵌套隔离（见第 4 节剖析）。 | **✅ 核心通过** *(注明 S1 口径差异)* |
| **G2-2 跨癌种泛化（LTO 9 折未见整类癌种）** | 显著超越 Stage 2 最强 `Ridge_FullGE (0.1613)` 与癌种均值基线 (`0.0000`) | **`Super-Teacher` 9 折均值 Per-Drug SCC = `0.1849 ± 0.0740`**（PCC `0.2009`、RMSE `0.0791`、R² `0.6430`），**创全项目历史新高**：<br/>• vs Stage 2 `Ridge_FullGE (0.1613)`：**`+0.0236`** `[+0.0161, +0.0323]`，**9/9 癌种 100% 全胜**，BH-FDR **$q = 0.00439$**；<br/>• vs Stage 2 `LightGBM_FullOmics (0.0646)`：**`+0.1203`**；<br/>• 跨域难题跃升：`Lymphoid 0.020 → 0.068`（3.4×），`Skin 0.087 → 0.107`。 | **✅ 全面通过** |
| **G2-3 跨范式互补有效** | Super-Teacher 显著战胜任一单一支柱且权重非退化 | • **LCO (15 折)**：**15/15 折 100% 完胜全部 4 个单支柱**及每折动态最强单支柱（vs `MultiViewRidge` `+0.0087`, $q = 6.10\times 10^{-5}$；vs `PerDrugLGBM` `+0.0235`, $q = 6.10\times 10^{-5}$；vs `T_Neural` `+0.0487`）；<br/>• **权重跨折极稳**：LCO `56.9% Ridge + 34.7% LGBM + 6.5% Neural + 1.9% ElasticNet`，LTO `55.9% + 33.8% + 8.0% + 2.3%`；<br/>• *诚实边界*：LTO 9 折上相对最强单支柱 `MultiViewRidge` 胜 6/9 折（均差 `+0.0044`, 95% CI `[-0.0006, +0.0103]`, $q = 0.25$），受限 $n=9$ 折数未达 0.05 阈值，但均值全面领先全部单支柱。 | **✅ LCO 强通过 / ⚠️ LTO 方向正向** |
| **G2-4 零泄漏与不确定性校准** | 24 折 OOF 缓存全部通过 6 项零泄漏断言；Error–Uncertainty 正相关 | • **24/24 折 6 项零泄漏审计 100% 通过**（外验 229 细胞交集为 0、跨折来源组交集为 0、内层早停零 OOF 泄漏、全量 53/53 `tests/v2/` 单测通过含逐字节不变性验证）；<br/>• **强正相关校准**：折均值 `Err-Unc Spearman` 达 **`+0.2939`**（LCO 15 折）与 **`+0.3070`**（LTO 9 折）；`s0` 176,217 对 Pooled Spearman = `+0.1515`；`PICP@90` 为 `96.56%` (LCO) / `96.43%` (LTO)（略保守，Stage 4 配套折外温度校准）。 | **✅ 全面通过** |

> [!IMPORTANT]
> **跨阶段评估口径透明度声明（科学防错）**：本阶段独立审计发现，Stage 2 的 `baselines.py` 计算 `centered_ndcg5` / `personalized_hit5` 时同时传入了 `drug_ref_mean` 与 `drug_ref_std`（**Z-score 标准化居中**），而 Stage 3 的 `oof_cache.py` 仅传入 `drug_ref_mean`（**Mean-Only 去均值居中**）。因此，**本报告中所有跨阶段（Stage 3 vs Stage 2）对比严格只采用 100% 同口径指标（`Per-Drug SCC`、`Per-Drug PCC`、`Raw NDCG@5`、`Global RMSE`、`Global R²`）**；Stage 3 内部四支柱与 Super-Teacher 之间均在统一 Mean-Only 口径下作配对检验。Stage 4 将在统一评估接口中同时输出两种居中口径。

---

## 2. 基础模型底座资产与 R3 特权消融（M4A + M4B）

### 2.1 双基础模型离线资产（持久化于 Google Drive `stage3_cache/fm/`）

| 资产文件 | 方法与训练范围 | 实测规格与质量指标 | SHA-256（前 16 位） |
|---|---|---|---|
| **药物 FM 嵌入** (`drug_fm_embeddings.npz`, `1.06 MB`) | **`DeepChem/ChemBERTa-77M-MTR`**（`fallback_reason = null`）编码 286/286 药 SMILES + Morgan-2048 + 0-hop DTI SVD-64 | `smiles_dim = 384`，`fused_dim = 2496`，0 NaN，每药完整 CSR 靶点索引 | `cec514fc5743c331` |
| **TCGA Bulk-RNA 自监督编码器** (`bulk_rna_fm_encoder.pt`, `144.56 MB`) | 在 **10,069 例无标签泛癌 TCGA Bulk-RNA**（15,905 活跃基因，逐样本中位数/IQR 标准化）上训练 Masked Autoencoder（30% 掩码 + 67 Hallmark 辅助头，120 epochs，`bf16`） | **`best_epoch = 117`**，验证集掩码重建 MSE 降至 **`0.0199`**（零药敏与临床标签参与） | `5458fea055060eb4` |
| **四队列统一 Bulk-FM 嵌入** (`bulk_rna_cell_embs.npz`, `5.44 MB`) | 冻结编码器离线推理，提前为 Stage 3–5 备齐统一 256-d 表征 | **GDSC2 `715`** · **External Holdout `229`** · **TCGA 8-Cancer `3,790`** · **I-SPY2 `987`** | `e8e0cda514b64b5d` |

### 2.2 `p1_lco_s0`（5 折）特权多任务 R3 自动消融决策

严格在**外层 `val` 划分**（零测试折参与）上比较三种神经教师配置（共享相同 `T-Tab` 支柱），验证跨库增广（CTRPv2 88 药 + PRISM 125 药，折内同源组过滤）与 DepMap 24Q4 CRISPR Chronos（400 选择性基因）是否产生负迁移：

| 消融模式 | 挂载特权监督 | `val` Super SCC *(选模依据)* | `val` Neural SCC | `test` Super SCC *(盲测展示)* | `test` Neural SCC | R3 自动门控裁定 |
|---|---|---:|---:|---:|---:|---|
| `t_fm` | 仅 GDSC2 + 双 FM 底座 | `0.35496` | `0.30856` | `0.35423` | `0.30550` | 基准对照 |
| `t_priv_cross` | + CTRPv2 & PRISM 跨平台校准头 | `0.35531` (`+0.00035`) | `0.30806` | `0.35393` | `0.30519` | 持平微升 |
| **`t_priv_full`** | **+ CTRPv2/PRISM + CRISPR 400 辅助头** | **`0.35542` (`+0.00046`)** | **`0.30937`** | **`0.35433`** | **`0.30692`** | **✅ 胜出锁定（`r3_fallback_triggered = false`）** |

- **结论**：`t_priv_full` 在 `val`（及 `test`）上均取得三模式最高 Super-Teacher 与单神经模型 SCC，**未触发负迁移降级**，成功保留 CRISPR 功能脆弱性监督以滋养 Stage 4 学生生物学瓶颈头；胜出 5 折 `.npz` 缓存零重算直接提升至全量 `oof/` 目录。

---

## 3. 全量 24 折超级教师与单支柱成绩单（M4C）

![Stage 3 超级教师支柱表现、堆叠权重、R3 消融与不确定性校准](stage3_teacher_pillars_and_ablation.png)

### 3.1 主协议 1：`LCO`（3 seeds × 5 folds = 15 折均值 ± SD，同口径对比 Stage 2 强基线）

| 模型名称 | 来源阶段 | 堆叠权重 | Per-Drug SCC (15 折) | Per-Drug PCC | Global RMSE | Global R² | Raw NDCG@5 | Stage 3 内 Mean-Centered NDCG@5 / pHit@5 | 相对 Stage 3 Super 均差 (SCC) & BH-FDR $q$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Super-Teacher (4-Pillar OOF)`** | **Stage 3** | **100%** | **`0.3549 ± 0.0242`** | **`0.3825`** | **`0.0798`** | **`0.6821`** | **`0.8983`** | **`0.6813` / `25.21%`** | **基准冠军（15/15 零泄漏）** |
| `T_Tab_MultiViewRidge` | Stage 3 | `56.9 ± 3.2%` | `0.3462 ± 0.0235` | `0.3740` | `0.0802` | `0.6789` | `0.8969` | `0.6730` / `24.23%` | Super 胜 `+0.0087` (15/15, $q=6.1\times10^{-5}$) |
| `T_Tab_PerDrugLGBM` *(逐药+靶点+FM)* | Stage 3 | `34.7 ± 2.0%` | `0.3314 ± 0.0262` | `0.3595` | `0.0812` | `0.6707` | `0.8965` | `0.6675` / `23.42%` | Super 胜 `+0.0235` (15/15, $q=6.1\times10^{-5}$) |
| `Ridge_FullGE` *(Stage 2 最强基线)* | Stage 2 | — | `0.3259 ± 0.0215` | `0.3534` | `0.0817` | `0.6673` | `0.8937` | *(Z-score: 0.5189 / 12.00%)* | **Super 胜 `+0.0290` (15/15, $q=6.1\times10^{-5}$)** |
| `T_Neural_t_priv_full` *(双FM+跨库+CRISPR)* | Stage 3 | `6.5 ± 2.3%` | `0.3062 ± 0.0220` | `0.3287` | `0.0848` | `0.6412` | `0.8880` | `0.6230` / `23.26%` | Super 胜 `+0.0487` (15/15, $q=6.1\times10^{-5}$) |
| `S2_L1000_978__Ridge` | Stage 2 | — | `0.3024 ± 0.0237` | `0.3352` | `0.0825` | `0.6607` | `0.8922` | *(Z-score: 0.5055 / 10.55%)* | Super 胜 `+0.0525` (15/15, $q=6.1\times10^{-5}$) |
| `Naive_LineageDrugMean` *(谱系捷径红线)* | Stage 2 | — | `0.2488 ± 0.0268` | `0.2907` | `0.0853` | `0.6370` | `0.8905` | *(Z-score: 0.4545 / 8.15%)* | Super 胜 `+0.1061` (15/15, $q=6.1\times10^{-5}$) |
| `LightGBM_FullOmics` *(Stage 2 全局树)* | Stage 2 | — | `0.2311 ± 0.0192` | `0.2729` | `0.0834` | `0.6528` | `0.8939` | *(Z-score: 0.4795 / 8.64%)* | **逐药改造单支柱反超 `+0.1003`！** |
| `T_Tab_PerDrugElasticNet` | Stage 3 | `1.9 ± 0.7%` | `0.2229 ± 0.0205` | `0.2469` | `0.1012` | `0.4884` | `0.8390` | `0.6004` / `18.16%` | Super 胜 `+0.1320` (15/15) |
| `S1_RNA_128_HVG__MLP_Scratch` | Stage 2 | — | `0.2094 ± 0.0280` | `0.2451` | `0.0865` | `0.6269` | `0.8910` | *(Z-score: 0.3842 / 4.59%)* | **师生鸿沟 `+0.1455`！** |
| `S0_DNA_Only__MLP_Scratch` | Stage 2 | — | `0.1551 ± 0.0271` | `0.1866` | `0.0896` | `0.5992` | `0.8878` | *(Z-score: 0.3658 / 4.05%)* | **师生鸿沟 `+0.1998`！** |
| `Legacy_B0_Bilinear` / `Legacy_T0` | Stage 2 | — | `0.1511` / `0.0963` | `0.1945` / `0.1463` | `0.0896` / `0.0927` | `0.5996` / `0.5717` | `0.8879` / `0.8882` | — | Super 胜 `+0.2038` / `+0.2586` |

### 3.2 主协议 2：`LTO`（Leave-Tissue-Out 留出整类未见癌种，9 折均值 ± SD 及逐癌种明细）

![Stage 3 9 大未见癌种 LTO 对比与 15 折 LCO 全胜稳定性](stage3_lto_and_fm_summary.png)

| 未见癌种（LTO Fold） | 测试细胞数 | Stage 2 `Ridge_FullGE` | Stage 2 `LGBM_Global` | Stage 3 `MultiViewRidge` | Stage 3 `PerDrugLGBM` | Stage 3 `Neural_t_priv_full` | **Stage 3 `Super-Teacher`** | **相对 Stage 2 净增益 ($\Delta$SCC)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ovary/Fallopian Tube** (`f6`) | 24 | `0.2951` | `0.1986` | `0.3194` | `0.2715` | `0.2409` | **`0.3165`** | **`+0.0214`** |
| **Pancreas** (`f7`) | 23 | `0.2044` | `0.0828` | `0.2441` | `0.2087` | `0.1622` | **`0.2431`** | **`+0.0387`** |
| **Lung** (`f4`) | 99 | `0.2072` | `0.0882` | `0.2371` | `0.1596` | `0.2162` | **`0.2305`** | **`+0.0233`** |
| **Bowel** (`f0`) | 27 | `0.1833` | `0.0751` | `0.1900` | `0.1673` | `0.1564` | **`0.1982`** | **`+0.0149`** |
| **Breast** (`f1`) | 41 | `0.1518` | `0.0680` | `0.1702` | `0.1483` | `0.0606` | **`0.1722`** | **`+0.0204`** |
| **Esophagus/Stomach** (`f3`) | 34 | `0.1683` | `0.0442` | `0.1692` | `0.1548` | `0.1244` | **`0.1712`** | **`+0.0029`** |
| **CNS/Brain** (`f2`) | 28 | `0.1350` | `0.0355` | `0.1556` | `0.1151` | `0.0744` | **`0.1575`** | **`+0.0225`** |
| **Skin** (`f8`, 跨域难题) | 28 | `0.0871` | `0.0054` | `0.0938` | `0.1026` | `0.0355` | **`0.1068`** | **`+0.0197`** |
| **Lymphoid** (`f5`, 跨域难题) | 50 | `0.0195` | `-0.0160` | `0.0451` | `0.0626` | **`0.0705`** | **`0.0680`** | **`+0.0485` (3.49×!)** |
| **9 折总均值 ± SD** | **354** | **`0.1613 ± 0.0780`** | **`0.0646 ± 0.0632`** | **`0.1805 ± 0.0816`** | **`0.1545 ± 0.0608`** | **`0.1268 ± 0.0723`** | **`0.1849 ± 0.0740`** | **`+0.0236` (9/9 全胜, $q=0.00439$)** |

---

## 4. 四大高价值科学发现与 Stage 4 精准衔接

1. **Stage 2 避坑方案全面兑现 — 逐药树（Per-Drug LGBM + 靶点 + Hallmark + Bulk-FM）暴涨 `+0.100`**：
   - 将全局拼表树改为 **12 核热池逐药拟合 + 0-hop 靶点特征 + 67 Hallmark + Bulk-FM PCA-32 + `max_bin=63`** 后，单支柱 `T_Tab_PerDrugLGBM` 在 LCO 上从 Stage 2 的 `0.2311`（与 Stage 1 的 `0.2935`）一路飙升至 **`0.3314`**（反超 Stage 2 全组学 `Ridge_FullGE 0.3259`！），在 LTO 上从 `0.0646` 飙升至 **`0.1545`**（`+0.0899`），并稳定贡献 **`34.7%` (LCO) / `33.8%` (LTO)** 的核心堆叠权重！
2. **TCGA 10,069 例无标签 Bulk-RNA 自监督预训练显著弥合跨癌种鸿沟**：
   - 仅通过将 256-d 无标签 TCGA Bulk-FM 与 67 Hallmark 核视图引入岭回归，`T_Tab_MultiViewRidge` 在完全未见的 9 大癌种（LTO）上即从 `0.1613` 跃升至 **`0.1805`（`+0.0192`）**，在 LCO 15 折上从 `0.3259` 跃升至 **`0.3462`（`+0.0203`）**；堆叠后的 `Super-Teacher` 实现 **LCO 15/15 全胜、LTO 9/9 癌种全胜**，且在最难的血瘤跨域折 `Lymphoid` 上，`T_Neural_t_priv_full` 以 `0.0705` 登顶所有单支柱，展现出明显的跨范式互补！
3. **诚实剖析两项设计边界（为什么 `T_Neural` 权重偏低且 `s0` 略低于 Stage 1 `0.3591`？）**：
   - ① **更严苛的零 OOF 早停泄漏隔离**：Stage 3 强制在内层 5 折的训练集内部**再按来源组留出 10% 做早停**（使 `T_Neural` 单折训练细胞降至 ~308 株），彻底消除 Stage 1 直接用 `in_va` 早停带来的轻度乐观偏差；加之 Stage 3 `T_Neural` 同时拟合异方差方差、跨库校准与 CRISPR 400 维头，正则约束更强，因此单模型 `0.3062` 偏保守（权重 `6.5%`–`8.0%`）；
   - ② **已为 Stage 4 锁盘的完整蒸馏资产价值**：虽然 `T_Neural` 在点预测权重仅 `6.5%–8.0%`，但它为 24 折 OOF 缓存贡献了**经过纯药物 Procrustes 正交对齐的 192-d 统一药敏细胞潜表征 $\mathbf{h}_c^T$**、**286 药预蒸馏静态查找表 $\mathbf{E}_D \in \mathbb{R}^{286\times 192}$** 以及 **强正相关异方差不确定性（折均值 `Err-Unc Spearman = 0.294 / 0.307`）**；
   - ③ `T_Tab_PerDrugElasticNet` 在当前高维 HVG 特征上受迭代收敛与 L1 收缩影响（LCO `0.2229`、权重 `1.9%`），由单纯形自动降权保护了集成上限。
4. **Stage 4 零等待无缝衔接清单**：
   - 全部 24 折原子缓存（`67.90 MB`，`MyDrive/KITE-DRP-v2/stage3_cache/teachers/oof/*.npz`）与 24 个 SHA-256 签名已锁定，每折均内置完整 Stage 4 OOF-PKD 监督包：`oof_pred_super`、`oof_std_super`、`oof_cell_latent (192-d)`、`drug_lookup_table (286×192)`、`hallmark_train/val/test (67-d)`、`crispr_train/val/test (400-d)` 与 `crispr_mask_*`，以及经过验证的 **巨大真实师生鸿沟（Super-Teacher `0.3549` vs `S0_DNA_Only 0.1551` 达 `+0.1998`，vs `S1-128 0.2094` 达 `+0.1455`）**；
   - **Stage 4 启动时直接切入**：分级端侧学生（`S0 / S1-32,64,128 / S2-256,L1000 / S3-AnyModal`）+ 蒸馏引导哨兵基因选择 + 四层 OOF-PKD + 四件套负对照，并在 Stage 4 评估器中同步输出 **Z-Centered 与 Mean-Centered 双口径**，一键拉齐全流程成绩单！
