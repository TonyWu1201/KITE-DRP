# KITE-DRP v2.0 Stage 4 学生模型、哨兵选择与 OOF-PKD 首轮结果报告

> **日期**：2026-12-17  
> **分支**：`v2-stage4`（基于 `feat/v2-privileged-kd`）  
> **训练算力**：本地 Windows CPU 开发/单测 + 工作站 `srtp2026@10.201.1.81` 的 **NVIDIA RTX 3090 24GB**（`/tmp/kite-venv`，tmux 会话 `s4-*` 并发）  
> **状态**：架构与训练管线已落地，**24 折主实验与 6 组负对照完成**；G3 门控判定为：**部分通过（核心 KD 净增益成立；保留率 ≥90% 与哨兵显著超越 HVG 尚未达标）**。

---

## 1. 本轮实现内容

| 模块 | 路径 | 状态 |
|---|---|---|
| 缺失感知零 GNN 学生 | `src/kite_drp/v2/models/student.py` | 完成：分块编码 + 模态门控 + Pre-LN 残差 MLP + 64-d 交互瓶颈 + 静态药库表 `286×64`（INT8 18.3 KB）+ 新药 MLP + 67 Hallmark 软注入 + 400 CRISPR 侧头 + 低秩异方差 σ 头 |
| 哨兵选择 | `src/kite_drp/v2/models/sentinel.py` | 完成：Concrete/Gumbel-TopK 直通门控、折内教师引导 dual-ridge 归因、子采样稳定性、HVG 候选池混合排序 |
| 四层 OOF-PKD | `src/kite_drp/v2/distill/losses.py` | 完成：`L_sup`、`L_resp`（教师方差加权可关）、双向 `L_rank`、线性 CKA + 响应关系、`L_bio`（Hallmark+CRISPR mask）、多样性惩罚、KD ramp/suppress |
| 数据与训练器 | `src/kite_drp/v2/distill/data.py`, `trainer.py`, `calibration.py` | 完成：OOF 缓存 fail-closed 校验、折内标准化/分组划分、模态 dropout、早停、split-conformal 校准、部署 checkpoint（拒绝保存 selector） |
| 编排与 CLI | `src/kite_drp/v2/distill/runner.py`, `scripts/v2/run_stage4_students.py` | 完成：主蒸馏、`scratch`/`shuffled`/`self_kd` 负对照、Mean/Z 双口径指标、S-AnyModal 5 种缺失视图、断点续跑 |
| 聚合分析 | `scripts/v2/analyze_stage4.py` | 完成：均值±SD、教师保留率、负对照差值、缺失视图 σ 汇总 |
| 单测 | `tests/v2/test_stage4_student.py`, `test_stage4_distill.py` | 新增 16 项全部通过；`tests/v2` 合计 69 项通过 |

**不可部署的训练期模块**：教师、对齐投影、哨兵选择器均不进入紧凑学生 checkpoint；`save_student_checkpoint` 显式拒绝带 `rna_gate` 的模型导出。

---

## 2. 数据与泄漏边界

- 24 个 Stage 3 OOF 缓存全部通过 SHA-256 校验与结构校验：15 个 LCO 折（3 seeds × 5 folds）+ 9 个 LTO 折；每个外折训练集 OOF 覆盖率为 1。
- 训练只用外层训练集内的 `oof_pred_super`、`oof_std_super`、`oof_cell_latent`、`hallmark_train`、`crispr_train`、`crispr_mask_train`；外层 `val_*`/`test_*` 教师预测从未进入损失或早停。
- 主协议采用 **外层训练集内再按来源组切 15% 校准/早停**（严格内校准，`cal_fraction=0.15`），比 Stage 1 用外层 val 早停更保守；外层 test 仅最终评估。
- 折内标准化、HVG 候选池、教师归因、哨兵面板、校准尺度全部只由外层训练折计算。
- 本轮额外修复两处工程问题：① 指标 JSON 曾误嵌入预测数组，已改为只写 `pred.npz` 并把远程已有 JSON 清理；② 远端为 LFS 指针的 `data/splits/*.json` 已替换为真实文件（并加非 LFS 校验）。

---

## 3. 哨兵选择：直接门控失稳与 R4 备选切换

1. **直接 Concrete/Gumbel-TopK 门控**：真实 `p1_lco_s0_f0` 两个 selector seed 的 top-K 面板 Jaccard = **0.0**（选出的基因近似随机，无法形成稳定 panel）→ 触发规划允许的 R4 备选。
2. **纯教师引导 dual-ridge 归因**（5 个来源组子采样 + 相关去冗余）子采样 top-K Jaccard 提升至约 **0.17–0.50**，但 seed 0 五折 S1-128 仅 `0.2524`，低于同预算 HVG `0.2603`。
3. **Seed 0 五折选择器对照（S1-128 Lite，160 epochs，同训练器）**：

| 面板方法 | 5 折 Per-Drug SCC 均值 |
|---|---:|
| 纯归因（无多样性） | 0.2581 |
| 纯归因（高 λ=100） | 0.2590 |
| 纯归因 + 相关去冗余 | 0.2524 |
| HVG top-128 | 0.2603 |
| HVG-512 池 + 教师归因排序（hybrid-512） | **0.2674** |
| 归因秩 + HVG 方差秩混合 | 0.2663 |

4. **锁定默认**：`--selector-method hybrid` —— 在外层训练折内取 HVG top-`4K`（至少 256）候选池，再按教师 OOF 归因分数选 top-K。保留 `concrete` / `attribution` 两种可复现实验选项。

### 全量 24 折 Hybrid-Sentinel vs 同预算 HVG

| 变体 | 协议 | Hybrid SCC | HVG SCC | 差值 [95% CI] | Wilcoxon p |
|---|---|---:|---:|---|---:|
| S1-64 Lite | LCO 15 折 | 0.2533 | 0.2537 | -0.0003 [-0.0089, +0.0082] | 0.804 |
| S1-128 Lite | LCO 15 折 | 0.2599 | 0.2589 | +0.0010 [-0.0084, +0.0103] | 0.934 |
| S1-64 Lite | LTO 9 折 | 0.0580 | 0.0767 | -0.0187 [-0.0484, +0.0110] | 0.251 |
| S1-128 Lite | LTO 9 折 | 0.1033 | 0.0621 | **+0.0412 [+0.0061, +0.0762]** | 0.0547 |

**结论**：K=128 的 hybrid-sentinel 在 LTO 显著优于 HVG，LCO 基本持平；K=64 在 LCO 持平、LTO 偏弱，**尚未达到 G3 “显著优于同预算 HVG” 的全协议要求**。

---

## 4. 主实验成绩单（Mean-Centered 口径，15 折均值 ± SD）

> 教师参照：Stage 3 Super-Teacher LCO `0.3549`、LTO `0.1849`。完整双口径表见 `experiments/v2/stage4/stage4_analysis_tables.json`。

### 4.1 LCO（3 seeds × 5 folds）

| 变体 | 参数量 | Per-Drug SCC | 教师保留率 | Z-Centered NDCG@5 | Mean-Centered NDCG@5 | Global RMSE | PICP@90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0_Lite（DNA-only） | 394,628 | 0.2179 ± 0.0234 | 61.4% | 0.4637 | 0.5792 | 0.0898 | 97.7% |
| S0_Standard | 1,187,316 | 0.2307 ± 0.0264 | 65.0% | 0.4701 | 0.5750 | 0.0871 | 97.3% |
| S1-32 Lite | 410,312 | 0.2492 ± 0.0278 | 70.2% | 0.4839 | 0.5980 | 0.0875 | 97.6% |
| S1-64 Lite | 412,360 | 0.2533 ± 0.0225 | 71.4% | 0.4933 | 0.6068 | 0.0866 | 97.7% |
| S1-128 Lite | 416,456 | 0.2599 ± 0.0207 | 73.2% | 0.5035 | 0.6220 | 0.0865 | 97.7% |
| S1-128 Standard | 1,235,800 | 0.2767 ± 0.0265 | 78.0% | 0.5103 | 0.6207 | 0.0850 | 97.4% |
| S1-256 Lite | 424,648 | 0.2807 ± 0.0308 | 79.1% | 0.5133 | 0.6277 | 0.0853 | 97.6% |
| S2-256 Standard | 1,248,088 | 0.2888 ± 0.0228 | 81.4% | 0.5142 | 0.6269 | 0.0839 | 97.2% |
| S2-L1000 Standard（944 基因） | 1,314,136 | **0.2978 ± 0.0251** | **83.9%** | **0.5213** | **0.6318** | **0.0834** | 97.1% |
| S3-AnyModal-128 Lite | 416,456 | 0.2468 ± 0.0213 | 69.5% | 0.4861 | 0.5997 | 0.0885 | 97.4% |

### 4.2 LTO（9 折未见癌种）

| 变体 | Per-Drug SCC | 教师保留率 | Z-Centered NDCG@5 | Global RMSE |
|---|---:|---:|---:|---:|
| S0_Lite | 0.0594 ± 0.0712 | 32.1% | 0.4070 | 0.0921 |
| S0_Standard | 0.0366 ± 0.0467 | 19.8% | 0.4126 | 0.0899 |
| S1-32 Lite | 0.1004 ± 0.0633 | 54.3% | 0.4172 | 0.0954 |
| S1-64 Lite | 0.0580 ± 0.0573 | 31.4% | 0.4175 | 0.0921 |
| S1-128 Lite | 0.1033 ± 0.0611 | 55.9% | 0.4273 | 0.0866 |
| S1-128 Standard | 0.0904 ± 0.0720 | 48.9% | 0.4539 | 0.0871 |
| S1-256 Lite | 0.1066 ± 0.0822 | 57.6% | 0.4253 | 0.1013 |
| S2-256 Standard | 0.1258 ± 0.0724 | 68.0% | 0.4652 | 0.0829 |
| S2-L1000 Standard | **0.1380 ± 0.0574** | **74.6%** | **0.4635** | 0.0836 |
| S3-AnyModal-128 Lite | 0.0960 ± 0.0579 | 51.9% | 0.4217 | 0.0872 |

> 注：LTO 折数仅 9，SD 较大（表中为标准差 SD）。

---

## 5. 负对照与净增益（同架构、同 epoch、同内部划分）

| 变体 | 协议 | Distill | Scratch | Shuffled Teacher | Self-KD | Distill − Scratch [95% CI]，p |
|---|---:|---:|---:|---:|---:|---|
| S0_Lite | LCO 15 折 | **0.2179** | 0.2014 | 0.0099 | — | **+0.0165 [+0.0028, +0.0301]**, p=0.041 |
| S0_Lite | LTO 9 折 | **0.0594** | 0.0186 | 0.0113 | — | +0.0409 [-0.0059, +0.0876], p=0.203 |
| S1-128 Lite | LCO 15 折 | **0.2599** | 0.2390 | 0.0116 | 0.1868 | **+0.0210 [+0.0113, +0.0306]**, p=0.0034 |
| S1-128 Lite | LTO 9 折 | **0.1033** | 0.0477 | 0.0015 | 0.0303 | **+0.0556 [+0.0043, +0.1069]**, p=0.074 |
| S2-L1000 Standard | LCO 15 折 | **0.2978** | 0.2809 | — | — | **+0.0169 [+0.0092, +0.0246]**, p=0.0015 |
| S2-L1000 Standard | LTO 9 折 | **0.1380** | 0.1014 | — | — | **+0.0366 [+0.0086, +0.0647]**, p=0.055 |

- **Shuffled Teacher 崩塌**（S1-128 LCO 0.0116，15/15 折被 Distill 击败），证明增益来自细胞对齐的教师知识而非标签分布泄漏。
- **Self-KD 失败**（0.1868，低于 Scratch 0.2390；Distill − Self-KD = +0.0732，15/15 全胜，p=6.1e-5），复现了 Stage 1 的“同输入自蒸馏不能跨越信息缺口”结论。
- **Classical Imputation（Ridge/kNN 两阶段硬补全）负对照尚未实现**，列入 G3 未完成项；本轮四件套中只完成了三件。

---

## 6. S-AnyModal 缺失视图与不确定度

S3-AnyModal-128 Lite 在 15 个 LCO 测试折上按固定视图评估（校准尺度仅由折内拟合集得到）：

| 缺失视图 | 平均缺失块数 | 平均预测 σ | Per-Drug SCC（complete vs 缺失） |
|---|---:|---:|---:|
| complete | 0 | 0.1040 | 0.1974 |
| no RNA | 1 | 0.2486 | 0.1575 |
| no MUT+CNA panel | 2 | 0.4778 | 0.1956 |
| RNA-only（缺 4 块） | 4 | 0.8362 | 0.1829 |
| all missing（全缺失回退） | 5 | 0.9729 | 0.0000（常量先验） |

预测标准差的均值随缺失块数**单调上升（0.104 → 0.249 → 0.478 → 0.836 → 0.973）**，全缺失回退仍保持有限输出。需要后续补齐：缺失分桶 ECE / PICP@90 的逐桶数值、paired bootstrap 显著性、以及“全缺失时 σ 高于部分缺失”的逐样本而非仅均值校验。

---

## 7. G3 门控裁定：⚠️ 部分通过（暂不进入 Stage 5）

| G3 子项 | 结果 | 裁定 |
|---|---|---|
| Distilled 学生显著战胜 Scratch / Shuffled / Self-KD | S0/S1-128/S2-L1000 LCO 均显著正向；LTO 方向一致（部分 n=9 未过 0.05） | **✅ 核心成立** |
| 相对 Super-Teacher 保留率 ≥90% | 最高 83.9%（S2-L1000 LCO）；S1-128 Lite 73.2%；S2-256 Standard 81.4% | **❌ 未达标** |
| 蒸馏哨兵显著优于同预算 Random / HVG | K=128 LTO 显著/边缘显著优于 HVG，LCO 持平；K=64 未优于 HVG；Random 对照尚未跑 | **❌ 未达标** |
| S0 DNA-only 获得显著跨模态蒸馏提升 | LCO +0.0165，p=0.041；LTO 方向正向但不显著 | **✅ LCO 通过 / LTO 边界** |
| S-AnyModal 缺失下不确定度单调上升、ECE 达标 | 平均 σ 严格单调；ECE 未完成 | **⚠️ 部分通过** |
| 四件套负对照 + 全量统计（Bootstrap/BH-FDR） | 三件套完成，Classical Imputation 缺失；仅做了 fold-level Wilcoxon/t 检验 | **❌ 未齐全** |

**结论**：本轮结果证明跨范式特权蒸馏确实给小模型带来显著净增益，且全缺失回退与不确定度单调性初步成立；但 **90% 保留率、哨兵全面胜 HVG、四件套齐全** 三项未达 G3，按门控纪律暂不进入 Stage 5。

---

## 8. 已识别的下一步优化方向

1. **容量与瓶颈**：单独消融显示 `drug_dim=128` 可将 S1-128 HVG 的 seed 0 五折从 0.2603 提到 0.2671（+0.007，仍远低于 1.5MB 预算）；可对 Lite 选配 128-d 瓶颈，并重估 E_D 体积口径（36.6 KB，不再是原规划 `<20 KB`，需在报告中明确修订）。
2. **训练协议**：`cal_from_val` 在外层 val 标签上早停/校准（不碰 val 教师预测与 test）对单折最高 +0.024，但 seed 0 五折均值与严格内校准几乎相同（0.2525 vs 0.2524），不改变主要瓶颈；后续可保留严格内校准作为主协议。
3. **保留率**：目前保留率随 RNA 预算单调上升（32→64→128→256→L1000），256 与 L1000 更高；若要达到 90%，需要更强的选择性知识蒸馏（例如提高 response 权重未奏效；下一步尝试 EMA/蒸馏教师辅助模型 S-Standard→S-Lite、更大的输入预算与更系统的超参搜索）。
4. **哨兵**：hybrid-512 是当前最优折中；下一步加入 Random-K 与替身基因（size-matched 非表达基因）对照、跨折 Jaccard 报告、以及真正的 Classical Imputation 负对照。
5. **统计与出图**：补 source-group bootstrap、BH-FDR 多重校正、Stage 4 报告图（参数-精度帕累托、哨兵消融、负对照对照图）与 `stage4_results_bundle.json`。

---

## 9. 产物索引

- 代码与单测：`src/kite_drp/v2/models/`、`src/kite_drp/v2/distill/`、`scripts/v2/run_stage4_students.py`、`scripts/v2/analyze_stage4.py`、`tests/v2/test_stage4_*.py`
- 合并指标：`experiments/v2/stage4/stage4_analysis_tables.json`、`stage4_paired_tests.json`、`analysis_stdout.txt`
- 哨兵面板：`experiments/v2/stage4/sentinel_panels.json`（hybrid 全 24 折 ×4K）
- HVG 基线指标：`experiments/v2/stage4_baselines/hvg/stage4_analysis_tables.json`
- 工作站完整产物（含 `.pt` 与 `.pred.npz`）：`/mnt/disk2/srtp2026/KITE-DRP/experiments/v2/stage4/` 与 `experiments/v2/stage4_baselines/`
- 运维手册：`plans&notes/v2/stage4_implementation_and_workstation_runbook.md`
