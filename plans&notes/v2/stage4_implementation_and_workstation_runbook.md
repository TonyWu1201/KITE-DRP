# Stage 4 学生模型实现与 RTX 3090 工作站运行手册

> 分支：`v2-stage4`。实现状态：代码与单测已落地；真实 LCO/LTO 训练等待 Stage 3 OOF 缓存与 v2 参考基因面板放入本机/工作站。

## 1. 已实现模块

| 模块 | 位置 | 说明 |
|---|---|---|
| 学生模型 | `src/kite_drp/v2/models/student.py` | 缺失感知分块编码、Pre-LN 残差 MLP、64-d 药敏瓶颈、`E_D` 静态药库表（286×64 INT8=18.3KB）、新药 MLP、67 维 Hallmark 软瓶颈、400 维 CRISPR 侧读头、低秩异方差 σ 头 |
| 哨兵选择 | `src/kite_drp/v2/models/sentinel.py` | 精确 K 的 Concrete/Gumbel-TopK 直通门控、跨 seed panel 聚合、Jaccard 稳定性、HVG/Random/先验面板基线 |
| 四层损失 | `src/kite_drp/v2/distill/losses.py` | `L_sup`、`L_resp`、双向 `L_rank`、CKA `L_rep` + 细胞响应关系 `L_rel`、`L_bio`、多样性惩罚与 KD ramp/suppress |
| 防泄漏数据适配 | `src/kite_drp/v2/distill/data.py` | OOF `.npz` fail-closed 校验、外层训练集内来源组划分、折内标准化、块级缺失/模态 dropout、OOF targets 切片 |
| 训练器 | `src/kite_drp/v2/distill/trainer.py` | 早停、折内 conformal 校准、预测、部署 checkpoint（拒绝保存带 selector 的模型） |
| 流程编排 | `src/kite_drp/v2/distill/runner.py` | 哨兵选择阶段、主蒸馏/`scratch`/`self_kd`/`shuffled` 负对照、双口径评估、S-AnyModal 缺失视图 |
| CLI | `scripts/v2/run_stage4_students.py` | `--stage sentinel` / `train`，断点续跑、原子写盘、汇总 |
| 配置 | `configs/v2/stage4/students.yaml` | 默认容量、损失、训练与哨兵超参 |
| 单测 | `tests/v2/test_stage4_student.py`、`tests/v2/test_stage4_distill.py` | 参数预算、缺失单调性、梯度、OOF 校验、负对照、哨兵选择等 16 项测试 |

## 2. 真实训练前必须补齐的数据

放到本机对应目录（或直接同步到工作站同名相对路径）：

1. `experiments/v2/stage3/oof/*.npz`：24 个 Stage 3 OOF 缓存（15 LCO + 9 LTO）。
2. `data/processed/v2/reference_gene_panels.json`：L1000 / OncoKB 等参考面板。
3. 建议同时放入：`data/processed/v2/hallmark_pathways.npz`、`data/processed/v2/crispr_chronos.npz`。

本机已有并需要一起同步到工作站的底座：`data/processed/teacher_inputs.npz`、`teacher_pairs.parquet`、`drug_features.npz`、`student_inputs/` 以及 `configs/v2/stage2_meta/`、`configs/v2/stage3_meta/`。

## 3. 工作站连接与同步

- 工作站：`srtp2026@10.201.1.81`，RTX 3090 24GB，`uv 0.11.29` 可用。
- 已配置本机 ed25519 公钥免密；工作目录规划：`/mnt/disk2/srtp2026/KITE-DRP`。
- 同步建议（本机 Git Bash 或 PowerShell 的 rsync）：同步仓库（排除 `.git` 可选）、`data/processed`、`configs`、`experiments/v2/stage3/oof`。
- 训练使用远端 `tmux` 会话，例如 `tmux new -s kite-stage4`，避免 SSH 断开影响。

## 4. 远端训练命令

```bash
cd /mnt/disk2/srtp2026/KITE-DRP
# 工作站使用 /tmp/kite-venv（已通过代理 10.208.144.75:7890 完成 uv sync --extra train）
tmux new -s kite-stage4
/tmp/kite-venv/bin/python scripts/v2/run_stage4_students.py --stage sentinel --selector-method attribution --device cuda --resume
/tmp/kite-venv/bin/python scripts/v2/run_stage4_students.py --stage train --device cuda --variants S0_Lite S1_64_Lite S1_128_Lite S2_256_Lite S0_Standard S1_128_Standard S2_256_Standard S2_L1000_Standard S3_AnyModal_128_Lite --resume
```

> **哨兵方法切换（R4 预案触发）**：直接 Concrete/Gumbel-TopK 门控在真实 `p1_lco_s0_f0` 上两个 selector seed 的 top-K 集合 Jaccard=0（选出的基因近似随机、且无法稳定优于 HVG）。已保留 `--selector-method concrete` 代码与测试；随后在 seed 0 五折上比较了纯归因、去冗余归因、不同岭系数与 HVG 候选池混合方案：纯归因+去冗余 0.2524、纯归因 0.2581、纯 HVG-128 0.2603、**HVG 4K 候选池 + 教师归因排序（hybrid，K=128 时池=512）0.2674**。最终默认锁定 `--selector-method hybrid`（候选池与归因统计均严格折内）；仍如实披露这是两阶段归因与无监督方差预筛的混合备选，而非原计划的端到端可微门控。

负对照示例（同架构/同 epoch/同内部划分）：

```bash
/tmp/kite-venv/bin/python scripts/v2/run_stage4_students.py --stage train --device cuda --control scratch --variants S0_Lite S1_128_Lite --resume
/tmp/kite-venv/bin/python scripts/v2/run_stage4_students.py --stage train --device cuda --control shuffled --variants S1_128_Lite --resume
/tmp/kite-venv/bin/python scripts/v2/run_stage4_students.py --stage train --device cuda --control self_kd --variants S1_128_Lite --resume
```

同预算哨兵基线：`--panel-source random|hvg|l1000_topk|oncokb_topk`（后两者需 `reference_gene_panels.json`）。

## 5. 单测与门控

```bash
uv run python -m pytest tests/v2 -q
uv run ruff check src/kite_drp/v2/models src/kite_drp/v2/distill scripts/v2/run_stage4_students.py
```

当前本机结果：`tests/v2` 69 项全通过（含 Stage 4 新增 16 项）；ruff 通过。
