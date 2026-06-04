# RoofMapNet Roofline → Roofprint 实验开发记录

记录日期：2026-06-01  
当前分支：`feat/roofline-only-roofprint`

## 1. 项目状态与 Git 记录

项目路径：`/home/liu/code/RoofMapNet`

稳定基线：

- 分支：`feat/dom-pure-inference`
- Commit：`1106467367043fbbb4e0bd6c4868b96c99478bc8`
- Message：`add DOM roofline inference and postprocessing tools`

当前实验分支已有 3 个本地 commit，尚未 push：

| Commit | Message |
|---|---|
| `874ed0b3e2e965fe99e88bd3d491e48af16cafaf` | add roofline-only experimental roofprint pipeline |
| `bc7d9b532d590e2e38e56d826336e9b26f0e79c6` | add mask-guided support-line roofprint refinement |
| `d2b92de43467c2e49c1880354917d0da9de0d6c7` | document roofline roofprint experiments |

新 AI 接手前必须运行：

```bash
cd /home/liu/code/RoofMapNet
git branch --show-current
git status
git log --oneline -5
```

确认当前分支为 `feat/roofline-only-roofprint`，working tree clean。

## 2. 全局约束

- 不使用 `result_0_dom_align.json`。
- 不转换 world 坐标。
- 不修改 Roofer 项目。
- 所有几何计算和 GeoJSON 输出均使用 DOM pixel 坐标 `[x, y]`。
- RoofMapNet 原始内部 lines 是 `[y, x]`，加载后必须转换为 `[x, y]`。
- 输出结果都位于 `/media/liu/my_pssd`，不要提交到 Git。
- 不提交图片、NPZ、GeoJSON、GPKG、权重、data、logs、output 目录。
- 当前默认推荐路线是 mask-guided support-line refinement V2。

## 3. 当前已有路线

### 3.1 Roofline-only：研究路线

流程：

```text
DOM → RoofMapNet roofline → merge / snap / bridge / extend → polygonize → outer envelope scoring → outer footprint selection
```

目录：

- 源码：`roofmapnet/roofline_only/`
- 工具：`tools/roofline_only/`
- README：`tools/roofline_only/README.md`
- 输出：`/media/liu/my_pssd/program/output/RoofMapNet/test/roofline_only_roofprint`

当前结论：可以形成部分闭合结构，但纯 roofline-only 对建筑最外围 roofprint 不稳定，可能出现局部小环、graph disconnected 或 polygonize 失败。保留为研究路线，不作为默认流程。

### 3.2 Mask + Roofline V1：旧 baseline

流程：

```text
DOM/SAM mask → mask polygon → mask 碎边逐条匹配 roofline → 局部平移 → lightweight regularize
```

入口：`tools/mask_roofline_refine/run_mask_roofline_refine.py`

输出：`/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine`

当前结论：V1 可运行，但结果容易继续跟随 mask 毛刺边，roofline 没有真正把 polygon 主边规整成长直线。保留为对比 baseline。

### 3.3 Mask + Roofline V2：当前推荐

流程：

```text
DOM/SAM mask → rough mask polygon → RoofMapNet roofline → score filter → boundary line selection → angle/rho 聚类 → outer support lines → simplified main edges → support-line polygon rebuild → support_refined_roofprint
```

当前推荐入口：

```text
tools/mask_roofline_refine/run_mask_roofline_refine_v2.py
```

核心源码：

- `roofmapnet/mask_roofline_refine/support_line_fit.py`
- `roofmapnet/mask_roofline_refine/support_edge_matching.py`
- `roofmapnet/mask_roofline_refine/support_polygon_refine.py`
- `roofmapnet/mask_roofline_refine/scoring.py`

## 4. V2 默认参数

| 参数 | 默认值 |
|---|---:|
| `--min-roofline-score` | 0.20 |
| `--max-lines` | 300 |
| `--max-boundary-dist` | 15 |
| `--support-angle-bin-size` | 10 |
| `--support-max-line-dist` | 10 |
| `--min-support-count` | 2 |
| `--min-total-support-length` | 20 |
| `--support-max-mean-boundary-dist` | 12 |
| `--min-outer-boundary-score` | 0.35 |
| `--simplify-tolerance` | 3 |
| `--min-main-edge-length` | 15 |
| `--max-snap-dist` | 18 |
| `--max-angle-diff` | 20 |
| `--max-vertex-shift` | 30 |

每条 support line 输出调试属性：`outer_boundary_score`、`mean_boundary_dist`、`mean_mask_ratio`、`support_count`、`total_support_length`、`mean_score`、`source_roofline_ids`。

## 5. 输出目录

| 目录 | 含义 |
|---|---|
| `/media/liu/my_pssd/program/output/RoofMapNet/test/dom_test` | 稳定 DOM 推理与调试输出，不删除。 |
| `/media/liu/my_pssd/program/output/RoofMapNet/test/roofline_only_roofprint` | 路线 1：纯 roofline-only 研究输出。 |
| `/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine` | 路线 2：V1 局部平移旧输出。 |
| `/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine_v2` | 路线 3：当前推荐 V2 support-line 输出。 |

## 6. V2 关键结果文件

每个实例结果目录：

```text
/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine_v2/results/{instance_id}
```

| 文件 | 用途 |
|---|---|
| `mask_roofprint.geojson` | SAM mask 生成的原始 polygon |
| `boundary_roofline_candidates.geojson` | 经过分数和 mask boundary 筛选的 roofline |
| `support_lines.geojson` | roofline 聚类后的长支撑线 |
| `main_edges.geojson` | 简化后的 mask polygon 主边 |
| `support_edge_matches.geojson` | mask 主边到 support line 的匹配结果 |
| `old_edge_refined_roofprint.geojson` | V1 局部平移方法结果，用于对比 |
| `support_refined_roofprint.geojson` | V2 最终 roofprint，当前推荐结果 |
| `mask_roofline_refine_v2_overlay.geojson` | QGIS 综合调试图 |
| `compare_refinement_report.json` | V1 与 V2 对比指标 |

## 7. 数据状态

V2 roofline NPZ 目录：

```text
/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine_v2/batch_rooflines/roofmapnet_outputs/npz
```

当前已对 `instance_001` 至 `instance_010` 完成推理。

Mask 检查统计：

| 状态 | 数量 |
|---|---:|
| valid | 70 |
| invalid | 20 |
| missing | 0 |

`instance_009` 的 default mask 和 retry mask 均为空，当前跳过。

## 8. 已运行样本

| 实例 | Mask | boundary candidates | support lines | main edges | matched main edges | 结论 |
|---|---|---:|---:|---:|---:|---|
| instance_001 | valid | 200 | 10 | 60 | 36 | support refined matched ratio=0.60，alignment score=0.6564，是当前重点检查样例 |
| instance_004 | valid | 72 | 4 | 39 | 2 | alignment score=0.0666，warnings: support line alignment too low / too few main edges matched |
| instance_009 | invalid | - | - | - | - | default 和 retry 均为空，已跳过 |

## 9. QGIS 检查顺序

1. `mask_roofprint.geojson`
2. `boundary_roofline_candidates.geojson`
3. `support_lines.geojson`，建议按 `outer_boundary_score` 降序着色
4. `main_edges.geojson`
5. `support_edge_matches.geojson`
6. `old_edge_refined_roofprint.geojson`
7. `support_refined_roofprint.geojson`
8. `mask_roofline_refine_v2_overlay.geojson`

## 10. 推荐下一步

刷新此前 selected_results 中的 9 个实例，不覆盖旧目录，而是输出到 `selected_results_refreshed`：

```bash
/home/liu/anaconda3/envs/roofer_env/bin/python \
  tools/mask_roofline_refine/run_mask_roofline_refine_v2.py \
  --instance-json "/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine_v2/selected_instances.json" \
  --output-root "/media/liu/my_pssd/program/output/RoofMapNet/test/mask_roofline_refine_v2/selected_results_refreshed"
```

调参方向：

- support lines 太少：降低 `--min-support-count` 或 `--min-total-support-length`。
- polygon 被拉偏：提高 `--min-roofline-score` 或降低 `--max-vertex-shift`。
- 外围线筛选仍不够严格：降低 `--support-max-mean-boundary-dist` 或提高 `--min-outer-boundary-score`。
- 如果 V2 效果明确改善，再考虑将 `support_refined_roofprint.geojson` 作为 Roofer roofprint 前处理候选。

## 11. 新 AI 简短交接 Prompt

```text
你现在在 /home/liu/code/RoofMapNet 项目中工作。
当前分支：feat/roofline-only-roofprint，working tree 应为 clean。不要 push，不要切分支，不要修改 Roofer 项目。
当前推荐路线：tools/mask_roofline_refine/run_mask_roofline_refine_v2.py。
目标：继续优化 mask-guided support-line roofprint refinement。mask polygon 提供闭合粗轮廓，RoofMapNet roofline 经过分数过滤和 boundary 筛选后聚类为 support_lines，用 support_lines 规整 mask main edges，输出 support_refined_roofprint.geojson。
重要原则：不使用 align JSON；不转换 world 坐标；所有几何坐标使用 DOM pixel [x,y]；RoofMapNet 原始 lines 是 [y,x]，读取后必须转 [x,y]；输出都在 /media/liu/my_pssd，不提交输出文件；不自动跑全部 90 个实例；不删除旧实验结果。
```
