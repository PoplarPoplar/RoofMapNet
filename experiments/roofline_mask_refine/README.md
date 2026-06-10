# Roofline Mask Refine

新的 LoD2 / Roofer 输入 roofprint 优化实验。路线是 mask-first：

```text
legacy/base roofprint
+ edge-wise RoofMapNet replacement
+ synthetic support fallback
+ regularized edge fallback
+ strict polygon validation
```

base polygon 决定边数量、顺序和拓扑。RoofMapNet roofline 只在单条边局部匹配通过硬阈值时替换该 edge。没有可靠 roofline 的边使用保守 synthetic line，第一版 synthetic 默认保持 base edge 的方向和位置。

## 单实例运行

```bash
cd /home/liu/code/RoofMapNet

python experiments/roofline_mask_refine/run_refine_roofprint.py \
  --instance-id instance_001 \
  --instance-dir "/media/liu/my_pssd/program/output/roofer_windows/优化/lod2解耦/gongan_instance_parts_dom_sam_proxy_v1/instances/instance_001" \
  --output-dir "/media/liu/my_pssd/program/output/RoofMapNet/test/roofline_mask/instance_001" \
  --overwrite
```

如果自动搜索不到 RoofMapNet NPZ：

```bash
python experiments/roofline_mask_refine/run_refine_roofprint.py \
  --instance-id instance_001 \
  --instance-dir ".../instances/instance_001" \
  --output-dir "/media/liu/my_pssd/program/output/RoofMapNet/test/roofline_mask/instance_001" \
  --roofline-npz "/path/to/instance_001.npz"
```

## 批量运行

```bash
python experiments/roofline_mask_refine/batch_run.py \
  --instances-root "/media/liu/my_pssd/program/output/roofer_windows/优化/lod2解耦/gongan_instance_parts_dom_sam_proxy_v1/instances" \
  --output-root "/media/liu/my_pssd/program/output/RoofMapNet/test/roofline_mask" \
  --limit 5 \
  --overwrite
```

支持：

```text
--limit
--instance-ids instance_001 instance_004
--overwrite
--skip-existing
--roofline-npz
--npz-dir
```

## 输出文件

每个实例输出：

```text
refined_roofprint.geojson
refined_roofprint.gpkg
refined_roofprint.json
base_roofprint.geojson
edge_supports.json
summary.json
diagnostic_overlay.png
rooflines_all.png
edge_matching.png
support_lines.png
polygon_compare.png
```

GeoJSON/GPKG 中的 roofprint 坐标保持 legacy footprint 的世界 XY；诊断图和 RoofMapNet line 使用 DOM 像素坐标。

## 主要参数

参数集中在 `config.py`：

```text
MAX_ANGLE_DIFF_DEG: edge 与 roofline 方向差阈值
MAX_SNAP_DISTANCE_PX: 法向吸附最大距离
MIN_OVERLAP_RATIO: 投影重叠比例
MIN_LINE_LENGTH_RATIO: roofline 长度相对 edge 的比例
MIN_FINAL_SCORE: 综合评分阈值
MAX_VERTEX_SHIFT_PX: 顶点最大位移
MAX_AREA_CHANGE_RATIO: 面积变化比例
MIN_BASE_IOU: refined 与 base 的 IoU
MIN_EDGE_LENGTH_PX: 最短边
```

## Fallback

1. edge-local roofline 匹配失败：进入 synthetic。
2. synthetic 第一版默认等于 base regularized edge。
3. 相邻 support line 平行：局部回退到 regularized edge。
4. polygon validation 失败：整体回退 base polygon，并在 `summary.json` 记录 `used_global_fallback=true` 和原因。
## Current Main Pipeline

The active route is regularized-base refinement only:



 has been archived as an ablation / failed experiment under:



It is not part of the main CLI. The reason is that raw mask boundaries contain jagged edges and local protrusions, macro-edge segmentation is threshold-sensitive, some corners do not remain reliably 90 degrees, and Roofer needs stable, regular, closed roofprints.

