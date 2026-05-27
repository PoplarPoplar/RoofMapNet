#!/usr/bin/env bash
set -e

# 获取脚本所在目录的父目录，即项目根目录
PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
cd "${PROJECT_ROOT}"

echo "=================================================="
echo "Starting Gongan DOM Inference Test..."
echo "=================================================="
git status

python tools/test_gongan_dom_inference.py \
  --instances-root "/media/liu/my_pssd/program/output/roofer_windows/优化/lod2解耦/gongan_instance_parts_dom_sam_proxy_v1/instances" \
  --output-root "/media/liu/my_pssd/program/output/RoofMapNet/test/dom_test" \
  --instance-ids instance_001 instance_004 instance_009 \
  --config config/config.yaml \
  --checkpoint pretrained_models/roofmapnet.pth \
  --score-thresh 0.1 \
  --devices 0

echo ""
echo "=================================================="
echo "Test finished."
echo "Results: /media/liu/my_pssd/program/output/RoofMapNet/test/dom_test"
echo "=================================================="
git status
