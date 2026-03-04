#!/bin/bash
# scripts/prepare_datasets.sh

set -e

DATASETS_DIR="./datasets"
mkdir -p "$DATASETS_DIR"

echo "=== 下載 VerilogEval ==="
if [ ! -d "$DATASETS_DIR/verilog-eval" ]; then
    git clone https://github.com/NVlabs/verilog-eval.git "$DATASETS_DIR/verilog-eval"
    echo "✓ VerilogEval 下載完成"
else
    echo "✓ VerilogEval 已存在"
fi

echo ""
echo "=== 資料集準備完成 ==="
echo "資料集位置: $DATASETS_DIR"
