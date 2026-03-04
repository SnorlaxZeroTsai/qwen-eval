#!/bin/bash
# 模型下載腳本

set -e

echo "=== Qwen2.5-Coder-32B 模型下載指南 ==="
echo ""

# 檢查 huggingface-cli
if ! command -v huggingface-cli &> /dev/null; then
    echo "安裝 huggingface-hub..."
    pip3 install -U huggingface-hub
fi

echo "模型下載選項:"
echo ""
echo "選項 1: 使用 huggingface-cli (推薦)"
echo "  huggingface-cli download qwen/qwen2.5-coder-32b-instruct \\"
echo "    --local-dir models/qwen2.5-coder-32b-instruct \\"
echo "    --local-dir-use-symlinks False"
echo ""
echo "選項 2: 使用 git-lfs"
echo "  git clone https://huggingface.co/qwen/qwen2.5-coder-32b-instruct models/qwen2.5-coder-32b-instruct"
echo ""
echo "選項 3: 從 ModelScope 下載 (中國用戶)"
echo "  python3 scripts/download_model.py"
echo ""
echo "選項 4: 使用較小的測試模型"
echo "  huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct \\"
echo "    --local-dir models/qwen2.5-coder-7b-instruct"
echo ""

# 詢問是否要下載
read -p "是否要現在下載 Qwen2.5-Coder-32B 模型？(y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    mkdir -p models

    echo "開始下載模型..."
    echo "注意: 這個模型約 60GB，下載可能需要一些時間"
    echo ""

    huggingface-cli download qwen/qwen2.5-coder-32b-instruct \
        --local-dir models/qwen2.5-coder-32b-instruct \
        --local-dir-use-symlinks False

    echo ""
    echo "✓ 模型下載完成！"
    echo ""
    echo "模型位置: models/qwen2.5-coder-32b-instruct"
    ls -lh models/qwen2.5-coder-32b-instruct/
else
    echo ""
    echo "跳過模型下載"
    echo ""
    echo "您可以稍後手動下載模型，然後運行:"
    echo "  bash docker/start_vllm.sh"
fi
