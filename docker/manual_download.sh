#!/bin/bash
# 手動下載模型腳本

set -e

echo "=== 手動下載 Qwen2.5-Coder-32B 模型 ==="
echo ""
echo "這將啟動一個互動式容器，您可以在其中手動下載模型"
echo ""

# 創建 HuggingFace cache volume
docker volume create hf-cache 2>/dev/null || true

echo "啟動容器..."
echo ""
echo "在容器內，您可以使用以下命令："
echo ""
echo "1. 使用 huggingface-cli 下載："
echo "   huggingface-cli download Qwen/Qwen2.5-Coder-32B-Instruct \\"
echo "     --local-dir /models/qwen2.5-coder-32b-instruct"
echo ""
echo "2. 或使用 git clone："
echo "   git clone https://huggingface.co/Qwen/Qwen2.5-Coder-32B-Instruct \\"
echo "     /models/qwen2.5-coder-32b-instruct"
echo ""
echo "3. 下載完成後，使用 exit 退出容器"
echo ""
echo "----------------------------------------"
echo ""

# 啟動互動式容器
docker run -it --rm \
    --gpus all \
    -v hf-cache:/root/.cache/huggingface \
    -v $(pwd)/models:/models \
    -w /models \
    nvcr.io/nvidia/vllm:25.09-py3 \
    bash

echo ""
echo "=== 下載完成 ==="
echo ""
echo "模型已下載到: models/qwen2.5-coder-32b-instruct"
echo ""
echo "要啟動 vLLM 服務，運行："
echo "  docker compose -f docker-compose.nvidia.yml up -d"
echo ""
echo "或使用本地模型："
echo "  docker run -d --gpus all -p 8000:8000 \\"
echo "    -v \$(pwd)/models:/models:ro \\"
echo "    nvcr.io/nvidia/vllm:25.09-py3 \\"
echo "    vllm serve /models/qwen2.5-coder-32b-instruct \\"
echo "    --host 0.0.0.0 --port 8000"
