#!/bin/bash
# 快速測試 NVIDIA vLLM 容器（使用小模型）

set -e

echo "=== 快速測試 NVIDIA vLLM 容器 ==="
echo ""

echo "使用小模型進行快速測試..."
echo "模型: Qwen/Qwen2.5-Math-1.5B-Instruct (~3GB)"
echo "這個模型會自動下載，不需要很長時間"
echo ""

# 運行容器並直接執行 vLLM 命令
docker run -it --gpus all -p 8000:8000 \
    --name vllm-quick-test \
    --rm \
    nvcr.io/nvidia/vllm:25.09-py3 \
    vllm serve "Qwen/Qwen2.5-Math-1.5B-Instruct" \
    --host 0.0.0.0 \
    --port 8000 \
    --dtype auto \
    --gpu-memory-utilization 0.5 &

VLLM_PID=$!
echo "vLLM 容器 PID: $VLLM_PID"

echo ""
echo "等待服務啟動..."
for i in {1..60}; do
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        echo "✓ vLLM 服務已啟動！"
        break
    fi
    echo "   等待中... ($i/60)"
    sleep 2
done

echo ""
echo "測試 API..."
curl -X POST http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "messages": [{"role": "user", "content": "12*17=?"}],
        "max_tokens": 100
    }' | python3 -m json.tool

echo ""
echo "=== 測試完成 ==="
echo ""
echo "如果看到正確答案 (204)，表示 NVIDIA vLLM 容器運行正常！"
echo ""
echo "停止容器: docker stop vllm-quick-test"
echo "使用完整模型: bash docker/start_nvidia_vllm.sh"
