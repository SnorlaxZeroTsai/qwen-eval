#!/bin/bash
# 測試 vLLM Docker 設置（使用小模型）

set -e

echo "=== 測試 vLLM Docker 設置 ==="
echo ""

# 使用測試配置啟動 vLLM
echo "1. 啟動 vLLM 測試服務（使用小模型 opt-125m）..."
docker compose -f docker/docker-compose.test.yml up -d

echo ""
echo "2. 等待服務啟動..."
for i in {1..60}; do
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        echo "✓ vLLM 測試服務已啟動！"
        break
    fi
    echo "   等待中... ($i/60)"
    sleep 2
done

# 測試 API
echo ""
echo "3. 測試 API..."
curl -X POST http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "facebook/opt-125m",
        "messages": [{"role": "user", "content": "Hello, how are you?"}],
        "max_tokens": 50
    }' | python3 -m json.tool

echo ""
echo "=== 測試完成 ==="
echo ""
echo "如果看到上面有正常的回應，表示 vLLM Docker 設置成功！"
echo ""
echo "清理測試容器:"
echo "  docker compose -f docker/docker-compose.test.yml down"
echo ""
echo "下載並使用真實模型:"
echo "  bash docker/download_model.sh"
echo "  bash docker/start_vllm.sh"
