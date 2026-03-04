#!/bin/bash
# vLLM Docker 啟動腳本

set -e

echo "=== Qwen3-Code-30B vLLM Docker 啟動腳本 ==="

# 檢查模型目錄
if [ ! -d "models/qwen2.5-coder-32b-instruct" ]; then
    echo "⚠️  警告: 模型目錄不存在: models/qwen2.5-coder-32b-instruct"
    echo ""
    echo "請先下載模型："
    echo "  huggingface-cli download qwen/qwen2.5-coder-32b-instruct --local-dir models/qwen2.5-coder-32b-instruct"
    echo ""
    echo "或者使用模擬模式進行測試："
    echo "  python3 quick_test.py"
    echo ""
    exit 1
fi

echo "✓ 模型目錄存在"

# 檢查 Docker
if ! command -v docker &> /dev/null; then
    echo "✗ Docker 未安裝"
    exit 1
fi

echo "✓ Docker 已安裝: $(docker --version)"

# 檢查 NVIDIA Docker
if ! docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu20.04 nvidia-smi &> /dev/null; then
    echo "⚠️  NVIDIA Docker 可能未正確配置"
    echo "   將嘗試啟動服務..."
fi

# 拉取 vLLM 鏡像
echo ""
echo "1. 拉取 vLLM Docker 鏡像..."
docker pull vllm/vllm-openai:latest

# 停止舊容器（如果存在）
echo ""
echo "2. 停止舊容器..."
docker compose down 2>/dev/null || true

# 啟動 vLLM 服務器
echo ""
echo "3. 啟動 vLLM 服務器..."
docker compose up -d vllm-server

# 等待服務啟動
echo ""
echo "4. 等待服務啟動..."
for i in {1..30}; do
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        echo "✓ vLLM 服務已啟動！"
        break
    fi
    echo "   等待中... ($i/30)"
    sleep 2
done

# 檢查服務狀態
echo ""
echo "5. 檢查服務狀態..."
docker compose ps vllm-server

# 測試 API
echo ""
echo "6. 測試 API..."
curl -s http://localhost:8000/v1/models | python3 -m json.tool 2>/dev/null || echo "   API 尚未就緒"

echo ""
echo "=== vLLM 服務啟動完成 ==="
echo ""
echo "服務地址: http://localhost:8000"
echo "查看日誌: docker compose logs -f vllm-server"
echo "停止服務: docker compose down"
echo ""
echo "現在可以運行評估:"
echo "  source venv/bin/activate"
echo "  python3 evaluate.py --deployment local"
