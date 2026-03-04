#!/bin/bash
# NVIDIA vLLM 容器啟動腳本

set -e

echo "=== NVIDIA vLLM 容器啟動腳本 (DGX Spark 優化版) ==="
echo ""

# 檢查 Docker
if ! command -v docker &> /dev/null; then
    echo "✗ Docker 未安裝"
    exit 1
fi

echo "✓ Docker 已安裝: $(docker --version)"

# 檢查 NVIDIA GPU
if ! nvidia-smi &> /dev/null; then
    echo "⚠️  nvidia-smi 未找到"
    echo "   請確認 NVIDIA 驅動已正確安裝"
    exit 1
fi

echo "✓ NVIDIA GPU 已檢測"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || nvidia-smi -L

echo ""
echo "1. 拉取 NVIDIA 官方 vLLM 容器..."
echo "   容器: nvcr.io/nvidia/vllm:25.09-py3"
echo "   來源: NVIDIA NGC (DGX Spark 優化)"
echo ""

docker pull nvcr.io/nvidia/vllm:25.09-py3

echo ""
echo "2. 停止舊容器..."
docker compose -f docker-compose.nvidia.yml down 2>/dev/null || true

echo ""
echo "3. 啟動 vLLM 服務器..."
echo "   模型: Qwen/Qwen2.5-Coder-32B-Instruct"
echo "   這個模型會自動從 HuggingFace 下載"
echo ""

docker compose -f docker-compose.nvidia.yml up -d

echo ""
echo "4. 等待服務啟動 (可能需要幾分鐘下載模型)..."
echo "   模型大小: ~60GB"
echo "   首次下載可能需要 10-30 分鐘"
echo ""

# 等待服務啟動
for i in {1..180}; do
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        echo "✓ vLLM 服務已啟動！"
        break
    fi

    # 每分鐘顯示一次進度
    if [ $((i % 30)) -eq 0 ]; then
        echo "   等待中... ($i/180) - 已經過 $((i/30)) 分鐘"
    fi
    sleep 2
done

# 檢查服務狀態
echo ""
echo "5. 檢查服務狀態..."
docker compose -f docker-compose.nvidia.yml ps

echo ""
echo "=== vLLM 服務啟動完成 ==="
echo ""
echo "服務地址: http://localhost:8000"
echo "模型: Qwen/Qwen2.5-Coder-32B-Instruct"
echo ""
echo "查看日誌:"
echo "  docker compose -f docker-compose.nvidia.yml logs -f"
echo ""
echo "測試 API:"
echo '  curl -X POST http://localhost:8000/v1/chat/completions \'
echo '    -H "Content-Type: application/json" \'
echo "    -d '{"
echo '      "model": "Qwen/Qwen2.5-Coder-32B-Instruct",'
echo '      "messages": [{"role": "user", "content": "Hello, how are you?"}],'
echo '      "max_tokens": 50'
echo "    }'"
echo ""
echo "運行評估:"
echo "  source venv/bin/activate"
echo "  python3 evaluate.py --deployment local"
