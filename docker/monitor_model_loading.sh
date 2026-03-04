#!/bin/bash
# 監控 vLLM 模型載入進度

echo "=== 監控 vLLM 模型載入 ==="
echo "容器: qwen3-vllm-nvidia"
echo "模型: Qwen/Qwen2.5-Coder-32B-Instruct (~60GB)"
echo ""

check_health() {
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        return 0
    else
        return 1
    fi
}

check_gpu() {
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null || echo "N/A"
}

echo "開始監控..."
echo ""

# 每 30 秒檢查一次
for i in {1..120}; do
    echo "[$(date '+%H:%M:%S')] 檢查 #$i"

    # 檢查容器狀態
    CONTAINER_STATUS=$(docker ps --filter "name=qwen3-vllm-nvidia" --format "{{.Status}}")
    if [ -z "$CONTAINER_STATUS" ]; then
        echo "  ❌ 容器未運行"
        break
    fi
    echo "  ✓ 容器狀態: $CONTAINER_STATUS"

    # 檢查 GPU
    GPU_INFO=$(check_gpu)
    echo "  🎮 GPU: $GPU_INFO"

    # 檢查最新日誌
    LATEST_LOG=$(docker logs --tail 5 qwen3-vllm-nvidia 2>&1 | grep -E "(INFO|Loading|Downloading|Error)" | tail -1)
    if [ -n "$LATEST_LOG" ]; then
        echo "  📋 $LATEST_LOG"
    fi

    # 檢查服務健康
    if check_health; then
        echo ""
        echo "🎉 服務已啟動！"
        echo ""
        echo "測試 API:"
        echo "curl http://localhost:8000/health"
        echo ""
        echo "運行評估:"
        echo "source venv/bin/activate"
        echo "python3 evaluate.py --deployment local"
        break
    fi

    echo "  ⏳ 等待服務啟動..."
    echo ""

    # 每 5 分鐘顯示一次經過時間
    if [ $((i % 10)) -eq 0 ]; then
        ELAPSED=$((i * 30 / 60))
        echo "  ⏰ 已經過 $ELAPSED 分鐘"
        echo ""
    fi

    sleep 30
done

echo ""
echo "=== 監控結束 ==="
