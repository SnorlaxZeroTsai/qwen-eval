# Docker 部署指南

## ⭐ 重要更新：GB10 支援

**NVIDIA 官方 vLLM 容器已成功解決 GB10 相容性問題！**

對於 NVIDIA GB10 GPU (Compute Capability 12.1)，請使用 **NVIDIA 官方容器** `nvcr.io/nvidia/vllm:25.09-py3`。

詳細請參考: [NVIDIA-VLLM.md](./NVIDIA-VLLM.md)

---

## 快速開始

### 方法 1: NVIDIA 官方容器 (推薦 - 支援 GB10)

```bash
# 快速測試 (使用小模型 ~3GB)
bash docker/test_nvidia_vllm.sh

# 完整部署 (使用完整模型 ~60GB)
bash docker/start_nvidia_vllm.sh
```

### 方法 2: 使用 Docker Compose

```bash
# 啟動服務
docker compose -f docker-compose.nvidia.yml up -d

# 查看日誌
docker compose -f docker-compose.nvidia.yml logs -f

# 檢查服務狀態
docker compose -f docker-compose.nvidia.yml ps
```

---

## 前置要求

- Docker 已安裝
- NVIDIA Container Toolkit 已配置
- 網絡連接 (用於從 HuggingFace 下載模型)

---

## 驗證服務

```bash
# 檢查健康狀態
curl http://localhost:8000/health

# 測試 API
curl http://localhost:8000/v1/models

# 測試生成
curl -X POST http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model": "Qwen/Qwen2.5-Coder-32B-Instruct", "messages": [{"role": "user", "content": "Hello"}]}'
```

---

## 運行評估

```bash
# 在本地運行評估（連接到 Docker 中的 vLLM）
source venv/bin/activate
python3 evaluate.py --deployment local
```

---

## 手動運行 vLLM 容器

### NVIDIA 官方容器 (推薦)

```bash
docker run -d --gpus all -p 8000:8000 \
    -v hf-cache:/root/.cache/huggingface \
    --name qwen3-vllm \
    nvcr.io/nvidia/vllm:25.09-py3 \
    vllm serve "Qwen/Qwen2.5-Coder-32B-Instruct" \
    --host 0.0.0.0 \
    --port 8000
```

### 社區容器 (可能有 GB10 相容性問題)

⚠️ **不推薦用於 GB10 GPU**

```bash
docker run -d \
    --name qwen3-vllm \
    --gpus all \
    -p 8000:8000 \
    -v $(pwd)/models:/models:ro \
    vllm/vllm-openai:latest \
    --model /models/qwen2.5-coder-32b-instruct \
    --host 0.0.0.0 \
    --port 8000
```

## 常用命令

```bash
# 查看日誌
docker-compose logs -f vllm-server

# 進入容器
docker exec -it qwen3-vllm bash

# 停止服務
docker-compose down

# 重啟服務
docker-compose restart vllm-server

# 查看資源使用
docker stats qwen3-vllm
```

## 故障排除

### GPU 未識別

檢查 NVIDIA Container Toolkit：

```bash
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu20.04 nvidia-smi
```

### 記憶體不足

調整 `gpu-memory-utilization` 參數：

```yaml
command: >
  --model /models/qwen2.5-coder-32b-instruct
  --gpu-memory-utilization 0.8  # 降低到 80%
```

### 端口衝突

修改 docker-compose.yml 中的端口映射：

```yaml
ports:
  - "8001:8000"  # 使用 8001 端口
```

## 性能優化

### 使用多 GPU

修改 `tensor-parallel-size`：

```yaml
command: >
  --model /models/qwen2.5-coder-32b-instruct
  --tensor-parallel-size 2  # 使用 2 個 GPU
```

### 調整批次大小

```yaml
command: >
  --model /models/qwen2.5-coder-32b-instruct
  --max-num-seqs 128  # 減少並行序列數
```

## 監控

### GPU 使用情況

```bash
# 在宿主機上
watch -n 1 nvidia-smi

# 在容器內
docker exec qwen3-vllm nvidia-smi
```

### API 請求統計

訪問 http://localhost:8000/metrics 查看 Prometheus 指標。
