# NVIDIA vLLM 容器使用指南

## 🎯 重要發現

**NVIDIA 官方的 vLLM 容器**專為 DGX Spark 優化，應該可以解決 GB10 相容性問題！

### 官方容器信息

- **鏡像**: `nvcr.io/nvidia/vllm:25.09-py3`
- **來源**: [NVIDIA NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/vllm)
- **優化**: 針對 DGX Spark (可能包含 GB10 支援)
- **版本**: 25.09-py3 (2025年9月版本)

---

## 🚀 快速測試

### 1. 使用小模型快速測試

```bash
bash docker/test_nvidia_vllm.sh
```

這會：
1. 拉取 NVIDIA 官方 vLLM 容器
2. 使用小模型 `Qwen/Qwen2.5-Math-1.5B-Instruct` (~3GB)
3. 自動從 HuggingFace 下載模型
4. 啟動服務並測試

**預期輸出**:
- 模型下載進度
- 服務啟動確認
- 數學問題測試結果 (12*17=204)

### 2. 使用完整模型

```bash
bash docker/start_nvidia_vllm.sh
```

這會：
1. 使用完整模型 `Qwen/Qwen2.5-Coder-32B-Instruct` (~60GB)
2. 自動下載並緩存模型
3. 啟動完整的 vLLM 服務

---

## 📋 手動運行方式

### 測試小模型

```bash
docker run -it --gpus all -p 8000:8000 \
    nvcr.io/nvidia/vllm:25.09-py3 \
    vllm serve "Qwen/Qwen2.5-Math-1.5B-Instruct"
```

### 使用完整模型

```bash
docker run -d --gpus all -p 8000:8000 \
    -v $(pwd)/models:/models:ro \
    -v hf-cache:/root/.cache/huggingface \
    --name qwen3-vllm \
    nvcr.io/nvidia/vllm:25.09-py3 \
    vllm serve "Qwen/Qwen2.5-Coder-32B-Instruct" \
    --host 0.0.0.0 \
    --port 8000
```

---

## 🔍 檢查容器日誌

```bash
# 查看實時日誌
docker logs -f qwen3-vllm

# 查看最近 50 行
docker logs --tail 50 qwen3-vllm
```

---

## 🧪 測試 API

### 健康檢查

```bash
curl http://localhost:8000/health
```

### 聊天完成 API

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2.5-Coder-32B-Instruct",
        "messages": [
            {"role": "user", "content": "設計一個 2 輸入 AND 閘"}
        ],
        "max_tokens": 500
    }'
```

### 模型列表

```bash
curl http://localhost:8000/v1/models
```

---

## 📊 運行評估

### 1. 使用本地評估器

```bash
source venv/bin/activate
python3 evaluate.py --deployment local
```

### 2. 快速測試

```bash
source venv/bin/activate
python3 -c "
from evaluators import LocalEvaluator
import yaml

with open('config.yaml') as f:
    config = yaml.safe_load(f)

evaluator = LocalEvaluator(config)
evaluator.load_model()

result = evaluator.generate(
    '設計一個 4-bit 計數器',
    max_tokens=200
)

print(f'輸出: {result.output}')
print(f'延遲: {result.latency:.3f}s')
print(f'輸入 tokens: {result.input_tokens}')
print(f'輸出 tokens: {result.output_tokens}')

evaluator.cleanup()
"
```

---

## 🔄 容器管理

### 查看運行狀態

```bash
docker ps | grep vllm
```

### 停止服務

```bash
docker stop qwen3-vllm
```

### 重啟服務

```bash
docker restart qwen3-vllm
```

### 刪除容器

```bash
docker rm -f qwen3-vllm
```

### 查看資源使用

```bash
docker stats qwen3-vllm
```

### GPU 使用情況

```bash
# 在宿主機
watch -n 1 nvidia-smi

# 在容器內
docker exec qwen3-vllm nvidia-smi
```

---

## 📦 模型管理

### HuggingFace 緩存

模型會自動下載到容器的 `/root/.cache/huggingface`，可以掛載到宿主機：

```bash
docker volume create hf-cache

docker run -d --gpus all -p 8000:8000 \
    -v hf-cache:/root/.cache/huggingface \
    nvcr.io/nvidia/vllm:25.09-py3 \
    vllm serve "Qwen/Qwen2.5-Coder-32B-Instruct"
```

### 預先下載模型

避免每次運行都下載模型：

```bash
# 1. 創建專用容器來下載模型
docker run -it --gpus all \
    -v hf-cache:/root/.cache/huggingface \
    nvcr.io/nvidia/vllm:25.09-py3 \
    bash

# 2. 在容器內使用 huggingface-cli
pip install huggingface-hub
huggingface-cli download Qwen/Qwen2.5-Coder-32B-Instruct \
    --local-dir /models/qwen2.5-coder-32b-instruct
```

---

## ⚡ 性能優化

### GPU 記憶體使用

```bash
--gpu-memory-utilization 0.95
```

### 批次大小

```bash
--max-num-seqs 128
```

### 上下文長度

```bash
--max-model-len 16384
```

### 張量並行

```bash
--tensor-parallel-size 2
```

---

## 🆚 與第三方 vLLM 容器的區別

| 特性 | NVIDIA 官方 | vllm/vllm-openai |
|------|-------------|-----------------|
| 來源 | NVIDIA NGC | vLLM GitHub |
| 優化 | DGX Spark | 通用 |
| GB10 支援 | ✅ 預期更好 | ⚠️ 有問題 |
| 稳定性 | ✅ 企業級 | ⚠️ 社區版 |
| 更新頻率 | 按季度 | 隨時 |

---

## 📚 參考資源

- [NVIDIA NGC vLLM](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/vllm)
- [vLLM 文檔](https://docs.vllm.ai/)
- [Qwen 模型](https://huggingface.co/Qwen)

---

## 💡 常見問題

### Q: 為什麼使用 NVIDIA 官方容器？

A: NVIDIA 官方容器經過優化，對 GB10 等新 GPU 的支援更好。

### Q: 模型下載失敗怎麼辦？

A: 檢查網絡連接，或使用 VPN：
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

### Q: 記憶體不足怎麼辦？

A: 降低 GPU 記憶體使用率：
```bash
--gpu-memory-utilization 0.8
```

### Q: 如何使用本地模型？

A: 掛載本地模型目錄：
```bash
docker run -v $(pwd)/models:/models:ro ...
vllm serve /models/qwen2.5-coder-32b-instruct
```

---

## 🎯 快速開始

```bash
# 1. 快速測試 (推薦)
bash docker/test_nvidia_vllm.sh

# 2. 成功後，使用完整模型
bash docker/start_nvidia_vllm.sh

# 3. 運行評估
source venv/bin/activate
python3 evaluate.py --deployment local
```

**NVIDIA 官方容器應該可以解決 GB10 相容性問題！** 🚀
