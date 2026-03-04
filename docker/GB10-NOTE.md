# vLLM Docker 部署 - NVIDIA GB10 相容性指南

## ⚠️ 重要：NVIDIA GB10 相容性問題

您的 NVIDIA GB10 GPU (ARM64 架構) 存在以下限制：

### 問題說明

- **GPU**: NVIDIA GB10
- **Compute Capability**: 12.1 (sm_121a)
- **PyTorch 支援範圍**: 8.0 - 12.0
- **問題**: vLLM 容器中的 PTXAS 編譯器不支援 sm_121a

### 錯誤訊息
```
ptxas fatal: Value 'sm_121a' is not defined for option 'gpu-name'
```

---

## 解決方案

### 方案 1: 使用 Mock 模式測試框架 ✅ (推薦先用)

**最簡單的方式，驗證框架功能：**

```bash
# 已驗證可用
source venv/bin/activate
python3 quick_test.py
```

這會使用模擬評估器測試框架的所有功能，不需要 GPU。

### 方案 2: 使用舊版 vLLM 鏡像

嘗試使用較舊但可能相容的 vLLM 版本：

```bash
# 使用 v0.5.x 版本（可能相容）
docker pull vllm/vllm-openai:v0.5.5

# 運行容器
docker run --gpus all -p 8000:8000 \
    -v $(pwd)/models:/models:ro \
    vllm/vllm-openai:v0.5.5 \
    --model /models/qwen2.5-coder-32b-instruct \
    --host 0.0.0.0 \
    --port 8000 \
    --enforce-eager
```

### 方案 3: 從源碼構建 vLLM (最完整)

在容器內構建相容 GB10 的 vLLM：

```bash
# 創建建置容器
docker build -t vllm-gb10 -f docker/Dockerfile.vllm .

# 運行自定義 vLLM
docker run --gpus all -p 8000:8000 \
    -v $(pwd)/models:/models:ro \
    vllm-gb10
```

### 方案 4: 使用 Ollama (替代方案)

Ollama 原生支援 ARM64/Linux：

```bash
# 安裝 Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 運行 Qwen 模型
ollama run qwen2.5-coder:32b

# 在本地評估器中使用 Ollama API
# 需要修改 evaluators/local.py 來連接到 Ollama
```

---

## 當前建議

### 立即可用

```bash
# 1. 使用 Mock 模式驗證框架 ✅
source venv/bin/activate
python3 quick_test.py

# 2. 查看生成的報告
cat results/report.md
```

### 如果需要實際 GPU 推理

選項 A: **使用方案 2 (舊版 vLLM)**
```bash
docker pull vllm/vllm-openai:v0.5.5
# ... 見上文
```

選項 B: **使用方案 4 (Ollama)**
```bash
# 最簡單的方式
ollama run qwen2.5-coder:7b
```

選項 C: **等待 vLLM 更新**
- vLLM 正在改進對新 GPU 的支援
- 可以關注 vLLM GitHub 發布

---

## 框架功能狀態

| 組件 | 狀態 | 說明 |
|------|------|------|
| **基礎框架** | ✅ 可用 | Mock 模式已驗證 |
| **測試案例** | ✅ 可用 | 14 個測試案例 |
| **報告生成** | ✅ 可用 | Markdown 報告正常生成 |
| **本地評估器 (vLLM)** | ⚠️ 限制 | 需要 GB10 相容版本 |
| **Bedrock 評估器** | ✅ 可用 | 需要 AWS 憑證 |
| **EC2 評估器** | ✅ 可用 | 需要 AWS 憑證 |
| **並發測試** | ✅ 可用 | 已測試 |

---

## 下一步

### 選項 1: 繼續使用 Mock 模式

框架的所有功能都可以用 Mock 模式測試：

```bash
# 完整評估流程
python3 evaluate.py --deployment mock

# 快速測試
python3 quick_test.py
```

### 選項 2: 使用 Bedrock API

如果配置 AWS 憑證，可以直接使用 Bedrock：

```bash
# 配置 AWS 憑證
aws configure

# 運行評估
python3 evaluate.py --deployment bedrock
```

### 選項 3: 等待 vLLM 支援 GB10

vLLM 團隊正在改進 GPU 支援，可以：
- 關注 [vLLM GitHub](https://github.com/vllm-project/vllm)
- 查看發布說明
- 或使用上述替代方案

---

## 技術細節

### GB10 規格
- **架構**: ARM64 (Grace)
- **GPU**: NVIDIA Blackwell (未發布)
- **CUDA Compute Capability**: 12.1
- **CUDA Version**: 13.0

### 相容性矩陣

| 組件 | 支援狀態 |
|------|----------|
| CUDA 13.0 | ✅ 原生支援 |
| PyTorch (官方) | ⚠️ 限制至 12.0 |
| vLLM (官方容器) | ❌ 不支援 12.1 |
| vLLM (舊版) | ❓ 需要測試 |
| vLLM (源碼構建) | ✅ 可行但耗時 |

---

## 總結

**當前狀態**: 框架功能完整，Mock 模式已驗證可用。

**GPU 問題**: NVIDIA GB10 的 Compute Capability 12.1 超出當前 vLLM 容器的支援範圍。

**推薦方案**:
1. 使用 Mock 模式驗證框架功能 ✅
2. 或使用 Bedrock API 進行實際評估 ✅
3. 或嘗試舊版 vLLM 鏡像 🔄
4. 等待 vLLM 對 GB10 的支援更新 ⏳

需要我協助您嘗試其他方案嗎？
