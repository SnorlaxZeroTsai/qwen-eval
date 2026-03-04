# 部署指南

本文檔說明如何在不同環境中部署 Qwen3-Code-30B 評估框架。

## 本地部署

### 硬件要求

- GPU: NVIDIA GPU (支援 CUDA)
- 記憶體: 至少 32GB RAM
- 儲存: 至少 100GB 可用空間

### 軟件要求

- Python 3.10+
- CUDA 11.8+
- Docker (可選)

### 安裝步驟

1. **安裝依賴**

```bash
pip install -r requirements.txt
```

2. **下載模型**

```bash
# 使用 Hugging Face Hub
pip install huggingface_hub
huggingface-cli download qwen/qwen2.5-coder-32b-instruct --local-dir /path/to/models
```

3. **配置 vLLM**

```bash
# 啟動 vLLM 伺服器
python -m vllm.entrypoints.openai.api_server \
    --model /path/to/models \
    --host 127.0.0.1 \
    --port 8000 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.9
```

4. **執行評估**

```bash
python evaluate.py --deployment local
```

## AWS EC2 部署

### 啟動 EC2 實例

1. **選擇實例類型**

推薦的 GPU 實例：
- `p4d.24xlarge` (8x A100 40GB)
- `p5.48xlarge` (8x H100 80GB)

2. **配置安全組**

開放以下端口：
- SSH (22)
- vLLM API (8000)

3. **啟動實例**

```bash
# 使用 AWS CLI
aws ec2 run-instances \
    --image-id ami-xxxxxxxx \
    --instance-type p4d.24xlarge \
    --key-name your-key-pair \
    --security-group-ids sg-xxxxxxxx
```

### 安裝與配置

1. **SSH 連接到實例**

```bash
ssh -i your-key.pem ubuntu@<instance-ip>
```

2. **安裝依賴**

```bash
# 更新系統
sudo apt update && sudo apt upgrade -y

# 安裝 Docker
curl -fsSL https://get.docker.com | sh

# 拉取 vLLM Docker 鏡像
docker pull vllm/vllm-openai:latest
```

3. **啟動 vLLM 容器**

```bash
docker run -d \
    --name vllm-server \
    --gpus all \
    -p 8000:8000 \
    vllm/vllm-openai:latest \
    --model /path/to/model \
    --host 0.0.0.0 \
    --port 8000
```

4. **更新配置**

在 `config.yaml` 中配置 EC2 設置：

```yaml
deployment:
  ec2:
    instance_type: "p4d.24xlarge"
    region: "us-east-1"
    host: "<ec2-public-ip>"
    port: 8000
```

5. **執行評估**

```bash
python evaluate.py --deployment ec2
```

## AWS Bedrock 部署

### 前置要求

1. **AWS 賬戶設置**

```bash
# 安裝 AWS CLI
pip install awscli

# 配置 AWS 憑證
aws configure
```

2. **請求 Bedrock 訪問**

- 在 AWS Console 中導航到 Amazon Bedrock
- 請求訪問 Qwen 模型
- 等待訪問批准

### 配置與使用

1. **更新配置**

```yaml
deployment:
  bedrock:
    region: "us-east-1"
    model_id: "qwen-qwen2.5-coder-32b-instruct"
```

2. **設置環境變量**

```bash
export AWS_REGION="us-east-1"
export AWS_ACCESS_KEY_ID="your-access-key"
export AWS_SECRET_ACCESS_KEY="your-secret-key"
```

3. **執行評估**

```bash
python evaluate.py --deployment bedrock
```

## Docker 部署

### 構建鏡像

```bash
docker build -t qwen3-code-eval .
```

### 運行容器

```bash
docker run -d \
    --name qwen-eval \
    --gpus all \
    -v $(pwd)/config.yaml:/app/config.yaml \
    -v $(pwd)/results:/app/results \
    -p 8000:8000 \
    qwen3-code-eval
```

### 進入容器

```bash
docker exec -it qwen-eval bash
```

## 故障排除

### 常見問題

**Q: vLLM 伺服器無法啟動**

A: 檢查 GPU 驅動和 CUDA 版本：
```bash
nvidia-smi
nvcc --version
```

**Q: 記憶體不足**

A: 調整 `gpu_memory_utilization` 或使用較小的批次大小：
```yaml
deployment:
  local:
    gpu_memory_utilization: 0.8
```

**Q: Bedrock 連接失敗**

A: 驗證 AWS 憑證和區域設置：
```bash
aws sts get-caller-identity
```

### 日誌調試

啟用詳細日誌：

```bash
export PYTHONPATH=.
python evaluate.py --deployment local --verbose
```

## 效能優化

### GPU 配置

```yaml
deployment:
  local:
    tensor_parallel_size: 2  # 多 GPU 並行
    max_model_len: 16384     # 調整最大序列長度
    block_size: 16           # 調整塊大小
```

### 批次配置

```yaml
evaluation:
  test_runs: 20  # 增加測試次數以獲得更準確的結果
```

### 並發配置

```yaml
concurrent_tests:
  levels: [1, 5, 10, 20, 50, 100]  # 添加更多並發級別
  duration: 600  # 延長測試時間
```
