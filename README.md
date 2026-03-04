# Qwen3-Code-30B 部署評估框架

用於比較 Qwen3-Code-30B 模型在三種不同部署方式下的效能表現與成本效益。

## 部署方式

- **Local**: 本地部署 (使用 vLLM 框架)
- **EC2**: AWS EC2 部署 (vLLM + GPU 實例)
- **Bedrock**: AWS Bedrock API

## 功能特色

- 📊 **效能評估**: 延遲、吞吐量、並發能力測試
- 💰 **成本分析**: 三種部署方式的成本比較
- 📈 **可視化報告**: 自動生成 Markdown 格式的評估報告
- 🔧 **模組化設計**: 易於擴展和自定義
- 🧪 **測試案例管理**: 支援多種長度和類別的測試案例

## 快速開始

### 安裝

```bash
# 克隆專案
git clone <repository-url>
cd qwen3-code-eval

# 安裝依賴
pip install -r requirements.txt
```

### 配置

編輯 `config.yaml` 文件以配置模型路徑、評估參數等：

```yaml
model:
  name: "qwen-qwen2.5-coder-32b-instruct"
  local_path: "/path/to/local/model"

evaluation:
  warmup_runs: 3
  test_runs: 10
  max_tokens: 512
  temperature: 0.7

deployment:
  local:
    framework: "vllm"
    tensor_parallel_size: 1
    gpu_memory_utilization: 0.9
    dtype: "bfloat16"
```

### 準備測試案例

```bash
# 下載 VerilogEval 資料集 (可選)
bash scripts/prepare_datasets.sh

# 生成範例測試案例
python scripts/extract_test_cases.py

# 驗證測試案例
python scripts/validate_datasets.py
```

### 執行評估

```bash
# 評估單一部署方式
python evaluate.py --deployment local

# 評估所有部署方式
python evaluate.py --deployment all

# 指定測試案例目錄
python evaluate.py --deployment bedrock --test-cases test_cases/hdl/short/

# 使用自定義配置文件
python evaluate.py --config my_config.yaml
```

## 專案結構

```
qwen3-code-eval/
├── evaluate.py              # 主評估腳本
├── config.yaml              # 配置檔案
├── requirements.txt         # Python 依賴
├── evaluators/              # 評估器實作
│   ├── base.py             # 基礎評估器抽象類別
│   ├── metrics.py          # 效能與成本指標
│   ├── local.py            # 本地評估器
│   ├── bedrock.py          # AWS Bedrock 評估器
│   ├── ec2.py              # AWS EC2 評估器
│   ├── concurrent_tester.py # 並發測試框架
│   ├── test_cases.py       # 測試案例載入器
│   └── reporter.py         # 報告生成器
├── scripts/                 # 工具腳本
│   ├── prepare_datasets.sh # 資料集下載
│   ├── extract_test_cases.py # 測試案例提取
│   └── validate_datasets.py  # 測試案例驗證
├── test_cases/              # 測試案例
│   └── hdl/
│       ├── short/          # 短測試案例
│       ├── medium/         # 中等測試案例
│       └── long/           # 長測試案例
├── tests/                   # 單元測試
└── results/                 # 結果輸出
    ├── report.md           # Markdown 報告
    └── raw/                # JSON 原始數據
```

## 配置說明

### 模型配置

```yaml
model:
  name: "模型名稱"
  local_path: "/本地模型路徑"
```

### 評估配置

```yaml
evaluation:
  warmup_runs: 3           # 預熱次數
  test_runs: 10            # 測試次數
  max_tokens: 512          # 最大生成 token 數
  temperature: 0.7         # 溫度參數
```

### 本地部署配置

```yaml
deployment:
  local:
    framework: "vllm"
    tensor_parallel_size: 1
    gpu_memory_utilization: 0.9
    dtype: "bfloat16"
    max_model_len: 8192
    host: "127.0.0.1"
    port: 8000
```

### 並發測試配置

```yaml
concurrent_tests:
  levels: [1, 5, 10, 20, 50]  # 並發級別
  duration: 300               # 測試持續時間 (秒)
  warmup_duration: 30         # 預熱時間 (秒)
```

## 輸出報告

評估完成後會生成以下輸出：

1. **Markdown 報告** (`results/report.md`)
   - 執行摘要
   - 比較表格
   - 詳細效能分析
   - 成本分析

2. **JSON 原始數據** (`results/raw/results_*.json`)
   - 完整的測試結果
   - 可用於後續分析

## 開發

### 執行測試

```bash
pytest tests/ -v
```

### 添加新的評估器

1. 繼承 `BaseEvaluator` 類別
2. 實現必要的方法：`load_model()`, `generate()`, `get_metrics()`, `cleanup()`
3. 在 `evaluators/__init__.py` 中註冊

### 添加新的測試案例

1. 在 `test_cases/` 目錄下創建 YAML 文件
2. 格式參考現有測試案例
3. 使用 `python scripts/validate_datasets.py` 驗證

## 部署建議

### 選擇本地部署當：
- 需要最低延遲
- 有適當的 GPU 硬件
- 數據隱私要求高

### 選擇 EC2 部署當：
- 需要彈性擴展
- 短期大量評估
- 不想維護 GPU 硬件

### 選擇 Bedrock 部署當：
- 需要完全託管服務
- 變動的工作負載
- 簡化運維

## 授權

MIT License
