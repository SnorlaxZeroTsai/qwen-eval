# Qwen3-Code-30B 部署評估框架

用於比較 Qwen3-Code-30B 模型在三種不同部署方式下的效能表現與成本效益。

## 部署方式

- **Local**: 本地部署 (NVIDIA GB10)
- **EC2**: AWS EC2 部署
- **Bedrock**: AWS Bedrock API

## 快速開始

```bash
# 安裝依賴
pip install -r requirements.txt

# 配置測試參數
cp config.yaml.example config.yaml
vim config.yaml

# 執行評估
python evaluate.py --deployment local --test-cases test_cases/hdl/short/
```

## 專案結構

```
qwen3-code-eval/
├── evaluate.py              # 主評估腳本
├── config.yaml              # 配置檔案
├── requirements.txt         # Python 依賴
├── evaluators/              # 評估器實作
├── test_cases/              # 測試案例
└── results/                 # 結果輸出
```

## 授權

MIT License
