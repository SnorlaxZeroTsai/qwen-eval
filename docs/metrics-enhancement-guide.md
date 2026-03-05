# Metrics Enhancement 使用指南

## 概述

評估框架已增強，支援完整的 LLM 推理評估指標與多維度分析。

## 新增功能

### 1. 核心指標

| 指標 | 說明 |
|------|------|
| TTFT | Time To First Token - 首字延遲 |
| TPOT | Time Per Output Token - 每個輸出 token 的平均時間 |
| TTL | Time To Last Token - 總執行時間 |
| ITL | Inter-Token Latency - 相鄰 token 之間的延遲 |
| Throughput | 吞吐量 |
| Token Rate | Token 產生速度 |

### 2. Scenario 分類

9 個基於輸入/輸出長度的 scenarios：

| Input \ Output | Short | Medium | Long |
|----------------|-------|--------|------|
| **Short** | S_S | S_M | S_L |
| **Medium** | M_S | M_M | M_L |
| **Long** | L_S | L_M | L_L |

### 3. 多維度分析

- 按 Scenario 分組
- 按 Batch Size 分組
- 按並發層級分組

## 使用方式

### 基本使用

```python
from evaluators import MetricsCalculator

# 計算指標
timestamps = [0.0, 0.234, 0.252, 0.270, 0.288]
calculator = MetricsCalculator(timestamps)
metrics = calculator.calculate_all()

print(f"TTFT: {metrics['ttft']} ms")
print(f"TPOT: {metrics['tpot']} ms/token")
```

### 統計分析

```python
from evaluators import StatisticsAnalyzer

analyzer = StatisticsAnalyzer()

# 準備數據
results = [
    {'scenario_id': 'S_S', 'ttft': 100.0, 'tpot': 10.0},
    {'scenario_id': 'S_S', 'ttft': 150.0, 'tpot': 12.0},
    {'scenario_id': 'M_M', 'ttft': 200.0, 'tpot': 15.0},
]

# 按 scenario 分組
stats = analyzer.group_by_scenario(results, ['ttft', 'tpot'])

print(f"S_S 平均 TTFT: {stats['S_S']['ttft']['mean']} ms")
```

### 報告生成

```python
from evaluators import ReportGenerator

metadata = {
    'environment': 'NVIDIA GB10',
    'hardware': 'RTX 5090',
    'test_date': '2026-03-05',
    'model': 'Qwen3-Code-30B'
}

generator = ReportGenerator(stats, metadata)

# 生成報告
layer1 = generator.generate_layer1_report()
layer2 = generator.generate_layer2_report()

# 保存報告
with open('layer1_report.md', 'w') as f:
    f.write(layer1)

with open('layer2_report.md', 'w') as f:
    f.write(layer2)
```

## 配置

參考 `config/metrics_example.yaml` 設定測試參數。

## 測試

```bash
# 執行所有測試
pytest tests/ -v

# 執行特定測試
pytest tests/test_metrics_calculator.py -v
pytest tests/test_statistics_analyzer.py -v
pytest tests/test_integration_metrics.py -v
```
