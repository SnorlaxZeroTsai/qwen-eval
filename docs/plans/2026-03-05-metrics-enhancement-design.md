# Qwen3-Code 評估指標體系增強設計

**日期**: 2026-03-05
**專案**: qwen3-code-eval
**目標**: 增強評估框架的指標體系，加入完整的 LLM 推理評估指標與多維度分析

---

## 1. 設計概述

### 1.1 目標

建立完整的 LLM 推理評估指標體系，支援：
- 精確的逐 token 測量
- 多維度的效能分析（scenario、batch size、並發）
- 清晰的視覺化報告呈現
- 三硬體環境的對比分析

### 1.2 當前問題

1. **指標不完整**：缺少 TTFT、TPOT、ITL 等關鍵指標
2. **測量不精確**：未實施逐 token 測量
3. **報告缺乏視覺化**：僅有數字，缺乏圖表
4. **分析維度單一**：未考慮不同 scenario 的差異

---

## 2. 核心指標定義

### 2.1 指標清單

| 指標 | 全稱 | 定義 | 單位 | 說明 |
|------|------|------|------|------|
| **TTFT** | Time To First Token | 從發送請求到收到第一個 token 的時間 | ms | 反應延遲的重要指標 |
| **TPOT** | Time Per Output Token | 每個輸出 token 的平均生成時間 | ms/token | 模型生成速度的核心指標 |
| **TTL** | Time To Last Token | 從發送請求到收到最後一個 token 的時間 | ms | 總執行時間 |
| **ITL** | Inter-Token Latency | 相鄰兩個 token 之間的延遲 | ms | 更細緻的生成速度分析 |
| **Throughput** | 吞吐量 | 單位時間內處理的請求數 | requests/min | 系統處理能力 |
| **Token Generation Rate** | Token 產生速度 | 每秒產生的 token 數 | tokens/s | 生成效率的直觀指標 |

### 2.2 測量實現方式

#### 逐 Token 測量（精確方式）

```
時間戳序列：
t0 ──→ t1 ──→ t2 ──→ t3 ──→ ... ──→ tN
│     │     │     │              │
發送   token1 token2 token3        tokenN

計算公式：
TTFT = t1 - t0
TTL = tN - t0
ITL[i] = t(i+1) - ti  (i = 1 to N-1)
TPOT = (TTL - TTFT) / (N - 1)
Token Generation Rate = (N - 1) / ((TTL - TTFT) / 1000)
```

#### 特殊處理

- **本地部署 (vLLM)**：使用串流介面，精確記錄每個 token 的時間戳
- **Bedrock API**：接受網路延遲的影響，測量端到端的 token 間隔
- **EC2 部署**：與本地部署類似

### 2.3 統計指標

對每個核心指標，計算以下統計量：

| 統計量 | 說明 | 用途 |
|--------|------|------|
| Mean | 平均值 | 整體效能水平 |
| Median | 中位數 | 不受異常值影響的中心趨勢 |
| Std | 標準差 | 數據分散程度 |
| p50 | 50th 百分位 | 同 Median |
| p95 | 95th 百分位 | 尾部延遲指標 |
| p99 | 99th 百分位 | 極端情況下的效能 |
| Min | 最小值 | 最佳情況 |
| Max | 最大值 | 最差情況 |

---

## 3. 測試維度設計

### 3.1 Scenario 定義

**Scenario 僅基於輸入/輸出長度**，共 9 個 scenarios：

| 輸入長度 | Token 範圍 | 輸出長度 | Token 範圍 | Scenario ID |
|----------|-----------|----------|-----------|-------------|
| 短 | ~50 tokens | 短 | ~50 tokens | S_S |
| 短 | ~50 tokens | 中 | ~200 tokens | S_M |
| 短 | ~50 tokens | 長 | ~500+ tokens | S_L |
| 中 | ~500 tokens | 短 | ~50 tokens | M_S |
| 中 | ~500 tokens | 中 | ~200 tokens | M_M |
| 中 | ~500 tokens | 長 | ~500+ tokens | M_L |
| 長 | ~1000+ tokens | 短 | ~50 tokens | L_S |
| 長 | ~1000+ tokens | 中 | ~200 tokens | L_M |
| 長 | ~1000+ tokens | 長 | ~500+ tokens | L_L |

### 3.2 獨立測試參數

#### Batch Size 測試

測試三個不同的 batch size 設定：
- `batch_size=1`（基準，順序處理）
- `batch_size=8`（中等批處理）
- `batch_size=16`（大批處理）

#### 並發層級測試

| 層級 | 並發數 | 測試持續時間 | 代表情境 |
|------|--------|------------|---------|
| 低並發 | 1, 5 | 各 5 分鐘 | 個人開發者、小團隊 |
| 中並發 | 10, 20, 50 | 各 10 分鐘 | 部門級使用 |
| 高並發 | 100, 200 | 各 15 分鐘 | 企業級部署 |

---

## 4. 報告呈現架構

### 4.1 兩層報告結構

#### Layer 1：高層次摘要

**目標受眾**：決策者

**內容**：
- 各部署方式的關鍵指標對比
- 成本效益分析
- 推薦結論

**圖表類型**：
- 長條圖：關鍵指標對比
- 散佈圖：成本 vs 效能
- 表格：綜合評比

#### Layer 2：Scenario-level 詳細分析

**目標受眾**：技術決策者

**內容**：
- 按 9 個 scenarios 分組的統計指標
- 按不同 batch size 分組的統計指標
- 按不同並發層級分組的統計指標

**圖表類型**：
- 熱力圖：scenario 維度的指標對比
- 箱型圖：延遲分布
- CDF 圖：累積分布函數
- 折線圖：batch size/並發數影響

### 4.2 視覺化設計

#### 顏色編碼

- 本地部署：藍色 (#3498db)
- EC2 部署：綠色 (#2ecc71)
- Bedrock：橙色 (#e67e22)

#### 圖表設計原則

1. **簡潔清晰**：每個圖表只傳達一個核心信息
2. **對比導向**：強調不同部署方式的差異
3. **易於理解**：使用直觀的圖表類型
4. **靜態輸出**：產生圖片檔案，無互動性

### 4.3 三硬體環境彙整

每個硬體環境產生獨立報告，最後生成彙整報告：

**報告頁首資訊**：
```
實驗環境：[環境名稱]
硬體規格：[CPU/GPU/RAM]
測試時間：[YYYY-MM-DD HH:MM]
模型版本：Qwen3-Code-30B
vLLM 版本：[版本號]
```

**彙整報告包含**：
- 三環境的指標對比圖表
- 部署方式推薦矩陣
- 綜合評比表格

---

## 5. 實現架構

### 5.1 數據收集架構

```
┌─────────────────────────────────────────────────────────┐
│ 評估執行器 (Evaluator)                                   │
│  - LocalEvaluator                                       │
│  - EC2Evaluator                                         │
│  - BedrockEvaluator                                     │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│ 每次推論收集的原始數據：                                  │
│  {                                                       │
│    "timestamps": [t0, t1, t2, ..., tN],                 │
│    "input_tokens": int,                                 │
│    "output_tokens": int,                                │
│    "scenario_id": str,                                  │
│    "batch_size": int,                                   │
│    "deployment_type": str,                              │
│    "concurrency": int,                                  │
│    "error": str | null                                  │
│  }                                                       │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│ 即時計算指標 (MetricsCalculator)                         │
│  - TTFT, TTL, ITL[]                                     │
│  - TPOT (衍生)                                          │
│  - Token Generation Rate (衍生)                         │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│ 存儲為結構化數據                                        │
│  - JSON（完整數據）                                      │
│  - CSV（統計彙總）                                       │
└─────────────────────────────────────────────────────────┘
```

### 5.2 核心模組設計

#### MetricsCalculator

```python
class MetricsCalculator:
    """指標計算器"""

    def __init__(self, timestamps: List[float]):
        self.timestamps = timestamps

    def calculate_ttft(self) -> float:
        """計算 Time To First Token"""
        return self.timestamps[0]

    def calculate_ttl(self) -> float:
        """計算 Time To Last Token"""
        return self.timestamps[-1]

    def calculate_itl(self) -> List[float]:
        """計算 Inter-Token Latency"""
        return [
            self.timestamps[i+1] - self.timestamps[i]
            for i in range(len(self.timestamps)-1)
        ]

    def calculate_tpot(self) -> float:
        """計算 Time Per Output Token"""
        ttl = self.calculate_ttl()
        ttft = self.calculate_ttft()
        return (ttl - ttft) / (len(self.timestamps) - 1)

    def calculate_token_rate(self) -> float:
        """計算 Token Generation Rate"""
        ttl = self.calculate_ttl()
        ttft = self.calculate_ttft()
        return (len(self.timestamps) - 1) / ((ttl - ttft) / 1000)
```

#### StatisticsAnalyzer

```python
class StatisticsAnalyzer:
    """統計分析器"""

    def calculate_statistics(self, values: List[float]) -> Dict:
        """計算標準統計量"""
        return {
            'mean': np.mean(values),
            'median': np.median(values),
            'std': np.std(values),
            'p50': np.percentile(values, 50),
            'p95': np.percentile(values, 95),
            'p99': np.percentile(values, 99),
            'min': np.min(values),
            'max': np.max(values),
            'count': len(values)
        }

    def group_by_scenario(self, data: List[Dict]) -> Dict[str, Dict]:
        """按 scenario 分組並計算統計"""
        scenarios = {}
        for item in data:
            scenario_id = item['scenario_id']
            if scenario_id not in scenarios:
                scenarios[scenario_id] = []
            scenarios[scenario_id].append(item)

        results = {}
        for scenario_id, items in scenarios.items():
            results[scenario_id] = {
                'ttft': self.calculate_statistics([i['ttft'] for i in items]),
                'tpot': self.calculate_statistics([i['tpot'] for i in items]),
                'ttl': self.calculate_statistics([i['ttl'] for i in items]),
                # ... 其他指標
            }
        return results

    def group_by_batch_size(self, data: List[Dict]) -> Dict:
        """按 batch size 分組"""
        pass

    def group_by_concurrency(self, data: List[Dict]) -> Dict:
        """按並發層級分組"""
        pass
```

#### ReportGenerator

```python
class ReportGenerator:
    """報告生成器"""

    def __init__(self, data: Dict, metadata: Dict):
        self.data = data
        self.metadata = metadata  # 硬體環境資訊

    def generate_layer1_report(self) -> str:
        """生成 Layer 1 報告"""
        pass

    def generate_layer2_report(self) -> str:
        """生成 Layer 2 報告"""
        pass

    def generate_charts(self) -> List[str]:
        """生成圖表（使用 matplotlib）"""
        pass

    def _create_bar_chart(self, data: Dict, title: str) -> str:
        """建立長條圖"""
        pass

    def _create_heatmap(self, data: Dict, title: str) -> str:
        """建立熱力圖"""
        pass

    def _create_boxplot(self, data: Dict, title: str) -> str:
        """建立箱型圖"""
        pass

    def _create_cdf_plot(self, data: Dict, title: str) -> str:
        """建立 CDF 圖"""
        pass

    def _create_line_chart(self, data: Dict, title: str) -> str:
        """建立折線圖"""
        pass
```

### 5.3 模組依賴關係

```
BaseEvaluator (abstract)
    ├── LocalEvaluator
    ├── EC2Evaluator
    └── BedrockEvaluator
         │
         ├─ 使用 → MetricsCalculator
         │    │
         │    └─ 產生 → PerformanceMetrics
         │
         └─ 產生 → StatisticsAnalyzer
              │
              └─ 輸入 → ReportGenerator
                   │
                   └─ 產生 → 報告文件 (Markdown + 圖表)
```

---

## 6. 實現檢查清單

### Phase 1：指標計算
- [ ] 實作 `MetricsCalculator` 類別
- [ ] 實作逐 token 測量的 timestamp 收集
- [ ] 實作 6 個核心指標的計算
- [ ] 更新 `GenerationResult` 類別以包含所有指標

### Phase 2：統計分析
- [ ] 實作 `StatisticsAnalyzer` 類別
- [ ] 實作標準統計量計算
- [ ] 實作按 scenario 分組
- [ ] 實作按 batch size 分組
- [ ] 實作按並發層級分組

### Phase 3：視覺化與報告
- [ ] 實作 `ReportGenerator` 類別
- [ ] 實作長條圖生成
- [ ] 實作熱力圖生成
- [ ] 實作箱型圖生成
- [ ] 實作 CDF 圖生成
- [ ] 實作折線圖生成
- [ ] 實作 Layer 1 報告生成
- [ ] 實作 Layer 2 報告生成
- [ ] 實作三環境彙整報告

### Phase 4：整合與測試
- [ ] 整合到現有評估框架
- [ ] 更新配置文件以支援新的測試參數
- [ ] 撰寫單元測試
- [ ] 撰寫整合測試
- [ ] 產生範例報告驗證

---

## 7. 後續工作

本設計專注於**評估指標體系的增強**，不包含以下內容（留待後續處理）：

1. **真實 Dataset 導入**：
   - VerilogEval 或其他標準程式碼評估 dataset
   - Dataset 的整合與驗證流程

2. **實際評估執行**：
   - 在三個硬體環境上執行完整評估
   - 收集真實數據並產生報告

3. **結果分析**：
   - 基於真實數據的分析與洞察
   - 對 480B 模型的推斷與建議

這些工作將在指標體系實作完成後進行。
