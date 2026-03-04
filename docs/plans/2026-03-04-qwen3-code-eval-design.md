# Qwen3-Code-30B 部署評估框架 - 實驗設計

**日期**: 2026-03-04
**專案**: qwen3-code-eval
**目標模型**: Qwen3-Code-30B (未來: Qwen3-Code-480B)

---

## 1. 專案概述

### 1.1 目標

建立一個可複製的評估框架，用於比較 Qwen3-Code-30B 模型在三種不同部署方式下的效能表現與成本效益，作為未來導入 480B 模型的決策依據。

### 1.2 評估的部署方式

| 部署方式 | 目前測試環境 | 未來生產環境目標 |
|---------|-------------|-----------------|
| **Local 本地部署** | NVIDIA GB10 (119GB RAM) | 2×A100 (⚠️ 480B 可能需要 8+ 張) |
| **AWS EC2** | 待定 (與本地類似規格) | 同規格 EC2 (如 p4d.24xlarge) |
| **AWS Bedrock** | Qwen3-Code-30B API | Qwen3-Code-480B API |

### 1.3 研究問題

1. 本地部署與 EC2 部署有哪些限制？
2. Bedrock API 相較於自建部署，能帶來什麼效益？
3. 這些效益的顯著性如何？
4. 30B 模型的測試結果，能否有效推斷至 480B 模型？

---

## 2. 評估指標

### 2.1 效能指標 (Performance)

| 指標 | 測量方式 | 單位 |
|-----|---------|-----|
| **延遲 (Latency)** | 單次推論的總回應時間 | 毫秒 (ms) / 秒 (s) |
| **首字延遲 (TTFT)** | 開始輸出到第一個 token 的時間 | 毫秒 (ms) |
| **Token 產生速度** | 每秒產生的 token 數 | tokens/秒 |
| **吞吐量** | 單位時間內處理的請求數 | requests/分鐘 |

### 2.2 成本指標 (Cost)

| 指標 | 計算方式 |
|-----|---------|
| **硬體成本** | 本地部署的硬體採購/折舊成本 |
| **EC2 成本** | 按需/預留執行個體的小時費率 |
| **API 成本** | Bedrock 的輸入/輸出 token 計費 |
| **每千次推論成本** | 總成本 / 推論次數 × 1000 |

### 2.3 操作性指標 (Operations)

| 指標 | 評估重點 |
|-----|---------|
| **設置複雜度** | 初始部署所需的時間與步驟 |
| **維護成本** | 日常維護、更新、監控的人力需求 |
| **可擴展性** | 增加容量/用戶的難易程度 |
| **可靠性** | 可用性、故障恢復能力 |
| **安全性** | 資料隱私、存取控制 |

---

## 3. 測試情境

### 3.1 推理模式

| 情境 | 描述 | 代表的使用案例 |
|-----|-----|--------------|
| **單一推論** | 一次一個請求的順序處理 | 個人開發者使用 IDE 插件 |
| **批次推論** | 同時發送多個獨立請求 | 批次程式碼生成任務 |
| **並發推論** | 多個用戶同時請求 | 團隊共享的 Code Assistant |

### 3.2 輸入長度變化

| 類別 | 輸入 token 數 | 代表案例 |
|-----|--------------|---------|
| **短提示** | ~100 tokens | 簡單函數生成、程式碼補全 |
| **中提示** | ~500 tokens | 類別/模組級別的生成 |
| **長提示** | ~1000+ tokens | 包含上下文的程式碼重構、文檔生成 |

### 3.3 輸出長度變化

| 類別 | 期望輸出 token 數 | 代表案例 |
|-----|------------------|---------|
| **短輸出** | ~50 tokens | 函數簽名、簡單修復 |
| **中輸出** | ~200 tokens | 完整函數實現 |
| **長輸出** | ~500+ tokens | 類別、模組、Testbench |

### 3.4 並發測試矩陣

並發測試是本評估的**關鍵差異化因素**。不同部署方式在並發負載下的行為差異巨大：

#### 3.4.1 並發測試層級

| 並發層級 | 並發數 | 測試持續時間 | 代表情境 |
|---------|--------|------------|---------|
| **低並發** | 1, 5 | 各 5 分鐘 | 個人開發者、小團隊 |
| **中並發** | 10, 20, 50 | 各 10 分鐘 | 部門級使用、Code Review 輔助 |
| **高並發** | 100, 200 | 各 15 分鐘 | 企業級部署、多團隊共享 |

#### 3.4.2 並發測試指標

在並發測試中，額外追蹤以下指標：

| 指標 | 說明 | 計算方式 |
|-----|------|---------|
| **並發延遲** | 在高並發下的平均延遲 | 同時發送 N 個請求，測量平均回應時間 |
| **延遲退化率** | 相對於單一請求的延遲增加 | (並發延遲 - 單一延遲) / 單一延遲 × 100% |
| **錯誤率** | 失敗請求的比例 | 失敗數 / 總請求數 × 100% |
| **有效吞吐量** | 在可接受延遲下的最大並發 | P95 延遲 < 5s 时的最大並發數 |
| **資源使用率** | GPU/CPU/記憶體使用情況 | 透過系統監控工具收集 |

#### 3.4.3 並發測試預期行為

```python
# 預期的並發行為模式
expected_behavior = {
    "local": {
        "1-5 concurrent": "延遲輕微增加 (<20%)",
        "10-20 concurrent": "延遲明顯增加 (50-100%)",
        "50+ concurrent": "可能出現排隊，延遲大幅增加",
        "100+ concurrent": "可能達到 max_num_seqs 限制，新請求被拒絕"
    },
    "ec2": {
        "1-5 concurrent": "與 Local 類似",
        "10-50 concurrent": "取決於 GPU 規格和 vLLM 配置",
        "100+ concurrent": "可能需要多 GPU 或更高規格執行個體"
    },
    "bedrock": {
        "any concurrent": "延遲相對穩定，AWS 後端自動擴展",
        "limit": "受 AWS API 速率限制影響，而非計算資源"
    }
}
```

### 3.5 輸入長度測試矩陣

輸入長度測試評估模型在不同上下文長度下的表現：

#### 3.5.1 輸入長度分級

| 長度等級 | 輸入 tokens | 測試案例數 | 記憶體影響 |
|---------|-----------|----------|----------|
| **極短** | 50-100 | 5 | 記憶體使用最低 |
| **短** | 100-200 | 8 | 基準記憶體使用 |
| **中** | 200-500 | 10 | 線性增加記憶體需求 |
| **長** | 500-1000 | 8 | 記憶體需求顯著增加 |
| **極長** | 1000-4096 | 5 | 接近模型最大序列長度 |

#### 3.5.2 輸入長度測試指標

| 指標 | 說明 | 重要性 |
|-----|------|-------|
| **延遲 vs 長度** | 延遲隨輸入長度的變化趨勢 | ⭐⭐⭐⭐⭐ 關鍵 |
| **首字延遲 (TTFT)** | 隨輸入長度的變化 | ⭐⭐⭐⭐ 重要 |
| **記憶體使用** | 不同長度的記憶體佔用 | ⭐⭐⭐⭐ 重要 (Local/EC2) |
| **成功率** | 長輸入是否成功處理 | ⭐⭐⭐ 中等 (受 max_model_len 限制) |
| **輸出品質** | 長輸入是否影響輸出 | ⭐⭐ 較低 (本次不評估) |

#### 3.5.3 輸入長度測試預期行為

```python
# 預期的輸入長度影響
expected_length_impact = {
    "local": {
        "short (<500 tokens)": "延遲線性增長，記憶體充足",
        "medium (500-2000)": "延遲明顯增加，記憶體使用 50-70%",
        "long (2000-4096)": "接近 max_model_len 限制，延遲大幅增加",
        "very_long (>4096)": "可能被拒絕或截斷"
    },
    "ec2": {
        "類似 Local，但取決於執行個體規格": "較高規格的執行個體可處理更長輸入"
    },
    "bedrock": {
        "各長度": "API 後端優化，對長輸入的處理較穩定",
        "limit": "受 API 最大 token 限制，而非客戶端記憶體"
    }
}
```

### 3.6 綜合測試矩陣

結合並發與輸入長度，形成完整的測試矩陣：

#### 3.6.1 二維測試矩陣

```
                輸入長度
             ↓  短  │  中  │  長  │
並發 ──────────────────────────────
  1    │  ○  │  ○  │  ○  │
  5    │  ○  │  ○  │  ○  │
  10   │  ○  │  ○  │  ○  │
  20   │  ○  │  ○  │  ○  │
  50   │  ○  │  ○  │  ◆  │  (◆ 表示可能失敗)
 100   │  ◆  │  ◆  │  ✗  │  (✗ 表示高機率失敗)

○ = 正常測試
◆ = 壓力測試 (可能失敗)
✗ = 不建議測試 (預期失敗)
```

**測試策略**：
- **完整測試**: (並發 1, 5, 10) × (短, 中, 長) = 9 種組合
- **壓力測試**: (並發 20, 50) × (短, 中) = 4 種組合
- **極限測試**: (並發 100) × (短) = 1 種組合

**總計**: 約 **14 種並發×長度組合** × 3 種部署方式 = **42 次完整測試**

#### 3.6.2 測試案例分配

| 測試類型 | 組合數 | 每組測試次數 | 總測試次數 | 優先級 |
|---------|-------|------------|----------|-------|
| **基準測試** (1×短中長) | 3 | 10 | 30 | ⭐⭐⭐⭐⭐ 必須 |
| **並發測試** (5,10×短中長) | 6 | 5 | 30 | ⭐⭐⭐⭐⭐ 必須 |
| **壓力測試** (20,50×短中) | 4 | 3 | 12 | ⭐⭐⭐ 可選 |
| **極限測試** (100×短) | 1 | 3 | 3 | ⭐⭐ 可選 |
| **總計** | 14 | - | **75** | - |

**每種部署方式**: 75 次測試
**三種部署方式**: 75 × 3 = **225 次測試**

---

## 4. 測試案例設計

### 4.1 測試案例類型

由於目標使用者為 **IC 設計部門**，測試案例涵蓋以下類型：

#### 4.1.1 硬體描述語言 (HDL)

- Verilog/SystemVerilog 模組實現
- 狀態機設計
- 時序邏輯實現
- 數位電路設計

#### 4.1.2 驗證程式碼 (Verification)

- Testbench 撰寫
- Assertion 實現
- UVM 組件生成
- 測試案例自動生成

#### 4.1.3 EDA 工具腳本 (Scripts)

- TCL 流程腳本
- Python 自動化腳本
- Makefile / Shell 腳本
- 工具整合腳本

### 4.2 測試案例來源：使用現有開放資料集

根據搜尋結果，將使用以下現有的開放資料集進行測試：

#### 4.2.1 HDL (Verilog/SystemVerilog) 資料集

| 資料集 | 規模 | 來源 | 用途 |
|-------|------|------|-----|
| **[VerilogEval](https://github.com/ShenSunlab/VerilogEval)** | 156 題 | HDLBits | 主要測試資料集（有自動測試） |
| **[OpenLLM-RTL](https://iccad.cc/)** | RTL 基準 | ICCAD 2024 | 大型設計測試（選用） |
| **[VCodePPA](https://jeit.ac.cn/)** | 17,342 項 | GitHub/OpenCores | 複雜程式碼測試（選用） |

**VerilogEval 詳細說明**：
- 包含 156 個從基礎到進階的 Verilog 問題
- 每個問題有明確的輸入規範和預期輸出
- 提供自動化測試框架驗證生成程式碼的正確性
- 問題分類：組合邏輯、時序邏輯、有限狀態機、處理器設計等

#### 4.2.2 EDA Scripts 資料集

| 資料集 | 內容 | 來源 | 用途 |
|-------|------|------|-----|
| **[RTL 自動化框架](https://arxiv.org/abs/2507.15664v1)** | Yosys EDA 腳本 | arXiv 2025 | TCL/Python 自動化腳本測試 |
| **[OpenROAD-Flow-Scripts](https://github.com/The-OpenROAD-Project/OpenROAD-Flow-Scripts)** | 完整流程腳本 | GitHub | 實際設計流程腳本 |

**RTL 自動化框架詳細說明**：
- 提供 Yosys 綜合、LEC 檢查等 EDA 工具腳本
- 作者已開源資料、模型和腳本
- 包含從 Verilog 到結構化 JSON 的轉換腳本

#### 4.2.3 Verification (Testbench/UVM) 資料集

| 資料集 | 內容 | 來源 | 用途 |
|-------|------|------|-----|
| **OpenTitan 驗證環境** | 完整 UVM 測試平台 | GitHub | 真實驗證程式碼參考 |
| **[VCDiag](https://arxiv.org/abs/2406.xxxxx)** | OpenTitan IPs | arXiv 2024 | 錯誤波形分類（間接參考） |

**說明**：
- 驗證類型的開放資料集較少
- 主要從 OpenTitan 等開源專案中提取真實驗證程式碼
- 可從 VerilogEval 的問題生成對應的 testbench 生成任務

#### 4.2.4 資料集選擇理由

| 資料集 | 選擇理由 |
|-------|---------|
| **VerilogEval (主要)** | ✅ 有自動測試框架 <br> ✅ 問題難度分級明確 <br> ✅ 開源且易於獲取 <br> ✅ 覆蓋多種 Verilog 概念 |
| **RTL 自動化框架** | ✅ 2025 最新研究 <br> ✅ 包含實際 EDA 工具腳本 <br> ✅ 完全開源資料/腳本 |
| **OpenTitan** | ✅ 最完整的開源晶片專案 <br> ✅ 含 RTL + 驗證環境 <br> ✅ 工業級品質 |

### 4.3 測試案例數量與分布

基於選定的資料集，測試案例分布如下：

#### 4.3.1 VerilogEval 子集選取

從 156 題中選擇代表性感測試案例：

| 難度/長度 | HDL | Verification | Scripts | 小計 |
|-----------|-----|-------------|---------|-----|
| **短輸入** (~100 tokens) | 8 | 4 | 4 | 16 |
| **中輸入** (~500 tokens) | 8 | 4 | 4 | 16 |
| **長輸入** (~1000+ tokens) | 6 | 3 | 3 | 12 |
| **小計** | 22 | 11 | 11 | **44** |

#### 4.3.2 VerilogEval 選題策略

```python
# VerilogEval 選題策略
categories = {
    "短輸入": [
        "基礎閘電路" (AND, OR, XOR),      # 8 題
        "簡單組合邏輯" (多工器、解碼器),  # 6 題
        "基礎時序電路" (D flip-flop),    # 6 題
    ],
    "中輸入": [
        "有限狀態機" (FSM 設計),         # 8 題
        "計數器與暫存器" (counter),      # 6 題
        "記憶體介面" (RAM/ROM),          # 6 題
    ],
    "長輸入": [
        "協定實現" (UART, SPI, I2C),     # 4 題
        "處理器組件" (ALU, CPU),         # 4 題
        "複雜控制邏輯",                 # 4 題
    ]
}

# 從每個類別中選取代表性的問題
```

#### 4.3.3 測試案例格式

每個測試案例包含以下欄位：

```yaml
# test_cases/hdl/short/001_counter_4bit.yaml
id: "hdl_001"
category: "hdl"
subcategory: "短輸入"
source: "VerilogEval"
problem_id: "Counter4Bit"
task: |
  設計一個 4-bit 同步計數器，具有以下功能：
  - 時鐘正緣觸發
  - 具有同步重置 (active-high)
  - 具有致能輸入 (enable)
  - 計數範圍：0-15

  請使用 Verilog-2001 語法實現。

context: |
  module counter_4bit (
    input clk,
    input reset,
    input enable,
    output reg [3:0] count
  );

expected_input_tokens: ~100
expected_output_tokens: ~80
difficulty: "beginner"
tags: ["sequential", "counter", "clock"]
```

#### 4.3.4 資料集下載與準備

##### 4.3.4.1 VerilogEval 下載與準備

**官方儲存庫**: [NVlabs/verilog-eval](https://github.com/NVlabs/verilog-eval)

```bash
# 下載 VerilogEval
cd /home/zero/qwen3-code-eval
mkdir -p datasets
cd datasets

# 克隆 VerilogEval 儲存庫
git clone https://github.com/NVlabs/verilog-eval.git
cd verilog-eval

# 檢查版本資訊
git log --oneline -5

# 目錄結構
# verilog-eval/
# ├── verilog_eval/              # 主要評估套件
# │   ├── completion/            # Code completion 任務
# │   ├── generation/            # Specification-to-RTL 任務
# │   └── problems/              # 問題描述
# ├── release_notes/             # 版本說明
# └── README.md

# 安裝依賴
pip install -r requirements.txt

# 驗證安裝
python -m pytest tests/ -v
```

**資料集結構**：

```python
# VerilogEval 的問題結構
verilog-eval/
├── generation/                  # 主要使用：specification-to-RTL 任務
│   ├── problems/
│   │   ├── problem_001.json
│   │   ├── problem_002.json
│   │   └── ...
│   ├── solutions/
│   │   ├── solution_001.v
│   │   ├── solution_002.v
│   │   └── ...
│   └── testbenches/
│       ├── tb_001.v
│       ├── tb_002.v
│       └── ...
```

**問題格式範例**：

```json
{
  "problem_id": "001",
  "description": "設計一個 4-bit 計數器...",
  "difficulty": "beginner",
  "specification": "...",
  "testbench": "testbenches/tb_001.v"
}
```

##### 4.3.4.2 OpenTitan 下載與準備

**官方儲存庫**: [lowRISC/opentitan](https://github.com/lowRISC/opentitan)

```bash
# 下載 OpenTitan (由於專案很大，建議只下載需要的部分)
cd /home/zero/qwen3-code-eval/datasets

# 方式 1: 完整克隆（非常慢，~3GB）
git clone https://github.com/lowRISC/opentitan.git

# 方式 2: 淺克隆（較快）
git clone --depth 1 --filter=blob:none --sparse https://github.com/lowRISC/opentitan.git
cd opentitan
git sparse-checkout init --cone
git sparse-checkout set hw/ip/*/dv   # 只下載驗證目錄
git sparse-checkout set hw/dv         # 下載晶片級驗證

# 目錄結構（驗證部分）
# opentitan/
# ├── hw/ip/
# │   ├── uart/dv/          # UART 驗證
# │   ├── spi_device/dv/    # SPI Device 驗證
# │   ├── gpio/dv/          # GPIO 驗證
# │   └── ...
# └── hw/dv/
#     ├── chip_level/       # 晶片級驗證
#     └── sim/

# 探索驗證環境
ls hw/ip/*/dv/

# 典型的 IP 驗證目錄結構
# hw/ip/uart/dv/
# ├── tb/                   # Testbench
# ├── env/                  # UVM 環境
# ├── tests/                # 測試案例
# └── Makefile
```

**OpenTitan 驗證案例提取**：

```python
# 提取腳本: extract_opentitan_tests.py
import os
import json
from pathlib import Path

OPENTITAN_PATH = "/home/zero/qwen3-code-eval/datasets/opentitan"
OUTPUT_PATH = "/home/zero/qwen3-code-eval/test_cases/verification"

def extract_testbenches():
    """從 OpenTitan 中提取 testbench 生成任務"""
    test_cases = []

    # 掃描所有 IP 的驗證目錄
    ip_dv_path = Path(OPENTITAN_PATH) / "hw" / "ip"

    for ip_dir in ip_dv_path.iterdir():
        dv_dir = ip_dir / "dv"
        if not dv_dir.exists():
            continue

        # 尋找 UVM 環境和測試案例
        env_dir = dv_dir / "env"
        tests_dir = dv_dir / "tests"

        if env_dir.exists() and tests_dir.exists():
            # 提取測試案例資訊
            test_case = {
                "ip_name": ip_dir.name,
                "testbench_files": list(env_dir.glob("*.sv")),
                "test_files": list(tests_dir.glob("*.sv")),
                "complexity": "medium"  # 根據檔案數量判斷
            }
            test_cases.append(test_case)

    # 儲存為 JSON
    with open(f"{OUTPUT_PATH}/opentitan_tests.json", "w") as f:
        json.dump(test_cases, f, indent=2)

    return test_cases

if __name__ == "__main__":
    cases = extract_testbenches()
    print(f"提取了 {len(cases)} 個驗證案例")
```

##### 4.3.4.3 OpenROAD-Flow-Scripts 下載與準備

**官方儲存庫**: [The-OpenROAD-Project/OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts)

```bash
# 下載 OpenROAD Flow Scripts
cd /home/zero/qwen3-code-eval/datasets

git clone https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts.git
cd OpenROAD-flow-scripts

# 目錄結構
# OpenROAD-flow-scripts/
# ├── flow/                  # 主要流程腳本
# │   ├── tcl/              # TCL 配置腳本
# │   ├── make/             # Makefile
# │   └── scripts/          # 輔助腳本
# ├── platforms/            # 不同平台的配置
# └── designs/              # 測試設計

# 探索 TCL 腳本
find flow -name "*.tcl" | head -20

# 典型的 TCL 腳本位置
# - flow/flow.tcl           # 主流程腳本
# - flow/scripts/           # 工具執行腳本
# - designs/*//config.tcl   # 設計特定配置

# 設置環境（可選，實際執行需要 OpenROAD 工具）
# sudo ./setup.sh
```

**EDA 腳本測試案例提取**：

```python
# 提取腳本: extract_eda_scripts.py
import os
import json
from pathlib import Path

OPENROAD_PATH = "/home/zero/qwen3-code-eval/datasets/OpenROAD-flow-scripts"
OUTPUT_PATH = "/home/zero/qwen3-code-eval/test_cases/scripts"

def extract_tcl_scripts():
    """從 OpenROAD Flow Scripts 中提取 TCL 腳本"""
    test_cases = []

    # 掃描所有 TCL 腳本
    for tcl_file in Path(OPENROAD_PATH).rglob("*.tcl"):
        # 讀取腳本內容
        with open(tcl_file, 'r') as f:
            content = f.read()

        # 判斷複雜度
        lines = len(content.split('\n'))
        if lines < 50:
            complexity = "short"
        elif lines < 200:
            complexity = "medium"
        else:
            complexity = "long"

        test_case = {
            "file_path": str(tcl_file.relative_to(OPENROAD_PATH)),
            "complexity": complexity,
            "lines": lines,
            "category": "tcl" if tcl_file.suffix == ".tcl" else "other"
        }

        test_cases.append(test_case)

    # 儲存為 JSON
    with open(f"{OUTPUT_PATH}/openroad_scripts.json", "w") as f:
        json.dump(test_cases, f, indent=2)

    return test_cases

if __name__ == "__main__":
    cases = extract_tcl_scripts()
    print(f"提取了 {len(cases)} 個 TCL 腳本")
```

##### 4.3.4.4 自動化準備腳本

建立一鍵準備所有資料集的腳本：

```bash
#!/bin/bash
# scripts/prepare_datasets.sh

set -e

DATASETS_DIR="/home/zero/qwen3-code-eval/datasets"
mkdir -p "$DATASETS_DIR"

echo "=== 下載 VerilogEval ==="
if [ ! -d "$DATASETS_DIR/verilog-eval" ]; then
    git clone https://github.com/NVlabs/verilog-eval.git "$DATASETS_DIR/verilog-eval"
    echo "✓ VerilogEval 下載完成"
else
    echo "✓ VerilogEval 已存在"
fi

echo ""
echo "=== 下載 OpenTitan (驗證部分) ==="
if [ ! -d "$DATASETS_DIR/opentitan" ]; then
    git clone --depth 1 --filter=blob:none --sparse \
        https://github.com/lowRISC/opentitan.git "$DATASETS_DIR/opentitan"
    cd "$DATASETS_DIR/opentitan"
    git sparse-checkout init --cone
    git sparse-checkout set hw/ip/*/dv hw/dv
    echo "✓ OpenTitan 下載完成"
else
    echo "✓ OpenTitan 已存在"
fi

echo ""
echo "=== 下載 OpenROAD Flow Scripts ==="
if [ ! -d "$DATASETS_DIR/OpenROAD-flow-scripts" ]; then
    git clone https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts.git \
        "$DATASETS_DIR/OpenROAD-flow-scripts"
    echo "✓ OpenROAD Flow Scripts 下載完成"
else
    echo "✓ OpenROAD Flow Scripts 已存在"
fi

echo ""
echo "=== 提取測試案例 ==="
python scripts/extract_test_cases.py

echo ""
echo "=== 資料集準備完成 ==="
echo "資料集位置: $DATASETS_DIR"
echo "VerilogEval: $DATASETS_DIR/verilog-eval"
echo "OpenTitan: $DATASETS_DIR/opentitan"
echo "OpenROAD: $DATASETS_DIR/OpenROAD-flow-scripts"
```

##### 4.3.4.5 測試案例轉換腳本

```python
# scripts/extract_test_cases.py
"""
從下載的資料集中提取並轉換測試案例
"""
import json
import yaml
from pathlib import Path

def convert_verilog_eval():
    """轉換 VerilogEval 問題為測試案例格式"""
    verilog_eval_path = Path("datasets/verilog-eval")
    output_path = Path("test_cases/hdl")

    # 讀取 VerilogEval 問題
    problems_dir = verilog_eval_path / "verilog_eval" / "generation" / "problems"

    test_cases = []
    for problem_file in sorted(problems_dir.glob("*.json")):
        with open(problem_file) as f:
            problem = json.load(f)

        # 根據問題描述判斷長度類別
        desc_len = len(problem.get('description', ''))
        if desc_len < 200:
            category = "short"
        elif desc_len < 800:
            category = "medium"
        else:
            category = "long"

        # 建立測試案例
        test_case = {
            "id": f"verilog_eval_{problem['problem_id']}",
            "category": "hdl",
            "subcategory": category,
            "source": "VerilogEval",
            "task": problem['description'],
            "difficulty": problem.get('difficulty', 'unknown'),
            "expected_input_tokens": estimate_tokens(problem['description']),
        }

        # 儲存為 YAML
        category_dir = output_path / category
        category_dir.mkdir(parents=True, exist_ok=True)

        output_file = category_dir / f"{test_case['id']}.yaml"
        with open(output_file, 'w') as f:
            yaml.dump(test_case, f, default_flow_style=False)

        test_cases.append(test_case)

    print(f"✓ 轉換了 {len(test_cases)} 個 VerilogEval 測試案例")
    return test_cases

def estimate_tokens(text: str) -> int:
    """估算文本的 token 數量"""
    # 粗略估算：英文約 4 字元 = 1 token，中文約 2 字元 = 1 token
    return len(text) // 4

if __name__ == "__main__":
    print("=== 提取測試案例 ===")

    # 建立輸出目錄
    Path("test_cases/hdl").mkdir(parents=True, exist_ok=True)
    Path("test_cases/verification").mkdir(parents=True, exist_ok=True)
    Path("test_cases/scripts").mkdir(parents=True, exist_ok=True)

    # 轉換各個資料集
    hdl_cases = convert_verilog_eval()
    # verification_cases = convert_opentitan()
    # script_cases = convert_openroad()

    print(f"\n總計: {len(hdl_cases)} 個 HDL 測試案例")
```

##### 4.3.4.6 驗證資料集完整性

```python
# scripts/validate_datasets.py
"""
驗證下載的資料集完整性
"""
import sys
from pathlib import Path

def validate_verilog_eval():
    """驗證 VerilogEval"""
    path = Path("datasets/verilog-eval")

    checks = []

    # 檢查目錄存在
    checks.append(("目錄存在", path.exists()))

    if path.exists():
        # 檢查關鍵檔案
        checks.append(("README.md", (path / "README.md").exists()))
        checks.append(("requirements.txt", (path / "requirements.txt").exists()))

        # 檢查問題數量
        problems_dir = path / "verilog_eval" / "generation" / "problems"
        if problems_dir.exists():
            problem_count = len(list(problems_dir.glob("*.json")))
            checks.append(("問題數量", problem_count > 0))
            checks.append(f"問題數量: {problem_count}", True)

    return checks

def main():
    print("=== 驗證資料集 ===\n")

    datasets = {
        "VerilogEval": validate_verilog_eval,
    }

    all_passed = True
    for name, validator in datasets.items():
        print(f"{name}:")
        for check in validator():
            status = "✓" if check[1] else "✗"
            print(f"  {status} {check[0]}")
            if not check[1]:
                all_passed = False
        print()

    if all_passed:
        print("✓ 所有資料集驗證通過")
        return 0
    else:
        print("✗ 部分資料集驗證失敗")
        return 1

if __name__ == "__main__":
    sys.exit(main())
```

### 4.4 測試案例總計

- **主要測試案例** (來自 VerilogEval): **44 個**
- **額外 EDA 腳本案例**: **10-15 個** (從 RTL 自動化框架提取)
- **總計**: **約 55-60 個測試案例**

---

## 5. 系統架構

### 5.1 專案結構

```
qwen3-code-eval/
├── evaluate.py                 # 主評估腳本
├── config.yaml                 # 配置檔案
├── requirements.txt            # Python 依賴
├── README.md                   # 專案說明
├── docs/
│   └── plans/
│       └── 2026-03-04-qwen3-code-eval-design.md  # 本設計文件
├── test_cases/                # 測試案例目錄
│   ├── hdl/
│   │   ├── short/
│   │   ├── medium/
│   │   └── long/
│   ├── verification/
│   │   ├── short/
│   │   ├── medium/
│   │   └── long/
│   └── scripts/
│       ├── short/
│       ├── medium/
│       └── long/
├── evaluators/                # 評估器實作
│   ├── __init__.py
│   ├── base.py                # 基礎評估器類別
│   ├── local.py               # 本地部署評估器
│   ├── ec2.py                 # EC2 評估器
│   └── bedrock.py             # Bedrock API 評估器
└── results/                   # 結果輸出
    ├── raw/                   # 原始測試數據 (JSON)
    ├── plots/                 # 圖表
    └── report.md              # 比較報告
```

### 5.2 核心組件

#### 5.2.1 主評估腳本 (evaluate.py)

```python
# 主要功能：
# 1. 載入配置和測試案例
# 2. 依序測試三種部署方式
# 3. 收集指標數據
# 4. 產生比較報告
```

#### 5.2.2 評估器架構

```python
class BaseEvaluator(ABC):
    @abstractmethod
    def load_model(self): pass

    @abstractmethod
    def generate(self, prompt, **kwargs): pass

    @abstractmethod
    def get_metrics(self): pass

class LocalEvaluator(BaseEvaluator):
    # 使用 transformers + torch (CUDA)
    # 支援量化選項

class EC2Evaluator(BaseEvaluator):
    # 透過 SSH/API 連接到 EC2
    # 可選：使用 SageMaker 端點

class BedrockEvaluator(BaseEvaluator):
    # 使用 boto3 Bedrock client
    # 處理 API retry 和 rate limiting
```

#### 5.2.3 配置檔案 (config.yaml)

```yaml
model:
  name: "qwen-qwen2.5-coder-32b-instruct"  # Bedrock model ID
  local_path: "/path/to/local/model"
  quantization: "4bit"  # options: none, 8bit, 4bit

test_cases:
  base_path: "./test_cases"
  categories: ["hdl", "verification", "scripts"]
  lengths: ["short", "medium", "long"]

evaluation:
  warmup_runs: 3
  test_runs: 10
  max_tokens: 512
  temperature: 0.7

deployment:
  local:
    # vLLM 推論框架配置
    framework: "vllm"
    tensor_parallel_size: 1              # GPU 數量（固定為 1）
    gpu_memory_utilization: 0.9         # GPU 記憶體使用率（固定）
    dtype: "bfloat16"                   # 資料類型（固定）
    quantization: null                  # 量化方式（固定為 null，不使用量化）
    max_model_len: 8192                 # 最大序列長度（可調）
    block_size: 16                      # KV block 大小（可調）
    max_num_seqs: 256                   # 最大並發序列數（可調）
    # vLLM API 端點配置
    host: "127.0.0.1"
    port: 8000

  ec2:
    instance_type: "p4d.24xlarge"
    region: "us-east-1"
    ami_id: "ami-xxxxxxxx"
    # EC2 上也使用相同的 vLLM 配置
    vllm_config: "same_as_local"

  bedrock:
    region: "us-east-1"
    model_id: "qwen-qwen2.5-coder-32b-instruct"

output:
  raw_data: "./results/raw"
  report: "./results/report.md"
  plots: "./results/plots"
```

---

## 6. 實作細節

### 6.1 本地部署 (Local)

#### 6.1.1 推論框架: vLLM

選擇 **vLLM** 作為本地部署的推論框架，原因：

| 優勢 | 說明 |
|-----|-----|
| **高效能** | PagedAttention 技術減少記憶體浪費 |
| **高吞吐量** | 連續批處理 (Continuous Batching) 提升 GPU 利用率 |
| **生產級** | 廣泛用於實際部署，社群活躍 |
| **易於比較** | EC2 也可使用相同配置，確保公平比較 |

#### 6.1.2 vLLM 參數配置

```yaml
# config.yaml 中的 vLLM 配置
vllm:
  # === 固定參數（確保公平比較）===
  tensor_parallel_size: 1              # 張量並行度（單卡固定為 1）
  gpu_memory_utilization: 0.9         # GPU 記憶體使用率（90%）
  dtype: "bfloat16"                   # 資料類型（精度與效能平衡）
  quantization: null                  # 不使用量化（確保輸出品質一致）

  # === 可調參數（保留彈性）===
  max_model_len: 8192                 # 最大序列長度（依模型調整）
  block_size: 16                      # KV cache block 大小
  max_num_seqs: 256                   # 最大並發序列數（影響吞吐量）

  # === API 服務配置 ===
  host: "127.0.0.1"
  port: 8000
```

**參數選擇理由**：

| 參數 | 值 | 理由 |
|-----|---|-----|
| `tensor_parallel_size=1` | 1 | 目前硬體限制（單 GB10） |
| `gpu_memory_utilization=0.9` | 0.9 | 最大化利用但保留 10% 安全邊際 |
| `dtype=bfloat16` | bfloat16 | GB10 原生支援，精度足夠 |
| `quantization=null` | none | **關鍵**：確保與 Bedrock 輸出品質一致 |

**⚠️ 為什麼不使用量化？**

量化（如 4-bit/8-bit）雖然可以減少記憶體使用和提升速度，但會影響輸出品質。更重要的是：

1. **Bedrock 實作不透明**：AWS Bedrock API 的內部實作（包括是否使用量化）對客戶不透明
2. **公平比較原則**：無法確保 Bedrock 是否使用量化，因此本地/EC2 也不應該使用
3. **控制變量**：所有部署方式應該使用**相同的模型精度** (bfloat16)，才能進行公平比較
4. **測試目標**：本實驗目標是比較部署方式，而非優化技術

因此，本地和 EC2 部署都使用 **bfloat16 精度，不量化**，以確保與 Bedrock 的比較具有意義。

#### 6.1.3 vLLM 部署方式

##### 方式 1: OpenAI-Compatible API Server (推薦)

```bash
# 啟動 vLLM 伺服器
python -m vllm.entrypoints.openai.api_server \
    --model /path/to/qwen3-code-30b \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.9 \
    --dtype bfloat16 \
    --max-model-len 8192 \
    --block-size 16 \
    --max-num-seqs 256 \
    --host 127.0.0.1 \
    --port 8000
```

```python
# 使用 OpenAI client 呼叫本地 vLLM
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="dummy"  # vLLM 不需要真實 API key
)

response = client.chat.completions.create(
    model="qwen3-code-30b",
    messages=[{"role": "user", "content": prompt}],
    max_tokens=512,
)
```

##### 方式 2: 直接使用 vLLM Python API

```python
from vllm import LLM, SamplingParams

# 初始化模型
llm = LLM(
    model="/path/to/qwen3-code-30b",
    tensor_parallel_size=1,
    gpu_memory_utilization=0.9,
    dtype="bfloat16",
    max_model_len=8192,
)

# 推理
sampling_params = SamplingParams(
    temperature=0.7,
    max_tokens=512,
)
outputs = llm.generate([prompt], sampling_params)
```

#### 6.1.4 實作考量

```python
# 本地評估器實作（使用 vLLM API Server）
import time
from openai import OpenAI

class LocalEvaluator:
    def __init__(self, config):
        # 啟動 vLLM 伺服器（或檢查是否已運行）
        self._ensure_vllm_server(config)

        # 初始化 client
        self.client = OpenAI(
            base_url=f"http://{config['host']}:{config['port']}/v1",
            api_key="dummy"
        )
        self.config = config

    def _ensure_vllm_server(self, config):
        # 檢查 vLLM 是否已運行
        # 若否，啟動 vLLM 伺服器
        pass

    def generate(self, prompt, max_tokens=512):
        start_time = time.time()

        response = self.client.chat.completions.create(
            model="qwen3-code-30b",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.7,
        )

        end_time = time.time()
        latency = end_time - start_time

        return {
            'output': response.choices[0].message.content,
            'latency': latency,
            'input_tokens': response.usage.prompt_tokens,
            'output_tokens': response.usage.completion_tokens,
        }
```

### 6.2 EC2 部署

#### 6.2.1 實作方式選項

| 選項 | 說明 | 優點 | 缺點 |
|-----|-----|-----|-----|
| **直接 SSH** | 在 EC2 上執行 vLLM 伺服器，透過 HTTP API 呼叫 | 簡單直接、與本地相同配置 | 需要管理 EC2 生命週期 |
| **SageMaker** | 使用 SageMaker 部署端點 | 企業級功能、自動擴展 | 設定複雜、成本較高 |
| **ECS/EKS** | 容器化部署 vLLM | 可擴展、易於管理 | 過度工程 |

**推薦**: 使用 **直接 SSH + vLLM API Server**，確保與本地部署使用相同的 vLLM 配置，達成公平比較。

#### 6.2.2 vLLM 配置一致性

為確保 **本地 vs EC2** 的效能比較公平性，EC2 上必須使用**相同的 vLLM 配置**：

```yaml
# EC2 上的 vLLM 啟動指令（與本地相同）
python -m vllm.entrypoints.openai.api_server \
    --model /path/to/qwen3-code-30b \
    --tensor-parallel-size 1 \        # 或根據 GPU 數量調整
    --gpu-memory-utilization 0.9 \
    --dtype bfloat16 \
    --max-model-len 8192 \
    --block-size 16 \
    --max-num-seqs 256 \
    --host 0.0.0.0 \                   # 接受外部連線
    --port 8000
```

#### 6.2.3 實作考量

```python
# EC2 評估器實作（透過 HTTP 呼叫 EC2 上的 vLLM）
import time
from openai import OpenAI
import boto3

class EC2Evaluator:
    def __init__(self, config):
        # 1. 啟動 EC2 執行個體（若尚未運行）
        self.ec2_client = boto3.client('ec2', region_name=config['region'])
        self.instance_id = self._ensure_instance_running(config)

        # 2. 等待 vLLM 伺服器啟動
        self.vllm_url = f"http://{self._get_public_ip()}:8000/v1"
        self._wait_for_vllm_ready()

        # 3. 初始化 client（與本地使用相同的 API）
        self.client = OpenAI(
            base_url=self.vllm_url,
            api_key="dummy"
        )

    def _ensure_instance_running(self, config):
        # 檢查是否有運行中的執行個體
        # 若無，使用 boto3 啟動新執行個體
        # 設定 security group 允許 port 8000
        pass

    def _wait_for_vllm_ready(self):
        # 等待 vLLM 服務健康檢查通過
        pass

    def generate(self, prompt, max_tokens=512):
        # 與 LocalEvaluator 相同的呼叫方式
        start_time = time.time()

        response = self.client.chat.completions.create(
            model="qwen3-code-30b",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.7,
        )

        end_time = time.time()
        return {
            'output': response.choices[0].message.content,
            'latency': end_time - start_time,
            'input_tokens': response.usage.prompt_tokens,
            'output_tokens': response.usage.completion_tokens,
        }
```

#### 6.2.4 EC2 成本追蹤

```python
# 追蹤 EC2 執行個體的運行時間和成本
class EC2CostTracker:
    def __init__(self, instance_type, region):
        # EC2 按小時費率
        self.hourly_rate = {
            'p4d.24xlarge': 32.77,      # us-east-1
            'p5.48xlarge': 98.68,       # 未來可能用於 480B
        }[instance_type]

        self.start_time = None

    def start(self):
        self.start_time = time.time()

    def get_cost(self):
        """計算從 start 到現在的成本"""
        if self.start_time is None:
            return 0
        hours = (time.time() - self.start_time) / 3600
        return hours * self.hourly_rate
```
        pass

    def generate(self, prompt):
        # 透過 SSH 執行推論
        result = self._ssh_execute(
            f"python generate.py '{prompt}'"
        )
        return result
```

#### 6.2.5 Python 依賴套件

```txt
# requirements.txt

# 核心框架
vllm>=0.6.0              # vLLM 推論框架
torch>=2.5.0             # PyTorch (CUDA 版本)
transformers>=4.45.0     # Hugging Face Transformers (用於模型載入)

# API 客戶端
openai>=1.50.0           # OpenAI API 客戶端 (用於呼叫 vLLM)
boto3>=1.35.0            # AWS SDK (用於 Bedrock 和 EC2)

# 配置與工具
pyyaml>=6.0              # YAML 配置檔案解析
click>=8.1               # 命令列介面 (CLI)
rich>=13.7               # 終端機美化和進度條

# 數據處理與視覺化
pandas>=2.2.0            # 數據分析
matplotlib>=3.9.0        # 圖表繪製
plotly>=5.20.0           # 互動式圖表
numpy>=1.26.0            # 數值計算

# 測試工具
pytest>=8.0.0            # 單元測試
pytest-asyncio>=0.23.0   # 非同步測試支援

# EC2 相關
paramiko>=3.4.0          # SSH 連線 (用於 EC2 遠端操作)
```

**安裝指令**：

```bash
# 基礎安裝
pip install -r requirements.txt

# 或使用特定 CUDA 版本的 PyTorch (推薦)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# vLLM 安裝 (開發版本，支援最新功能)
pip install vllm --extra-index-url https://huggingface.github.io/autogptq-index/whl/cu124/
```

### 6.3 Bedrock API

#### 6.3.1 實作重點

```python
# Bedrock 評估器實作
import boto3
import time

class BedrockEvaluator:
    def __init__(self, config):
        self.client = boto3.client('bedrock-runtime',
                                   region_name=config['region'])
        self.model_id = config['model_id']

    def generate(self, prompt, max_tokens=512):
        start_time = time.time()

        response = self.client.invoke_model(
            modelId=self.model_id,
            contentType="application/json",
            accept="application/json",
            body=json.dumps({
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0.7,
            })
        )

        end_time = time.time()
        latency = end_time - start_time

        result = json.loads(response['body'].read())
        return {
            'output': result['completion'],
            'latency': latency,
            'input_tokens': result.get('prompt_tokens', 0),
            'output_tokens': result.get('completion_tokens', 0),
        }
```

#### 6.3.2 成本計算

```python
# Bedrock 成本計算 (假設費率)
BEDROCK_PRICING = {
    'qwen-32b': {
        'input': 0.0015,  # per 1K tokens
        'output': 0.004,  # per 1K tokens
    }
}

def calculate_bedrock_cost(input_tokens, output_tokens, model_id):
    pricing = BEDROCK_PRICING[model_id]
    cost = (
        (input_tokens / 1000) * pricing['input'] +
        (output_tokens / 1000) * pricing['output']
    )
    return cost
```

### 6.4 並發測試實作

#### 6.4.1 並發測試框架

```python
# evaluators/concurrent_tester.py
import asyncio
import time
from typing import List, Dict, Any
from dataclasses import dataclass
import numpy as np

@dataclass
class ConcurrentTestResult:
    """並發測試結果"""
    concurrent_level: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    latencies: List[float]
    error_rate: float
    mean_latency: float
    p50_latency: float
    p95_latency: float
    p99_latency: float
    throughput: float  # requests/秒

class ConcurrentTester:
    """並發測試執行器"""

    def __init__(self, evaluator, test_cases: List[Dict]):
        self.evaluator = evaluator
        self.test_cases = test_cases

    async def run_concurrent_test(
        self,
        concurrent_level: int,
        test_duration: int = 300,  # 5 分鐘
        test_case_indices: List[int] = None
    ) -> ConcurrentTestResult:
        """
        執行並發測試

        Args:
            concurrent_level: 並發數
            test_duration: 測試持續時間（秒）
            test_case_indices: 要測試的案例索引，None 表示使用所有案例
        """
        # 選擇測試案例
        if test_case_indices is None:
            test_cases = self.test_cases
        else:
            test_cases = [self.test_cases[i] for i in test_case_indices]

        # 準備請求佇列
        results = []
        errors = []
        start_time = time.time()

        # 建立並發任務
        tasks = []
        for i in range(concurrent_level):
            task = self._worker(
                worker_id=i,
                test_cases=test_cases,
                end_time=start_time + test_duration,
                results=results,
                errors=errors
            )
            tasks.append(task)

        # 執行所有並發任務
        await asyncio.gather(*tasks, return_exceptions=True)

        # 計算統計
        actual_duration = time.time() - start_time
        latencies = [r['latency'] for r in results]

        return ConcurrentTestResult(
            concurrent_level=concurrent_level,
            total_requests=len(results) + len(errors),
            successful_requests=len(results),
            failed_requests=len(errors),
            latencies=latencies,
            error_rate=len(errors) / (len(results) + len(errors)) if results + errors else 0,
            mean_latency=np.mean(latencies) if latencies else 0,
            p50_latency=np.percentile(latencies, 50) if latencies else 0,
            p95_latency=np.percentile(latencies, 95) if latencies else 0,
            p99_latency=np.percentile(latencies, 99) if latencies else 0,
            throughput=len(results) / actual_duration
        )

    async def _worker(
        self,
        worker_id: int,
        test_cases: List[Dict],
        end_time: float,
        results: List,
        errors: List
    ):
        """工作執行緒：持續發送請求直到測試結束"""
        case_index = 0

        while time.time() < end_time:
            try:
                # 循環使用測試案例
                test_case = test_cases[case_index % len(test_cases)]
                case_index += 1

                # 執行推論
                start = time.time()
                result = self.evaluator.generate(
                    prompt=test_case['task'],
                    max_tokens=test_case.get('max_tokens', 512)
                )
                latency = time.time() - start

                results.append({
                    'worker_id': worker_id,
                    'test_case_id': test_case.get('id'),
                    'latency': latency,
                    'input_tokens': result['input_tokens'],
                    'output_tokens': result['output_tokens'],
                })

            except Exception as e:
                errors.append({
                    'worker_id': worker_id,
                    'error': str(e),
                    'timestamp': time.time()
                })
                # 發生錯誤時稍等一下再重試
                await asyncio.sleep(1)

    async def run_concurrent_matrix(
        self,
        concurrent_levels: List[int] = [1, 5, 10, 20, 50, 100],
        test_duration: int = 300
    ) -> Dict[int, ConcurrentTestResult]:
        """
        執行完整的並發測試矩陣

        Returns:
            {concurrent_level: ConcurrentTestResult}
        """
        results = {}

        for level in concurrent_levels:
            print(f"\n{'='*60}")
            print(f"執行並發測試: {level} 並發")
            print(f"{'='*60}")

            result = await self.run_concurrent_test(
                concurrent_level=level,
                test_duration=test_duration
            )

            results[level] = result

            # 輸出摘要
            print(f"\n結果摘要:")
            print(f"  成功請求: {result.successful_requests}")
            print(f"  失敗請求: {result.failed_requests}")
            print(f"  錯誤率: {result.error_rate*100:.2f}%")
            print(f"  平均延遲: {result.mean_latency:.3f}s")
            print(f"  P95 延遲: {result.p95_latency:.3f}s")
            print(f"  吞吐量: {result.throughput:.2f} req/s")

        return results
```

#### 6.4.2 輸入長度測試實作

```python
# evaluators/length_tester.py
from typing import List, Dict
import numpy as np

class LengthTester:
    """輸入長度測試執行器"""

    def __init__(self, evaluator):
        self.evaluator = evaluator

    def run_length_test(
        self,
        test_cases_by_length: Dict[str, List[Dict]],
        runs_per_case: int = 10
    ) -> Dict[str, Dict]:
        """
        執行不同輸入長度的測試

        Args:
            test_cases_by_length: {'short': [...], 'medium': [...], 'long': [...]}
            runs_per_case: 每個案例執行次數

        Returns:
            {
                'short': {'mean_latency': ..., 'p95_latency': ..., ...},
                'medium': {...},
                'long': {...}
            }
        """
        results = {}

        for length_category, test_cases in test_cases_by_length.items():
            print(f"\n{'='*60}")
            print(f"測試 {length_category} 輸入長度 ({len(test_cases)} 個案例)")
            print(f"{'='*60}")

            all_latencies = []
            all_ttfts = []
            all_tokens = []

            # 對每個案例執行多次
            for case in test_cases:
                for run in range(runs_per_case):
                    try:
                        result = self.evaluator.generate(
                            prompt=case['task'],
                            max_tokens=case.get('max_tokens', 512)
                        )

                        all_latencies.append(result['latency'])
                        all_tokens.append(result['input_tokens'])

                        # 如果有 TTFT 資訊
                        if 'ttft' in result:
                            all_ttfts.append(result['ttft'])

                    except Exception as e:
                        print(f"  ✗ 案例 {case.get('id')} 執行 {run+1} 失敗: {e}")

            # 計算統計
            results[length_category] = {
                'num_cases': len(test_cases),
                'successful_runs': len(all_latencies),
                'mean_input_tokens': np.mean(all_tokens) if all_tokens else 0,
                'mean_latency': np.mean(all_latencies) if all_latencies else 0,
                'p50_latency': np.percentile(all_latencies, 50) if all_latencies else 0,
                'p95_latency': np.percentile(all_latencies, 95) if all_latencies else 0,
                'p99_latency': np.percentile(all_latencies, 99) if all_latencies else 0,
                'std_latency': np.std(all_latencies) if all_latencies else 0,
                'mean_ttft': np.mean(all_ttfts) if all_ttfts else None,
            }

            # 輸出摘要
            print(f"\n{length_category.upper()} 結果摘要:")
            print(f"  成功執行: {results[length_category]['successful_runs']}")
            print(f"  平均輸入 tokens: {results[length_category]['mean_input_tokens']:.0f}")
            print(f"  平均延遲: {results[length_category]['mean_latency']:.3f}s")
            print(f"  P95 延遲: {results[length_category]['p95_latency']:.3f}s")

        return results

    def analyze_length_impact(self, length_results: Dict[str, Dict]) -> Dict:
        """
        分析輸入長度對效能的影響
        """
        # 計算延遲隨長度的變化
        short_lat = length_results.get('short', {}).get('mean_latency', 0)
        medium_lat = length_results.get('medium', {}).get('mean_latency', 0)
        long_lat = length_results.get('long', {}).get('mean_latency', 0)

        # 計算增長率
        short_to_medium_growth = (
            (medium_lat - short_lat) / short_lat * 100
            if short_lat > 0 else 0
        )
        medium_to_long_growth = (
            (long_lat - medium_lat) / medium_lat * 100
            if medium_lat > 0 else 0
        )

        return {
            'short_to_medium_growth_pct': short_to_medium_growth,
            'medium_to_long_growth_pct': medium_to_long_growth,
            'is_linear_growth': abs(short_to_medium_growth - medium_to_long_growth) < 20,
        }
```

#### 6.4.3 綜合測試執行器

```python
# evaluate.py 主程式的綜合測試部分
async def run_comprehensive_tests(evaluators: Dict[str, BaseEvaluator]):
    """
    執行完整的綜合測試（並發 × 長度）

    Args:
        evaluators: {'local': LocalEvaluator, 'ec2': EC2Evaluator, 'bedrock': BedrockEvaluator}
    """
    # 載入測試案例
    test_cases = load_test_cases()

    # 依長度分組
    test_cases_by_length = {
        'short': [c for c in test_cases if c.get('subcategory') == 'short'],
        'medium': [c for c in test_cases if c.get('subcategory') == 'medium'],
        'long': [c for c in test_cases if c.get('subcategory') == 'long'],
    }

    all_results = {}

    # 對每種部署方式執行測試
    for deployment_name, evaluator in evaluators.items():
        print(f"\n\n{'#'*80}")
        print(f"# 測試部署方式: {deployment_name.upper()}")
        print(f"{'#'*80}\n")

        deployment_results = {
            'deployment': deployment_name,
            'concurrent_tests': {},
            'length_tests': {},
        }

        # 1. 執行並發測試
        print("\n" + "="*80)
        print("階段 1: 並發測試")
        print("="*80)

        concurrent_tester = ConcurrentTester(evaluator, test_cases['short'])
        concurrent_results = await concurrent_tester.run_concurrent_matrix(
            concurrent_levels=[1, 5, 10, 20, 50],
            test_duration=300  # 5 分鐘
        )
        deployment_results['concurrent_tests'] = concurrent_results

        # 2. 執行輸入長度測試
        print("\n" + "="*80)
        print("階段 2: 輸入長度測試")
        print("="*80)

        length_tester = LengthTester(evaluator)
        length_results = length_tester.run_length_test(
            test_cases_by_length=test_cases_by_length,
            runs_per_case=10
        )
        deployment_results['length_tests'] = length_results

        # 3. 分析長度影響
        length_analysis = length_tester.analyze_length_impact(length_results)
        deployment_results['length_analysis'] = length_analysis

        all_results[deployment_name] = deployment_results

    # 4. 產生比較報告
    generate_comparison_report(all_results)

    return all_results

def generate_comparison_report(all_results: Dict):
    """產生三種部署方式的比較報告"""
    print("\n\n" + "="*80)
    print("綜合比較報告")
    print("="*80)

    # 並發效能比較
    print("\n## 並發效能比較\n")
    print(f"{'並發數':<10} {'Local':<15} {'EC2':<15} {'Bedrock':<15}")
    print("-"*60)

    for level in [1, 5, 10, 20, 50]:
        local_lat = all_results['local']['concurrent_tests'][level].mean_latency
        ec2_lat = all_results['ec2']['concurrent_tests'][level].mean_latency
        bedrock_lat = all_results['bedrock']['concurrent_tests'][level].mean_latency

        print(f"{level:<10} {local_lat:<15.3f} {ec2_lat:<15.3f} {bedrock_lat:<15.3f}")

    # 輸入長度影響比較
    print("\n## 輸入長度影響比較\n")
    print(f"{'長度':<10} {'Local':<15} {'EC2':<15} {'Bedrock':<15}")
    print("-"*60)

    for length in ['short', 'medium', 'long']:
        local_lat = all_results['local']['length_tests'][length]['mean_latency']
        ec2_lat = all_results['ec2']['length_tests'][length]['mean_latency']
        bedrock_lat = all_results['bedrock']['length_tests'][length]['mean_latency']

        print(f"{length:<10} {local_lat:<15.3f} {ec2_lat:<15.3f} {bedrock_lat:<15.3f}")
```

#### 6.4.4 測試配置檔案

```yaml
# config/tests.yaml - 測試配置

# 並發測試配置
concurrent_tests:
  levels: [1, 5, 10, 20, 50, 100]      # 並發數等級
  duration: 300                         # 每個等級的測試時間（秒）
  warmup_duration: 30                   # 預熱時間（秒）
  test_case_sampling: "random"          # 測試案例選擇方式
  num_samples_per_level: 50             # 每個等級使用的案例數

# 輸入長度測試配置
length_tests:
  categories:
    short:
      min_tokens: 50
      max_tokens: 200
      num_cases: 8
    medium:
      min_tokens: 200
      max_tokens: 500
      num_cases: 10
    long:
      min_tokens: 500
      max_tokens: 2000
      num_cases: 8
    very_long:
      min_tokens: 2000
      max_tokens: 4096
      num_cases: 5
  runs_per_case: 10                     # 每個案例執行次數

# 綜合測試配置
combined_tests:
  # (並發, 長度) 組合矩陣
  # ○ = 完整測試, ◆ = 壓力測試, ✗ = 跳過
  matrix:
    - concurrent: 1
      lengths: [short, medium, long]
      priority: "must"
    - concurrent: 5
      lengths: [short, medium, long]
      priority: "must"
    - concurrent: 10
      lengths: [short, medium, long]
      priority: "must"
    - concurrent: 20
      lengths: [short, medium]
      priority: "optional"
    - concurrent: 50
      lengths: [short]
      priority: "optional"

# 成效標準
performance_criteria:
  max_p95_latency: 5.0                  # P95 延遲上限（秒）
  max_error_rate: 0.05                   # 最大錯誤率 5%
  min_throughput: 1.0                    # 最小吞吐量（req/s）

# 資源監控
resource_monitoring:
  enabled: true
  metrics:
    - gpu_memory_usage
    - gpu_utilization
    - cpu_usage
    - system_memory
  interval: 1                           # 採樣間隔（秒）
```

---

## 7. 結果解釋與分析框架

### 7.1 指標定義與計算

#### 7.1.1 效能指標

##### 延遲 (Latency)

**定義**: 從發送請求到收到完整回應的總時間

**計算方式**:
```python
latency = end_time - start_time  # 單位: 毫秒 (ms) 或 秒 (s)

# 統計指標
mean_latency = sum(latencies) / len(latencies)              # 平均延遲
p50_latency = np.percentile(latencies, 50)                  # 中位數
p95_latency = np.percentile(latencies, 95)                  # 95th 百分位
p99_latency = np.percentile(latencies, 99)                  # 99th 百分位
std_latency = np.std(latencies)                             # 標準差
```

**解釋**:
- **平均延遲**: 代表一般使用者的體驗
- **P95 延遲**: 95% 的請求會在此時間內完成，代表最差情況下的體驗
- **P99 延遲**: 關鍵 SLA 指標，用於判斷系統穩定性
- **標準差**: 延遲的波動程度，越小表示越穩定

**實際意義**:
| 延遲範圍 | 使用體驗 | 適用情境 |
|---------|---------|---------|
| < 1 秒 | 即時回應，體驗極佳 | 程式碼補全 |
| 1-3 秒 | 可接受，稍有等待 | 函數生成 |
| 3-10 秒 | 明顯等待，需耐心 | 複雜模組生成 |
| > 10 秒 | 等待過久，影響工作流 | 長上下文生成 |

##### 首字延遲 (Time to First Token, TTFT)

**定義**: 從發送請求到收到第一個輸出 token 的時間

**計算方式**:
```python
# 需要串流輸出支援
start_time = time.time()
first_token_time = None

for token in stream_generate(prompt):
    if first_token_time is None:
        first_token_time = time.time()
        ttft = first_token_time - start_time
```

**解釋**:
- **感知速度**: 使用者感覺到的回應速度
- **預處理時間**: 反映模型載入、推理準備的時間

##### Token 產生速度 (Tokens Per Second, TPS)

**定義**: 每秒產生的輸出 token 數量

**計算方式**:
```python
tps = output_tokens / (latency - ttft)  # 扣除首字延遲

# 或使用串流測量
tps_stream = output_tokens / (last_token_time - first_token_time)
```

**解釋**:
- **生成效率**: 數值越高表示生成速度越快
- **預估值**: 對於長輸出，可用此估算總時間

##### 吞吐量 (Throughput)

**定義**: 單位時間內能處理的請求數量

**計算方式**:
```python
# 單一請求串行處理
throughput_sequential = 1 / mean_latency  # requests/秒

# 並發處理
throughput_concurrent = num_completed_requests / test_duration  # requests/秒

# 常用單位轉換
throughput_per_minute = throughput * 60
throughput_per_hour = throughput * 3600
```

**解釋**:
- **系統容量**: 代表系統能同時服務多少使用者
- **並發能力**: 在並發測試中特別重要

#### 7.1.2 成本指標

##### 單次推論成本

**計算方式**:
```python
# 本地部署
cost_per_inference_local = monthly_hardware_cost / (monthly_requests * 30)

# EC2
cost_per_inference_ec2 = hourly_rate * runtime_hours / total_requests

# Bedrock
cost_per_inference_bedrock = (
    (input_tokens / 1000) * input_price +
    (output_tokens / 1000) * output_price
)
```

**解釋**:
- **邊際成本**: 每多一次請求增加的成本
- **固定成本分攤**: 本地部署的硬體成本需分攤到每次請求

##### 每千次推論成本 (Cost per 1K Inferences)

**計算方式**:
```python
cost_per_1k = cost_per_inference * 1000
```

**解釋**: 便於比較和理解的單位

##### 月度總成本

**計算方式**:
```python
# 本地部署
monthly_cost_local = (
    hardware_depreciation +    # 硬體折舊
    power_cost +               # 電力
    maintenance_cost +         # 維護人力
    facility_cost              # 機房空間
)

# EC2
monthly_cost_ec2 = hourly_rate * 24 * 30  # 假設 24/7 運行

# Bedrock
monthly_cost_bedrock = cost_per_inference * monthly_requests
```

#### 7.1.3 操作性指標

##### 設置時間 (Setup Time)

**定義**: 從開始到可以使用的時間

**計算方式**:
```python
# 記錄各階段的時間
setup_phases = {
    "environment": time_spent_on_environment,  # 環境設置
    "model_download": time_spent_on_download,  # 模型下載
    "configuration": time_spent_on_config,     # 配置調整
    "testing": time_spent_on_testing,          # 測試驗證
}
total_setup_time = sum(setup_phases.values())
```

**解釋**:
- **即時成本**: 影響專案啟動速度
- **人力投入**: 反映設置複雜度

##### 維護工時 (Maintenance Hours)

**定義**: 每月需要投入的維護時間

**計算方式**:
```python
# 追蹤維護活動
maintenance_tasks = {
    "updates": hours_spent_on_updates,        # 更新升級
    "monitoring": hours_spent_on_monitoring,  # 監控檢查
    "troubleshooting": hours_spent_on_fixes,  # 故障排除
    "optimization": hours_spent_on_tuning,    # 效能調優
}
monthly_maintenance_hours = sum(maintenance_tasks.values())
```

**解釋**:
- **隱藏成本**: 維護人力 × 時薪 = 實際成本
- **可靠性**: 頻繁維護表示系統不穩定

---

### 7.2 統計分析與誤差範圍

#### 7.2.1 置信區間 (Confidence Interval)

**定義**: 真實值有 95% 機率落入的範圍

**計算方式**:
```python
import scipy.stats as stats

def calculate_confidence_interval(data, confidence=0.95):
    """計算 95% 置信區間"""
    n = len(data)
    mean = np.mean(data)
    std_err = stats.sem(data)  # 標準誤差

    # t 分佈的臨界值
    h = std_err * stats.t.ppf((1 + confidence) / 2, n - 1)

    return {
        'mean': mean,
        'lower': mean - h,
        'upper': mean + h,
        'margin_of_error': h
    }

# 範例
latency_ci = calculate_confidence_interval(latencies)
print(f"平均延遲: {latency_ci['mean']:.2f} ± {latency_ci['margin_of_error']:.2f} ms")
print(f"95% 置信區間: [{latency_ci['lower']:.2f}, {latency_ci['upper']:.2f}]")
```

**解釋**:
- **結果可靠性**: 置信區間越窄，測量越精確
- **比較依據**: 如果兩個方案的置信區間不重疊，代表有顯著差異

**視覺化呈現**:
```
Local:  2.3 ━━━━━━━━━━━━━━━━━━━━━ [2.1, 2.5]
EC2:    2.5 ━━━━━━━━━━━━━━━━━━━━━ [2.3, 2.7]
Bedrock:1.8 ━━━━━━━━━━━━━━━━━━━━━ [1.6, 2.0]
        └─────────────────────────────────────►
              1.6   1.8   2.0   2.2   2.4   2.6   2.8
```

#### 7.2.2 顯著性檢定 (Hypothesis Testing)

**定義**: 判斷兩種部署方式的差異是否具統計顯著性

**計算方式**:
```python
from scipy import stats

def compare_deployments(data1, data2, method='ttest'):
    """
    比較兩種部署方式是否有顯著差異
    """
    if method == 'ttest':
        # 獨立樣本 t 檢定
        statistic, p_value = stats.ttest_ind(data1, data2)

    return {
        'statistic': statistic,
        'p_value': p_value,
        'significant': p_value < 0.05,  # p < 0.05 表示顯著
        'effect_size': (np.mean(data1) - np.mean(data2)) / np.std(data1)  # Cohen's d
    }

# 範例
result = compare_deployments(local_latencies, bedrock_latencies)
if result['significant']:
    print(f"✓ 有顯著差異 (p={result['p_value']:.4f})")
    print(f"  效果大小: {result['effect_size']:.2f}")
else:
    print(f"✗ 無顯著差異 (p={result['p_value']:.4f})")
```

**解釋**:
- **p 值 < 0.05**: 有 95% 信心認為差異不是隨機造成的
- **效果大小 (Effect Size)**: 差異的實際重要性
  - |d| < 0.2: 小效果
  - |d| = 0.5: 中等效果
  - |d| > 0.8: 大效果

**呈現格式**:
```markdown
| 比較組 | p 值 | 顯著性 | 效果大小 | 結論 |
|-------|------|-------|---------|-----|
| Local vs Bedrock | 0.001 | ✓ 顯著 | 1.2 | Bedrock 明顯較快 |
| Local vs EC2 | 0.152 | ✗ 不顯著 | 0.3 | 無明顯差異 |
```

#### 7.2.3 異常值檢測 (Outlier Detection)

**定義**: 識別不合常理的測試結果

**計算方式**:
```python
def detect_outliers(data, method='iqr'):
    """
    檢測異常值
    """
    if method == 'iqr':
        # 四分位距法 (IQR)
        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = [x for x in data if x < lower or x > upper]

    elif method == 'zscore':
        # Z-score 法
        z_scores = np.abs((data - np.mean(data)) / np.std(data))
        outliers = data[z_scores > 3]

    return {
        'outliers': outliers,
        'count': len(outliers),
        'percentage': len(outliers) / len(data) * 100
    }

# 範例
outlier_result = detect_outliers(latencies)
if outlier_result['count'] > 0:
    print(f"⚠ 發現 {outlier_result['count']} 個異常值 ({outlier_result['percentage']:.1f}%)")
    print(f"  異常值: {outlier_result['outliers']}")
```

**處理策略**:
- **異常值比例 < 5%**: 可能是正常波動，保留
- **異常值比例 5-10%**: 需要調查原因
- **異常值比例 > 10%**: 系統可能不穩定

#### 7.2.4 重複性測試 (Reproducibility)

**定義**: 驗證測試結果的可重複性

**計算方式**:
```python
def test_reproducibility(results1, results2, threshold=0.1):
    """
    測試兩次獨立測試的結果是否一致
    """
    mean1, mean2 = np.mean(results1), np.mean(results2)

    # 相對差異
    relative_diff = abs(mean1 - mean2) / mean1

    return {
        'reproducible': relative_diff < threshold,
        'relative_difference': relative_diff,
        'mean1': mean1,
        'mean2': mean2
    }

# 範例：在不同時間點重新測試
repro_result = test_reproducibility(latencies_day1, latencies_day2)
if repro_result['reproducible']:
    print(f"✓ 結果可重複 (差異: {repro_result['relative_difference']*100:.1f}%)")
else:
    print(f"✗ 結果不一致 (差異: {repro_result['relative_difference']*100:.1f}%)")
```

---

### 7.3 結果視覺化與呈現

#### 7.3.1 效能比較圖表

##### 箱型圖 (Box Plot) - 延遲分布

```python
import matplotlib.pyplot as plt
import seaborn as sns

fig, ax = plt.subplots(figsize=(10, 6))

# 準備資料
data = {
    'Local': local_latencies,
    'EC2': ec2_latencies,
    'Bedrock': bedrock_latencies
}

# 繪製箱型圖
sns.boxplot(data=list(data.values()), labels=list(data.keys()), ax=ax)

# 添加誤差線
ax.set_ylabel('延遲 (秒)')
ax.set_title('三種部署方式的延遲分布比較')
ax.grid(axis='y', alpha=0.3)

plt.savefig('results/plots/latency_boxplot.png', dpi=300)
```

**解釋**:
- **箱體**: 中間 50% 的數據分布
- **中線**: 中位數
- **鬚鬚**: 數據範圍 (排除異常值)
- **黑點**: 異常值

##### 長條圖 (Bar Chart) - 平均效能

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# 準備資料
metrics = {
    '平均延遲 (秒)': [local_mean, ec2_mean, bedrock_mean],
    '吞吐量 (req/min)': [local_tput, ec2_tput, bedrock_tput],
    'TPS': [local_tps, ec2_tps, bedrock_tps]
}

deployments = ['Local', 'EC2', 'Bedrock']
colors = ['#3498db', '#e74c3c', '#2ecc71']

# 繪製三個子圖
for ax, (metric, values) in zip(axes, metrics.items()):
    bars = ax.bar(deployments, values, color=colors, alpha=0.7)

    # 添加數值標籤
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.2f}', ha='center', va='bottom')

    ax.set_ylabel(metric)
    ax.set_title(metric)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('results/plots/performance_comparison.png', dpi=300)
```

##### 雷達圖 (Radar Chart) - 多維度比較

```python
import matplotlib.pyplot as plt
from math import pi

# 正規化指標 (0-1 範圍，越高越好)
categories = ['平均延遲', '吞吐量', '成本效益', '設置便利性', '維護簡單性']

# Local
local_values = [0.6, 0.7, 0.9, 0.3, 0.4]  # 需要反轉延遲和成本
# EC2
ec2_values = [0.5, 0.6, 0.5, 0.6, 0.5]
# Bedrock
bedrock_values = [0.9, 0.8, 0.7, 0.9, 0.9]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))

# 繪製雷達圖
angles = [n / len(categories) * 2 * pi for n in range(len(categories))]
angles += angles[:1]  # 閉合

for values, label, color in zip(
    [local_values, ec2_values, bedrock_values],
    ['Local', 'EC2', 'Bedrock'],
    ['#3498db', '#e74c3c', '#2ecc71']
):
    values += values[:1]
    ax.plot(angles, values, 'o-', linewidth=2, label=label, color=color)
    ax.fill(angles, values, alpha=0.15, color=color)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories)
ax.set_ylim(0, 1)
ax.set_title('三種部署方式的多維度比較')
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

plt.savefig('results/plots/radar_comparison.png', dpi=300, bbox_inches='tight')
```

#### 7.3.2 成本比較圖表

##### 成本曲線圖 (Cost Curve)

```python
fig, ax = plt.subplots(figsize=(12, 6))

# 不同使用量下的成本
requests = np.logspace(1, 6, 100)  # 10 到 1,000,000 請求

# 計算成本
local_cost = np.full_like(requests, 800)  # 固定成本
ec2_cost = requests * 0.24  # 每請求 $0.24
bedrock_cost = requests * 0.015  # 每請求 $0.015

# 繪製曲線
ax.semilogx(requests, local_cost, label='Local (固定)', linewidth=2)
ax.semilogx(requests, ec2_cost, label='EC2', linewidth=2)
ax.semilogx(requests, bedrock_cost, label='Bedrock', linewidth=2)

# 標示損益平衡點
breakeven = np.interp(800, bedrock_cost, requests)
ax.axvline(breakeven, color='gray', linestyle='--', alpha=0.5)
ax.text(breakeven, 1000, f' 損益平衡點\n{breakeven:.0f} 請求/月',
        ha='center', fontsize=10)

ax.set_xlabel('每月請求數')
ax.set_ylabel('月度成本 (USD)')
ax.set_title('不同使用量下的成本比較')
ax.legend()
ax.grid(alpha=0.3)

plt.savefig('results/plots/cost_curve.png', dpi=300)
```

**解釋**:
- **損益平衡點**: 在此使用量下，兩種方案成本相同
- **使用量低於 X**: Bedrock 最經濟
- **使用量高於 Y**: Local 最經濟

#### 7.3.3 情境式儀表板 (Dashboard)

```python
# 互動式 Plotly 圖表
import plotly.graph_objects as go
from plotly.subplots import make_subplots

fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=('延遲比較', '吞吐量比較', '成本分析', '綜合評分'),
    specs=[[{'type': 'box'}, {'type': 'bar'}],
           [{'type': 'scatter'}, {'type': 'radar'}]]
)

# 1. 延遲箱型圖
fig.add_trace(
    go.Box(y=local_latencies, name='Local', marker_color='#3498db'),
    row=1, col=1
)
fig.add_trace(
    go.Box(y=bedrock_latencies, name='Bedrock', marker_color='#2ecc71'),
    row=1, col=1
)

# 2. 吞吐量長條圖
fig.add_trace(
    go.Bar(x=['Local', 'EC2', 'Bedrock'],
           y=[local_tput, ec2_tput, bedrock_tput],
           marker_color=['#3498db', '#e74c3c', '#2ecc71']),
    row=1, col=2
)

# 3. 成本曲線
fig.add_trace(
    go.Scatter(x=requests, y=local_cost, name='Local', mode='lines'),
    row=2, col=1
)
fig.add_trace(
    go.Scatter(x=requests, y=bedrock_cost, name='Bedrock', mode='lines'),
    row=2, col=1
)

# 4. 綜合雷達圖
fig.add_trace(
    go.Scatterpolar(r=local_values + [local_values[0]],
                    theta=categories + [categories[0]],
                    name='Local', line_color='#3498db'),
    row=2, col=2
)

fig.update_layout(height=800, showlegend=True)
fig.write_html('results/plots/interactive_dashboard.html')
```

---

### 7.4 決策建議框架

#### 7.4.1 分數評分系統

建立量化評分系統，讓比較更直觀：

```python
def calculate_scores(results):
    """
    計算每種部署方式的綜合評分
    """
    scores = {}

    for deployment in ['local', 'ec2', 'bedrock']:
        # 效能分數 (0-100)
        latency_score = normalize(results[deployment]['latency'], lower_better=True)
        throughput_score = normalize(results[deployment]['throughput'], higher_better=True)
        performance_score = (latency_score + throughput_score) / 2

        # 成本分數 (0-100)
        cost_score = normalize(results[deployment]['cost'], lower_better=True)

        # 操作性分數 (0-100)
        setup_score = normalize(results[deployment]['setup_time'], lower_better=True)
        maintenance_score = normalize(results[deployment]['maintenance_hours'], lower_better=True)
        operations_score = (setup_score + maintenance_score) / 2

        # 加權總分 (可調整權重)
        weights = {
            'performance': 0.40,  # 效能權重
            'cost': 0.35,         # 成本權重
            'operations': 0.25    # 操作性權重
        }

        total_score = (
            performance_score * weights['performance'] +
            cost_score * weights['cost'] +
            operations_score * weights['operations']
        )

        scores[deployment] = {
            'performance': performance_score,
            'cost': cost_score,
            'operations': operations_score,
            'total': total_score
        }

    return scores

def normalize(value, lower_better=False, min_val=0, max_val=100):
    """正規化到 0-100 範圍"""
    if lower_better:
        return 100 - (value - min_val) / (max_val - min_val) * 100
    else:
        return (value - min_val) / (max_val - min_val) * 100
```

**評分呈現**:
```markdown
### 綜合評分比較

| 部署方式 | 效能 | 成本 | 操作性 | **總分** | 排名 |
|---------|-----|-----|-------|---------|-----|
| **Bedrock** | 92 | 88 | 95 | **91.4** | 🥇 |
| **Local** | 68 | 85 | 42 | **67.8** | 🥈 |
| **EC2** | 62 | 55 | 65 | **59.9** | 🥉 |

**註**: 分數範圍 0-100，越高越好
```

#### 7.4.2 情境式推薦引擎

根據使用者的具體需求給出推薦：

```python
def recommend_by_scenario(requirements):
    """
    根據情境需求推薦部署方式
    """
    monthly_requests = requirements['monthly_requests']
    budget = requirements['budget']
    team_size = requirements['team_size']
    priority = requirements['priority']  # 'performance', 'cost', 'ease'

    recommendations = []

    # 低使用量情境
    if monthly_requests < 1000:
        recommendations.append({
            'scenario': '低使用量 (< 1,000 請求/月)',
            'recommendation': 'Bedrock API',
            'reason': '成本最低，無需維護',
            'estimated_monthly_cost': calculate_bedrock_cost(monthly_requests),
            'confidence': 'high'
        })

    # 中使用量情境
    elif monthly_requests < 10000:
        if priority == 'cost':
            recommendations.append({
                'scenario': '中使用量 (1K-10K 請求/月) - 成本優先',
                'recommendation': 'Bedrock API',
                'reason': '在中等使用量下仍具成本優勢',
                'estimated_monthly_cost': calculate_bedrock_cost(monthly_requests),
                'confidence': 'medium'
            })
        else:
            recommendations.append({
                'scenario': '中使用量 (1K-10K 請求/月) - 效能優先',
                'recommendation': 'EC2 (按需)',
                'reason': '更好的可控性和效能',
                'estimated_monthly_cost': calculate_ec2_cost(monthly_requests),
                'confidence': 'medium'
            })

    # 高使用量情境
    else:
        recommendations.append({
            'scenario': f'高使用量 (> 10K 請求/月)',
            'recommendation': 'Local Deployment',
            'reason': '長期成本優勢明顯',
            'estimated_monthly_cost': calculate_local_cost(monthly_requests),
            'break_even_point': calculate_break_even(),
            'confidence': 'high'
        })

    # 團隊能力考量
    if team_size < 2 and priority != 'cost':
        for rec in recommendations:
            if 'Local' in rec['recommendation']:
                rec['warning'] = '⚠️ 本地部署需要至少 1 位工程師維護'

    return recommendations
```

**情境推薦範例**:

```markdown
## 情境式部署建議

### 情境 1: 小團隊，低使用量

**條件**:
- 每月請求: ~500 次
- 團隊規模: 1-2 人
- 預算: < $100/月
- 優先級: 便利性

**推薦**: ✅ **AWS Bedrock API**

| 評估項目 | 說明 |
|---------|-----|
| **月度成本** | ~$15 (遠低於預算) |
| **設置時間** | ~2 小時 |
| **維護需求** | 幾乎為零 |
| **延遲** | 可接受 (平均 1.8s) |

**理由**: 在低使用量下，API 的按量計費最具成本效益，且無需維護人力。

---

### 情境 2: 大團隊，高使用量

**條件**:
- 每月請求: ~50,000 次
- 團隊規模: 10+ 人
- 預算: $1,000-2,000/月
- 優先級: 效能與成本

**推薦**: ✅ **本地部署 (2×A100)**

| 評估項目 | 說明 |
|---------|-----|
| **月度成本** | ~$1,200 (硬體折舊 + 維護) |
| **設置時間** | ~2 天 |
| **維護需求** | ~4 小時/月 |
| **延遲** | 最優 (平均 2.3s) |

**理由**: 超過損益平衡點 (約 30,000 請求/月) 後，本地部署的成本優勢顯著。

---

### 情境 3: 中等規模，彈性需求

**條件**:
- 每月請求: ~5,000 次 (有波動)
- 團隊規模: 3-5 人
- 預算: $500/月
- 優先級: 彈性擴展

**推薦**: ✅ **AWS EC2 (預留執行個體)**

| 評估項目 | 說明 |
|---------|-----|
| **月度成本** | ~$450 (預留執行個體) |
| **設置時間** | ~1 天 |
| **維護需求** | ~2 小時/月 |
| **延遲** | 與本地相當 (平均 2.5s) |

**理由**: 預留執行個體在中等使用量下成本合理，且可隨需求彈性調整。

---

### 情境 4: 快速驗證，不確定需求

**條件**:
- 每月請求: 不確定 (10-10,000)
- 團隊規模: 任何
- 預算: 盡量低
- 優先級: 快速開始

**推薦**: ✅ **AWS Bedrock API (先導) → 本地部署 (後續)**

**階段性策略**:

| 階段 | 部署方式 | 持續時間 | 月度成本 | 目標 |
|-----|---------|---------|---------|-----|
| **POC** | Bedrock API | 1-2 個月 | $50-200 | 驗證需求 |
| **成長** | Bedrock API | 持續 | 隨量成長 | 觀察使用量 |
| **穩定** | 評估轉換 | - | - | 若 >30K 請求/月，轉本地 |

**理由**: 先用 API 快速驗證，確認需求後再投入硬體成本。

---

## 7.5 決策流程圖

```
開始
  │
  ├─ 每月請求數?
  │   ├─ < 1,000 ──────→ Bedrock API
  │   ├─ 1K-10K ───────→ 預算?
  │   │                   ├─ 低 (<$300) ──→ Bedrock
  │   │                   └─ 高 (>$300) ──→ EC2 預留
  │   └─ > 10K ─────────→ 有維護團隊?
  │                       ├─ 否 ──────────→ Bedrock/EC2
  │                       └─ 是 ──────────→ 本地部署
  │
  ├─ 優先級?
  │   ├─ 最低成本 ────────→ 請求數? (參考上方)
  │   ├─ 最佳效能 ────────→ 本地部署
  │   └─ 最少維護 ────────→ Bedrock API
  │
  └─ 技術能力?
      ├─ 無工程師 ─────────→ Bedrock API
      ├─ 1-2 工程師 ───────→ EC2 / Bedrock
      └─ 3+ 工程師 ─────────→ 本地部署 / EC2
```

---

## 8. 成本分析框架

### 7.1 本地部署成本

| 成本項目 | 計算方式 | 範例 |
|---------|---------|-----|
| **硬體採購** | GPU 伺服器成本 / 使用年限 | $40,000 / 3 年 |
| **電力** | 功耗 × 電價 × 時間 | 500W × $0.12/kWh × 24h |
| **維護人力** | 工程師時間成本 | $150/hr × 4hr/月 |
| **機房空間** | 機架租金 / 冷卻成本 | $500/月 |

### 7.2 EC2 成本

| 成本項目 | 計算方式 | 範例 (p4d.24xlarge) |
|---------|---------|-------------------|
| **執行個體** | 按小時計費 | $32.77/小時 |
| **資料傳輸** | GB 計費 | $0.09/GB (出站) |
| **儲存** | EBS/磁碟空間 | $0.08/GB/月 |
| **支援** | Business Support | 10% 的月費 |

### 7.3 Bedrock 成本

| 成本項目 | 計算方式 | 範例 (假設) |
|---------|---------|-----------|
| **輸入 tokens** | 每 1K tokens 計費 | $0.0015/1K tokens |
| **輸出 tokens** | 每 1K tokens 計費 | $0.004/1K tokens |

### 7.4 總擁有成本 (TCO) 比較

```python
# 成本比較公式
def calculate_tcu(monthly_requests, avg_tokens, years=3):
    """
    計算在不同使用量下的三種部署方式的 TCU

    Args:
        monthly_requests: 每月請求數
        avg_tokens: 平均 token 數
        years: 評估年限
    """

    # 本地部署
    local_hardware = 40000  # 一次性
    local_monthly = 500 * 12  # 電力 + 維護
    local_total = local_hardware + (local_monthly * years * 12)

    # EC2
    ec2_hourly = 32.77
    # 假設每月運行時間
    ec2_monthly_hours = 24 * 30  # 24/7
    ec2_total = ec2_hourly * ec2_monthly_hours * years * 12

    # Bedrock
    bedrock_per_request = calculate_bedrock_cost(avg_tokens, avg_tokens*2)
    bedrock_total = bedrock_per_request * monthly_requests * years * 12

    return {
        'local': local_total,
        'ec2': ec2_total,
        'bedrock': bedrock_total,
    }
```

---

## 8. 輸出報告格式

### 8.1 報告結構

```markdown
# Qwen3-Code-30B 部署評估報告

**測試日期**: 2026-03-04
**模型**: Qwen3-Code-30B
**測試案例數**: 45

---

## 執行摘要

### 主要發現

| 指標 | Local | EC2 | Bedrock | 最佳 |
|-----|-------|-----|---------|-----|
| 平均延遲 | 2.3s | 2.5s | 1.8s | Bedrock ⭐ |
| 吞吐量 | 15 req/min | 14 req/min | 25 req/min | Bedrock ⭐ |
| 月成本 (1萬請求) | $800 | $2,400 | $150 | Bedrock ⭐ |
| 設置複雜度 | 高 | 中 | 低 | Bedrock ⭐ |

### 結論與建議

[根據測試結果的具體建議...]

---

## 1. 效能分析

### 1.1 延遲比較

[圖表...]

### 1.2 吞吐量比較

[圖表...]

---

## 2. 成本分析

### 2.1 不同使用量下的成本比較

[圖表...]

### 2.2 損益平衡點分析

在每月超過 X 筆請求後，本地部署的成本優勢超過 Bedrock...

---

## 3. 操作性分析

### 3.1 設置時間

| 部署方式 | 設置時間 | 人力需求 |
|---------|---------|---------|
| Local | 2 天 | 1 工程師 |
| EC2 | 1 天 | 1 工程師 |
| Bedrock | 2 小時 | 0.5 工程師 |

### 3.2 維護需求

[...]

---

## 4. 情境式建議

### 4.1 低使用量 (<1000 請求/月)

建議使用 Bedrock API，理由：...

### 4.2 中使用量 (1000-10000 請求/月)

建議使用 EC2 或 Bedrock，取決於...

### 4.3 高使用量 (>10000 請求/月)

建議使用本地部署，理由：...

---

## 5. 外推至 480B 模型

### 5.1 預期變化

| 項目 | 30B → 480B 預期變化 | 可信度 |
|-----|-------------------|-------|
| 延遲 | ×10-15 倍 | ⭐⭐⭐ 中 |
| 記憶體需求 | ×16 倍 | ⭐⭐⭐⭐ 高 |
| 本地部署可行性 | 需要 8+ A100 (80GB) | ⭐⭐⭐⭐ 高 |
| 相對效能差異 | 維持相似比例 | ⭐⭐⭐ 中 |

### 5.2 需要 480B 實測的項目

- [ ] 絕對效能數值
- [ ] 硬體需求 (是否 2×A100 足夠)
- [ ] Bedrock 480B 的 API 定價和可用性
- [ ] 大模型的最佳化技術需求

---

## 附錄

### A. 測試環境詳細資訊

### B. 原始測試數據

### C. 測試案例清單
```

---

## 9. 實作時程

### Phase 1: 基礎框架 (Week 1)

- [ ] 專案結構建立
- [ ] 配置檔案設計
- [ ] 基礎評估器類別
- [ ] 本地評估器實作

### Phase 2: EC2 與 Bedrock (Week 2)

- [ ] EC2 評估器實作
- [ ] Bedrock 評估器實作
- [ ] 整合測試

### Phase 3: 測試案例與測試 (Week 3)

- [ ] 收集/建立測試案例
- [ ] 執行評估測試
- [ ] 數據收集與驗證

### Phase 4: 報告產生 (Week 4)

- [ ] 報告產生器實作
- [ ] 圖表視覺化
- [ ] 最終報告撰寫

---

## 10. 風險與限制

### 10.1 技術限制

| 項目 | 說明 | 影響 |
|-----|-----|-----|
| **外推性** | 30B → 480B 的推斷可能不準確 | 需要未來實測驗證 |
| **硬體相容性** | GB10 特定優化可能不適用於 A100 | 測試結果的可移植性 |
| **Bedrock 可用性** | Qwen 模型可能在 Bedrock 不可用 | 可能需要替代方案 |

### 10.2 假設

- EC2 與本地硬體規格相似時，效能應接近
- Bedrock API 的服務水準協定 (SLA) 穩定
- 測試案例能代表實際使用情境

### 10.3 後續工作

- [ ] 在實際 2×A100 環境中重新驗證本地和 EC2 結果
- [ ] 取得 Bedrock 480B 的測試權限
- [ ] 進行 480B 模型的完整評估
- [ ] 建立長期監控機制

---

## 11. 參考資料

- Qwen3-Code 模型文件: [連結]
- AWS Bedrock 定價: [連結]
- AWS EC2 P4 執行個體規格: [連結]
- NVIDIA GB10 技術規格: [連結]
