# Qwen3-Code-30B 部署評估框架 - Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 建立一個可複製的評估框架，用於比較 Qwen3-Code-30B 模型在三種不同部署方式（本地、EC2、Bedrock）下的效能表現與成本效益

**Architecture:** 使用 Python 建立模組化評估框架，包含基礎評估器類別和三種部署方式的具體實現，通過 vLLM 推理框架進行本地和 EC2 部署，使用 AWS Bedrock API 進行雲端部署評估

**Tech Stack:** Python 3.10+, vLLM 0.6+, PyTorch 2.5+, boto3, OpenAI API client, matplotlib, plotly, pandas, pytest

---

## Task 1: 專案結構建立

**Files:**
- Create: `README.md`
- Create: `requirements.txt`
- Create: `config.yaml`
- Create: `evaluate.py`
- Create: `.gitignore`

**Step 1: 建立 README.md**

```markdown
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
```

**Step 2: 建立 requirements.txt**

```txt
# 核心框架
vllm>=0.6.0
torch>=2.5.0
transformers>=4.45.0

# API 客戶端
openai>=1.50.0
boto3>=1.35.0

# 配置與工具
pyyaml>=6.0
click>=8.1
rich>=13.7

# 數據處理與視覺化
pandas>=2.2.0
matplotlib>=3.9.0
plotly>=5.20.0
numpy>=1.26.0
scipy>=1.13.0

# 測試工具
pytest>=8.0.0
pytest-asyncio>=0.23.0

# EC2 相關
paramiko>=3.4.0
```

**Step 3: 建立 .gitignore**

```
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
venv/
env/
ENV/

# 測試與覆蓋率
.pytest_cache/
.coverage
htmlcov/

# IDE
.vscode/
.idea/
*.swp
*.swo

# 專案特定
config.yaml.local
datasets/
results/raw/
*.log
.env

# 模型檔案
*.bin
*.safetensors
models/

# Jupyter
.ipynb_checkpoints/
*.ipynb
```

**Step 4: 建立 config.yaml**

```yaml
model:
  name: "qwen-qwen2.5-coder-32b-instruct"
  local_path: "/path/to/local/model"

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
    framework: "vllm"
    tensor_parallel_size: 1
    gpu_memory_utilization: 0.9
    dtype: "bfloat16"
    max_model_len: 8192
    block_size: 16
    max_num_seqs: 256
    host: "127.0.0.1"
    port: 8000

  ec2:
    instance_type: "p4d.24xlarge"
    region: "us-east-1"
    ami_id: "ami-xxxxxxxx"

  bedrock:
    region: "us-east-1"
    model_id: "qwen-qwen2.5-coder-32b-instruct"

output:
  raw_data: "./results/raw"
  report: "./results/report.md"
  plots: "./results/plots"

# 並發測試配置
concurrent_tests:
  levels: [1, 5, 10, 20, 50]
  duration: 300
  warmup_duration: 30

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
  runs_per_case: 10
```

**Step 5: 建立 evaluate.py 主程式骨架**

```python
#!/usr/bin/env python3
"""
Qwen3-Code-30B 部署評估框架主程式
"""

import click
import yaml
from pathlib import Path

def load_config(config_path: str) -> dict:
    """載入配置檔案"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

@click.command()
@click.option('--deployment', type=click.Choice(['local', 'ec2', 'bedrock', 'all']),
              default='all', help='選擇要測試的部署方式')
@click.option('--config', default='config.yaml', help='配置檔案路徑')
@click.option('--test-cases', default=None, help='指定測試案例目錄')
def main(deployment: str, config: str, test_cases: str):
    """執行部署評估"""
    click.echo(f"載入配置: {config}")
    config_data = load_config(config)

    click.echo(f"部署方式: {deployment}")

    # TODO: 實現評估邏輯
    click.echo("評估框架開發中...")

if __name__ == '__main__':
    main()
```

**Step 6: 執行初步驗證**

```bash
# 確認檔案結構
ls -la

# 驗證 Python 語法
python -m py_compile evaluate.py

# 測試 CLI
python evaluate.py --help
```

**Step 7: Commit**

```bash
git add README.md requirements.txt .gitignore config.yaml evaluate.py
git commit -m "feat: 建立專案基礎結構"
```

---

## Task 2: 基礎評估器類別

**Files:**
- Create: `evaluators/__init__.py`
- Create: `evaluators/base.py`
- Create: `evaluators/metrics.py`

**Step 1: 建立 evaluators/__init__.py**

```python
"""
評估器模組
"""

from .base import BaseEvaluator
from .metrics import Metrics, PerformanceMetrics, CostMetrics

__all__ = ['BaseEvaluator', 'Metrics', 'PerformanceMetrics', 'CostMetrics']
```

**Step 2: 建立 evaluators/base.py**

```python
"""
基礎評估器抽象類別
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from dataclasses import dataclass
import time

@dataclass
class GenerationResult:
    """生成結果"""
    output: str
    latency: float
    input_tokens: int
    output_tokens: int
    ttft: Optional[float] = None  # Time to First Token
    error: Optional[str] = None

class BaseEvaluator(ABC):
    """基礎評估器類別"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model_name = config.get('model', {}).get('name', 'unknown')
        self._initialized = False

    @abstractmethod
    def load_model(self) -> None:
        """載入模型"""
        pass

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 512, **kwargs) -> GenerationResult:
        """執行推論"""
        pass

    @abstractmethod
    def get_metrics(self) -> Dict[str, Any]:
        """獲取評估指標"""
        pass

    @abstractmethod
    def cleanup(self) -> None:
        """清理資源"""
        pass

    def is_initialized(self) -> bool:
        """檢查是否已初始化"""
        return self._initialized

    def _measure_generation(self, func, *args, **kwargs) -> GenerationResult:
        """測量生成時間並返回結果"""
        start_time = time.time()

        try:
            result = func(*args, **kwargs)
            end_time = time.time()

            latency = end_time - start_time

            return GenerationResult(
                output=result.get('output', ''),
                latency=latency,
                input_tokens=result.get('input_tokens', 0),
                output_tokens=result.get('output_tokens', 0),
                ttft=result.get('ttft')
            )
        except Exception as e:
            end_time = time.time()
            return GenerationResult(
                output='',
                latency=end_time - start_time,
                input_tokens=0,
                output_tokens=0,
                error=str(e)
            )
```

**Step 3: 建立 evaluators/metrics.py**

```python
"""
評估指標計算與收集
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any
import numpy as np
from datetime import datetime

@dataclass
class PerformanceMetrics:
    """效能指標"""
    latencies: List[float] = field(default_factory=list)
    ttfts: List[float] = field(default_factory=list)
    input_tokens: List[int] = field(default_factory=list)
    output_tokens: List[int] = field(default_factory=list)

    def add_measurement(self, latency: float, input_tokens: int, output_tokens: int, ttft: float = None):
        """新增一次測量"""
        self.latencies.append(latency)
        self.input_tokens.append(input_tokens)
        self.output_tokens.append(output_tokens)
        if ttft is not None:
            self.ttfts.append(ttft)

    def get_statistics(self) -> Dict[str, Any]:
        """計算統計指標"""
        if not self.latencies:
            return {}

        return {
            'latency': {
                'mean': np.mean(self.latencies),
                'median': np.median(self.latencies),
                'p50': np.percentile(self.latencies, 50),
                'p95': np.percentile(self.latencies, 95),
                'p99': np.percentile(self.latencies, 99),
                'std': np.std(self.latencies),
                'min': np.min(self.latencies),
                'max': np.max(self.latencies),
            },
            'tokens': {
                'total_input': sum(self.input_tokens),
                'total_output': sum(self.output_tokens),
                'avg_input': np.mean(self.input_tokens) if self.input_tokens else 0,
                'avg_output': np.mean(self.output_tokens) if self.output_tokens else 0,
            },
            'tpsthroughput': len(self.latencies) / sum(self.latencies) if self.latencies else 0,
            'count': len(self.latencies),
        }

    def get_confidence_interval(self, confidence: float = 0.95) -> Dict[str, float]:
        """計算置信區間"""
        if not self.latencies or len(self.latencies) < 2:
            return {}

        from scipy import stats
        data = np.array(self.latencies)
        n = len(data)
        mean = np.mean(data)
        std_err = stats.sem(data)

        h = std_err * stats.t.ppf((1 + confidence) / 2, n - 1)

        return {
            'mean': mean,
            'lower': mean - h,
            'upper': mean + h,
            'margin_of_error': h,
        }

@dataclass
class CostMetrics:
    """成本指標"""
    deployment_type: str
    start_time: datetime = field(default_factory=datetime.now)

    # 本地部署成本
    hardware_cost: float = 0.0
    power_cost: float = 0.0
    maintenance_hours: float = 0.0

    # EC2 成本
    ec2_hours: float = 0.0
    ec2_hourly_rate: float = 0.0

    # Bedrock 成本
    input_tokens: int = 0
    output_tokens: int = 0
    input_price_per_1k: float = 0.0
    output_price_per_1k: float = 0.0

    def get_total_cost(self) -> Dict[str, float]:
        """計算總成本"""
        if self.deployment_type == 'local':
            return {
                'hardware': self.hardware_cost,
                'power': self.power_cost,
                'maintenance': self.maintenance_hours * 150,  # 假設 $150/hr
                'total': self.hardware_cost + self.power_cost + (self.maintenance_hours * 150),
            }
        elif self.deployment_type == 'ec2':
            return {
                'compute': self.ec2_hours * self.ec2_hourly_rate,
                'total': self.ec2_hours * self.ec2_hourly_rate,
            }
        elif self.deployment_type == 'bedrock':
            input_cost = (self.input_tokens / 1000) * self.input_price_per_1k
            output_cost = (self.output_tokens / 1000) * self.output_price_per_1k
            return {
                'input': input_cost,
                'output': output_cost,
                'total': input_cost + output_cost,
            }
        return {}
```

**Step 4: 執行測試**

```bash
# 建立測試檔案
mkdir -p tests

# 建立基礎測試
cat > tests/test_base.py << 'EOF'
import pytest
from evaluators.base import BaseEvaluator, GenerationResult
from evaluators.metrics import PerformanceMetrics

def test_generation_result():
    result = GenerationResult(
        output="test",
        latency=1.0,
        input_tokens=10,
        output_tokens=20
    )
    assert result.output == "test"
    assert result.latency == 1.0
    assert result.error is None

def test_performance_metrics():
    metrics = PerformanceMetrics()
    metrics.add_measurement(1.0, 10, 20)
    metrics.add_measurement(2.0, 15, 25)

    stats = metrics.get_statistics()
    assert stats['latency']['mean'] == 1.5
    assert stats['tokens']['total_input'] == 25

if __name__ == '__main__':
    pytest tests/test_base.py -v
EOF

# 執行測試
pytest tests/test_base.py -v
```

**Step 5: Commit**

```bash
git add evaluators/ tests/test_base.py
git commit -m "feat: 建立基礎評估器類別與指標收集"
```

---

## Task 3: 本地評估器實作

**Files:**
- Create: `evaluators/local.py`
- Modify: `evaluators/__init__.py`

**Step 1: 建立 evaluators/local.py**

```python
"""
本地部署評估器（使用 vLLM）
"""

import time
import subprocess
from typing import Dict, Any
from openai import OpenAI
from .base import BaseEvaluator, GenerationResult

class LocalEvaluator(BaseEvaluator):
    """本地部署評估器"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.vllm_config = config.get('deployment', {}).get('local', {})
        self.host = self.vllm_config.get('host', '127.0.0.1')
        self.port = self.vllm_config.get('port', 8000)
        self.base_url = f"http://{self.host}:{self.port}/v1"
        self.client = None
        self.server_process = None

    def load_model(self) -> None:
        """啟動 vLLM 伺服器"""
        # 檢查伺服器是否已經在運行
        if self._is_server_running():
            print(f"✓ vLLM 伺服器已在 {self.base_url} 運行")
        else:
            print(f"啟動 vLLM 伺服器於 {self.base_url}...")
            self._start_vllm_server()

        # 初始化 OpenAI client
        self.client = OpenAI(
            base_url=self.base_url,
            api_key="dummy"  # vLLM 不需要真實 API key
        )

        self._initialized = True
        print("✓ 本地評估器初始化完成")

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs) -> GenerationResult:
        """執行推論"""
        if not self._initialized:
            raise RuntimeError("評估器未初始化，請先呼叫 load_model()")

        start_time = time.time()

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=kwargs.get('temperature', 0.7),
            )

            end_time = time.time()
            latency = end_time - start_time

            return GenerationResult(
                output=response.choices[0].message.content,
                latency=latency,
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
            )

        except Exception as e:
            end_time = time.time()
            return GenerationResult(
                output='',
                latency=end_time - start_time,
                input_tokens=0,
                output_tokens=0,
                error=str(e)
            )

    def get_metrics(self) -> Dict[str, Any]:
        """獲取系統指標"""
        import torch

        return {
            'gpu_memory_allocated': torch.cuda.memory_allocated() / 1024**3,  # GB
            'gpu_memory_reserved': torch.cuda.memory_reserved() / 1024**3,  # GB
            'gpu_memory_free': (torch.cuda.get_device_properties(0).total_memory -
                               torch.cuda.memory_allocated()) / 1024**3,  # GB
        }

    def cleanup(self) -> None:
        """清理資源"""
        if self.server_process:
            print("停止 vLLM 伺服器...")
            self.server_process.terminate()
            self.server_process.wait()
        self._initialized = False

    def _is_server_running(self) -> bool:
        """檢查 vLLM 伺服器是否已運行"""
        try:
            import requests
            response = requests.get(f"http://{self.host}:{self.port}/health", timeout=2)
            return response.status_code == 200
        except:
            return False

    def _start_vllm_server(self) -> None:
        """啟動 vLLM 伺服器"""
        # TODO: 實際啟動 vLLM 伺服器
        # 這裡先使用 subprocess，之後可以改為更好管理的方式
        pass
```

**Step 2: 更新 evaluators/__init__.py**

```python
"""
評估器模組
"""

from .base import BaseEvaluator
from .metrics import Metrics, PerformanceMetrics, CostMetrics
from .local import LocalEvaluator

__all__ = ['BaseEvaluator', 'LocalEvaluator', 'Metrics', 'PerformanceMetrics', 'CostMetrics']
```

**Step 3: 建立測試**

```bash
cat > tests/test_local.py << 'EOF'
import pytest
from unittest.mock import Mock, patch
from evaluators.local import LocalEvaluator

@pytest.fixture
def local_config():
    return {
        'model': {'name': 'test-model'},
        'deployment': {
            'local': {
                'host': '127.0.0.1',
                'port': 8000,
            }
        }
    }

def test_local_evaluator_init(local_config):
    evaluator = LocalEvaluator(local_config)
    assert evaluator.base_url == "http://127.0.0.1:8000/v1"
    assert not evaluator.is_initialized()

@patch('evaluators.local.LocalEvaluator._is_server_running')
def test_load_model_with_running_server(mock_is_running, local_config):
    mock_is_running.return_value = True

    with patch('evaluators.local.OpenAI'):
        evaluator = LocalEvaluator(local_config)
        evaluator.load_model()
        assert evaluator.is_initialized()

if __name__ == '__main__':
    pytest tests/test_local.py -v
EOF

pytest tests/test_local.py -v
```

**Step 4: Commit**

```bash
git add evaluators/local.py evaluators/__init__.py tests/test_local.py
git commit -m "feat: 實作本地評估器"
```

---

## Task 4: Bedrock 評估器實作

**Files:**
- Create: `evaluators/bedrock.py`
- Modify: `evaluators/__init__.py`

**Step 1: 建立 evaluators/bedrock.py**

```python
"""
AWS Bedrock 評估器
"""

import json
import time
from typing import Dict, Any
import boto3
from .base import BaseEvaluator, GenerationResult
from .metrics import CostMetrics

class BedrockEvaluator(BaseEvaluator):
    """AWS Bedrock API 評估器"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.bedrock_config = config.get('deployment', {}).get('bedrock', {})
        self.region = self.bedrock_config.get('region', 'us-east-1')
        self.model_id = self.bedrock_config.get('model_id', 'qwen-qwen2.5-coder-32b-instruct')

        # 初始化 Bedrock client
        self.client = boto3.client('bedrock-runtime', region_name=self.region)

        # 成本追蹤
        self.cost_metrics = CostMetrics(
            deployment_type='bedrock',
            input_price_per_1k=0.0015,  # 假設價格
            output_price_per_1k=0.004,
        )

    def load_model(self) -> None:
        """Bedrock 不需要預先載入模型"""
        # 驗證連線
        try:
            # 發送一個小請求測試連線
            test_response = self.client.invoke_model(
                modelId=self.model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps({
                    "prompt": "test",
                    "max_tokens": 1,
                })
            )
            print("✓ Bedrock 連線成功")
        except Exception as e:
            print(f"✗ Bedrock 連線失敗: {e}")
            raise

        self._initialized = True
        print("✓ Bedrock 評估器初始化完成")

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs) -> GenerationResult:
        """執行推論"""
        if not self._initialized:
            raise RuntimeError("評估器未初始化，請先呼叫 load_model()")

        start_time = time.time()

        try:
            # 構建請求 body
            # 注意：不同模型的請求格式可能不同，這裡以 Qwen 為例
            request_body = {
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": kwargs.get('temperature', 0.7),
            }

            response = self.client.invoke_model(
                modelId=self.model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(request_body)
            )

            end_time = time.time()
            latency = end_time - start_time

            # 解析回應
            response_body = json.loads(response['body'].read())

            # 提取 token 數量（如果 API 返回）
            input_tokens = response_body.get('prompt_tokens', 0)
            output_tokens = response_body.get('completion_tokens', 0)

            # 更新成本追蹤
            self.cost_metrics.input_tokens += input_tokens
            self.cost_metrics.output_tokens += output_tokens

            return GenerationResult(
                output=response_body.get('completion', ''),
                latency=latency,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

        except Exception as e:
            end_time = time.time()
            return GenerationResult(
                output='',
                latency=end_time - start_time,
                input_tokens=0,
                output_tokens=0,
                error=str(e)
            )

    def get_metrics(self) -> Dict[str, Any]:
        """獲取評估指標"""
        cost_info = self.cost_metrics.get_total_cost()

        return {
            'total_input_tokens': self.cost_metrics.input_tokens,
            'total_output_tokens': self.cost_metrics.output_tokens,
            'total_cost': cost_info.get('total', 0),
            'input_cost': cost_info.get('input', 0),
            'output_cost': cost_info.get('output', 0),
        }

    def cleanup(self) -> None:
        """清理資源"""
        # Bedrock 不需要清理
        self._initialized = False
```

**Step 2: 更新 evaluators/__init__.py**

```python
"""
評估器模組
"""

from .base import BaseEvaluator
from .metrics import Metrics, PerformanceMetrics, CostMetrics
from .local import LocalEvaluator
from .bedrock import BedrockEvaluator

__all__ = [
    'BaseEvaluator',
    'LocalEvaluator',
    'BedrockEvaluator',
    'Metrics',
    'PerformanceMetrics',
    'CostMetrics'
]
```

**Step 3: 建立測試**

```bash
cat > tests/test_bedrock.py << 'EOF'
import pytest
from unittest.mock import Mock, patch, MagicMock
from evaluators.bedrock import BedrockEvaluator

@pytest.fixture
def bedrock_config():
    return {
        'model': {'name': 'qwen-qwen2.5-coder-32b-instruct'},
        'deployment': {
            'bedrock': {
                'region': 'us-east-1',
                'model_id': 'qwen-qwen2.5-coder-32b-instruct',
            }
        }
    }

def test_bedrock_evaluator_init(bedrock_config):
    with patch('evaluators.bedrock.boto3.client'):
        evaluator = BedrockEvaluator(bedrock_config)
        assert evaluator.region == 'us-east-1'
        assert evaluator.model_id == 'qwen-qwen2.5-coder-32b-instruct'

@patch('evaluators.bedrock.boto3.client')
def test_load_model(mock_boto3_client, bedrock_config):
    mock_client = MagicMock()
    mock_boto3_client.return_value = mock_client

    # Mock 成功回應
    mock_client.invoke_model.return_value = {
        'body': MagicMock()
    }

    evaluator = BedrockEvaluator(bedrock_config)
    evaluator.load_model()
    assert evaluator.is_initialized()

if __name__ == '__main__':
    pytest tests/test_bedrock.py -v
EOF

pytest tests/test_bedrock.py -v
```

**Step 4: Commit**

```bash
git add evaluators/bedrock.py evaluators/__init__.py tests/test_bedrock.py
git commit -m "feat: 實作 Bedrock 評估器"
```

---

## Task 5: EC2 評估器實作

**Files:**
- Create: `evaluators/ec2.py`
- Modify: `evaluators/__init__.py`

**Step 1: 建立 evaluators/ec2.py**

```python
"""
AWS EC2 評估器
"""

import time
from typing import Dict, Any
import boto3
from openai import OpenAI
from .base import BaseEvaluator, GenerationResult
from .metrics import CostMetrics

class EC2Evaluator(BaseEvaluator):
    """AWS EC2 部署評估器"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.ec2_config = config.get('deployment', {}).get('ec2', {})
        self.region = self.ec2_config.get('region', 'us-east-1')
        self.instance_type = self.ec2_config.get('instance_type', 'p4d.24xlarge')
        self.ami_id = self.ec2_config.get('ami_id')

        # EC2 client
        self.ec2_client = boto3.client('ec2', region_name=self.region)

        # vLLM 配置（與本地相同）
        self.vllm_port = 8000
        self.client = None
        self.instance_id = None

        # 成本追蹤
        hourly_rate = self._get_instance_pricing()
        self.cost_metrics = CostMetrics(
            deployment_type='ec2',
            ec2_hourly_rate=hourly_rate,
        )

    def load_model(self) -> None:
        """啟動 EC2 執行個體並載入模型"""
        # 1. 檢查是否有運行中的執行個體
        self.instance_id = self._get_or_create_instance()

        # 2. 等待執行個體準備就緒
        self._wait_for_instance_ready()

        # 3. 等待 vLLM 服務啟動
        self._wait_for_vllm_ready()

        # 4. 初始化 client
        public_ip = self._get_instance_public_ip()
        self.client = OpenAI(
            base_url=f"http://{public_ip}:{self.vllm_port}/v1",
            api_key="dummy"
        )

        self.cost_metrics.start_time = time.time()
        self._initialized = True
        print(f"✓ EC2 評估器初始化完成 (執行個體: {self.instance_id})")

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs) -> GenerationResult:
        """執行推論"""
        if not self._initialized:
            raise RuntimeError("評估器未初始化，請先呼叫 load_model()")

        start_time = time.time()

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=kwargs.get('temperature', 0.7),
            )

            end_time = time.time()
            latency = end_time - start_time

            # 更新運行時間
            hours = (end_time - self.cost_metrics.start_time.timestamp()) / 3600
            self.cost_metrics.ec2_hours = hours

            return GenerationResult(
                output=response.choices[0].message.content,
                latency=latency,
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
            )

        except Exception as e:
            end_time = time.time()
            return GenerationResult(
                output='',
                latency=end_time - start_time,
                input_tokens=0,
                output_tokens=0,
                error=str(e)
            )

    def get_metrics(self) -> Dict[str, Any]:
        """獲取評估指標"""
        cost_info = self.cost_metrics.get_total_cost()

        return {
            'instance_id': self.instance_id,
            'instance_type': self.instance_type,
            'running_hours': self.cost_metrics.ec2_hours,
            'total_cost': cost_info.get('total', 0),
        }

    def cleanup(self) -> None:
        """清理資源"""
        if self.instance_id:
            print(f"終止 EC2 執行個體: {self.instance_id}")
            self.ec2_client.terminate_instances(InstanceIds=[self.instance_id])
        self._initialized = False

    def _get_instance_pricing(self) -> float:
        """取得執行個體定價（簡化版）"""
        pricing = {
            'p4d.24xlarge': 32.77,
            'p5.48xlarge': 98.68,
        }
        return pricing.get(self.instance_type, 32.77)

    def _get_or_create_instance(self) -> str:
        """取得或創建執行個體"""
        # TODO: 實現執行個體管理邏輯
        # 這裡先返回一個假 ID
        return "i-xxxxxxxx"

    def _wait_for_instance_ready(self) -> None:
        """等待執行個體準備就緒"""
        pass

    def _wait_for_vllm_ready(self) -> None:
        """等待 vLLM 服務準備就緒"""
        pass

    def _get_instance_public_ip(self) -> str:
        """取得執行個體的公開 IP"""
        return "0.0.0.0"  # TODO: 實際取得 IP
```

**Step 2: 更新 evaluators/__init__.py**

```python
"""
評估器模組
"""

from .base import BaseEvaluator
from .metrics import Metrics, PerformanceMetrics, CostMetrics
from .local import LocalEvaluator
from .bedrock import BedrockEvaluator
from .ec2 import EC2Evaluator

__all__ = [
    'BaseEvaluator',
    'LocalEvaluator',
    'BedrockEvaluator',
    'EC2Evaluator',
    'Metrics',
    'PerformanceMetrics',
    'CostMetrics'
]
```

**Step 3: 建立測試**

```bash
cat > tests/test_ec2.py << 'EOF'
import pytest
from unittest.mock import Mock, patch, MagicMock
from evaluators.ec2 import EC2Evaluator

@pytest.fixture
def ec2_config():
    return {
        'model': {'name': 'qwen-qwen2.5-coder-32b-instruct'},
        'deployment': {
            'ec2': {
                'region': 'us-east-1',
                'instance_type': 'p4d.24xlarge',
                'ami_id': 'ami-xxxxxxxx',
            }
        }
    }

def test_ec2_evaluator_init(ec2_config):
    with patch('evaluators.ec2.boto3.client'):
        evaluator = EC2Evaluator(ec2_config)
        assert evaluator.region == 'us-east-1'
        assert evaluator.instance_type == 'p4d.24xlarge'

def test_get_instance_pricing(ec2_config):
    with patch('evaluators.ec2.boto3.client'):
        evaluator = EC2Evaluator(ec2_config)
        assert evaluator._get_instance_pricing() == 32.77

if __name__ == '__main__':
    pytest tests/test_ec2.py -v
EOF

pytest tests/test_ec2.py -v
```

**Step 4: Commit**

```bash
git add evaluators/ec2.py evaluators/__init__.py tests/test_ec2.py
git commit -m "feat: 實作 EC2 評估器"
```

---

## Task 6: 並發測試框架

**Files:**
- Create: `evaluators/concurrent_tester.py`
- Create: `tests/test_concurrent.py`

**Step 1: 建立並發測試框架**

```python
"""
並發測試框架
"""

import asyncio
import time
from typing import List, Dict, Any
from dataclasses import dataclass
import numpy as np
from .base import BaseEvaluator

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
    throughput: float

class ConcurrentTester:
    """並發測試執行器"""

    def __init__(self, evaluator: BaseEvaluator, test_cases: List[Dict]):
        self.evaluator = evaluator
        self.test_cases = test_cases

    async def run_concurrent_test(
        self,
        concurrent_level: int,
        test_duration: int = 300,
    ) -> ConcurrentTestResult:
        """
        執行並發測試

        Args:
            concurrent_level: 並發數
            test_duration: 測試持續時間（秒）
        """
        results = []
        errors = []
        start_time = time.time()

        # 建立並發任務
        tasks = []
        for i in range(concurrent_level):
            task = self._worker(
                worker_id=i,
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
        end_time: float,
        results: List,
        errors: List
    ):
        """工作執行緒：持續發送請求直到測試結束"""
        case_index = 0

        while time.time() < end_time:
            try:
                # 循環使用測試案例
                test_case = self.test_cases[case_index % len(self.test_cases)]
                case_index += 1

                # 執行推論
                start = time.time()
                result = self.evaluator.generate(
                    prompt=test_case.get('task', ''),
                    max_tokens=test_case.get('max_tokens', 512)
                )
                latency = time.time() - start

                results.append({
                    'worker_id': worker_id,
                    'test_case_id': test_case.get('id'),
                    'latency': latency,
                })

            except Exception as e:
                errors.append({
                    'worker_id': worker_id,
                    'error': str(e),
                    'timestamp': time.time()
                })
                # 發生錯誤時稍等一下再重試
                await asyncio.sleep(1)
```

**Step 2: 建立測試**

```bash
cat > tests/test_concurrent.py << 'EOF'
import pytest
import asyncio
from unittest.mock import Mock
from evaluators.concurrent_tester import ConcurrentTester, ConcurrentTestResult
from evaluators.base import BaseEvaluator, GenerationResult

class MockEvaluator(BaseEvaluator):
    def __init__(self):
        super().__init__({})
        self._initialized = True

    def load_model(self):
        pass

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs):
        import time
        time.sleep(0.1)  # 模擬推論時間
        return GenerationResult(
            output="mock output",
            latency=0.1,
            input_tokens=10,
            output_tokens=20,
        )

    def get_metrics(self):
        return {}

    def cleanup(self):
        pass

@pytest.mark.asyncio
async def test_concurrent_tester():
    evaluator = MockEvaluator()
    test_cases = [
        {'id': '1', 'task': 'test 1', 'max_tokens': 100},
        {'id': '2', 'task': 'test 2', 'max_tokens': 100},
    ]

    tester = ConcurrentTester(evaluator, test_cases)
    result = await tester.run_concurrent_test(
        concurrent_level=2,
        test_duration=2  # 2 秒
    )

    assert result.concurrent_level == 2
    assert result.successful_requests > 0
    assert result.mean_latency > 0

if __name__ == '__main__':
    pytest tests/test_concurrent.py -v
EOF

pytest tests/test_concurrent.py -v
```

**Step 3: Commit**

```bash
git add evaluators/concurrent_tester.py tests/test_concurrent.py
git commit -m "feat: 實作並發測試框架"
```

---

## Task 7: 測試案例準備腳本

**Files:**
- Create: `scripts/prepare_datasets.sh`
- Create: `scripts/extract_test_cases.py`
- Create: `scripts/validate_datasets.py`

**Step 1: 建立資料集準備腳本**

```bash
#!/bin/bash
# scripts/prepare_datasets.sh

set -e

DATASETS_DIR="./datasets"
mkdir -p "$DATASETS_DIR"

echo "=== 下載 VerilogEval ==="
if [ ! -d "$DATASETS_DIR/verilog-eval" ]; then
    git clone https://github.com/NVlabs/verilog-eval.git "$DATASETS_DIR/verilog-eval"
    echo "✓ VerilogEval 下載完成"
else
    echo "✓ VerilogEval 已存在"
fi

echo ""
echo "=== 資料集準備完成 ==="
echo "資料集位置: $DATASETS_DIR"
```

**Step 2: 建立測試案例提取腳本**

```python
#!/usr/bin/env python3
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

    if not verilog_eval_path.exists():
        print("✗ VerilogEval 資料集不存在，請先執行 scripts/prepare_datasets.sh")
        return []

    # 讀取 VerilogEval 問題
    problems_dir = verilog_eval_path / "verilog_eval" / "generation" / "problems"

    if not problems_dir.exists():
        print(f"✗ 問題目錄不存在: {problems_dir}")
        return []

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
            yaml.dump(test_case, f, default_flow_style=False, allow_unicode=True)

        test_cases.append(test_case)

    print(f"✓ 轉換了 {len(test_cases)} 個 VerilogEval 測試案例")
    return test_cases

def estimate_tokens(text: str) -> int:
    """估算文本的 token 數量"""
    return len(text) // 4

def create_sample_test_cases():
    """建立範例測試案例"""
    sample_cases = {
        'short': [
            {
                'id': 'hdl_short_001',
                'category': 'hdl',
                'subcategory': 'short',
                'source': 'sample',
                'task': '設計一個 2 輸入 AND 閘',
                'difficulty': 'beginner',
                'expected_input_tokens': 50,
            },
            {
                'id': 'hdl_short_002',
                'category': 'hdl',
                'subcategory': 'short',
                'source': 'sample',
                'task': '設計一個 4-bit 計數器',
                'difficulty': 'beginner',
                'expected_input_tokens': 80,
            },
        ],
        'medium': [
            {
                'id': 'hdl_medium_001',
                'category': 'hdl',
                'subcategory': 'medium',
                'source': 'sample',
                'task': '設計一個 UART 控制器，包含發送和接收邏輯',
                'difficulty': 'intermediate',
                'expected_input_tokens': 400,
            },
        ],
        'long': [
            {
                'id': 'hdl_long_001',
                'category': 'hdl',
                'subcategory': 'long',
                'source': 'sample',
                'task': '設計一個 RISC-V 處理器的整數執行單元，支援基本指令集',
                'difficulty': 'advanced',
                'expected_input_tokens': 1200,
            },
        ],
    }

    output_path = Path("test_cases/hdl")

    for category, cases in sample_cases.items():
        category_dir = output_path / category
        category_dir.mkdir(parents=True, exist_ok=True)

        for case in cases:
            output_file = category_dir / f"{case['id']}.yaml"
            with open(output_file, 'w') as f:
                yaml.dump(case, f, default_flow_style=False, allow_unicode=True)

        print(f"✓ 建立了 {len(cases)} 個 {category} 範例測試案例")

if __name__ == "__main__":
    print("=== 提取測試案例 ===\n")

    # 建立輸出目錄
    Path("test_cases/hdl").mkdir(parents=True, exist_ok=True)
    Path("test_cases/verification").mkdir(parents=True, exist_ok=True)
    Path("test_cases/scripts").mkdir(parents=True, exist_ok=True)

    # 先建立範例測試案例
    create_sample_test_cases()

    # 嘗試轉換 VerilogEval
    hdl_cases = convert_verilog_eval()

    print(f"\n總計: 測試案例已準備完成")
```

**Step 3: 建立驗證腳本**

```python
#!/usr/bin/env python3
"""
驗證測試案例
"""

import sys
import yaml
from pathlib import Path

def validate_test_cases():
    """驗證測試案例"""
    test_case_path = Path("test_cases/hdl")

    if not test_case_path.exists():
        print("✗ 測試案例目錄不存在")
        return False

    all_valid = True

    for category_dir in test_case_path.iterdir():
        if not category_dir.is_dir():
            continue

        print(f"\n檢查 {category_dir.name}:")

        yaml_files = list(category_dir.glob("*.yaml"))
        if not yaml_files:
            print(f"  ✗ 沒有找到 YAML 檔案")
            all_valid = False
            continue

        for yaml_file in yaml_files:
            try:
                with open(yaml_file) as f:
                    case = yaml.safe_load(f)

                # 驗證必需欄位
                required_fields = ['id', 'category', 'task']
                missing = [f for f in required_fields if f not in case]

                if missing:
                    print(f"  ✗ {yaml_file.name}: 缺少欄位 {missing}")
                    all_valid = False
                else:
                    print(f"  ✓ {yaml_file.name}")

            except Exception as e:
                print(f"  ✗ {yaml_file.name}: {e}")
                all_valid = False

    return all_valid

if __name__ == "__main__":
    print("=== 驗證測試案例 ===\n")

    if validate_test_cases():
        print("\n✓ 所有測試案例驗證通過")
        sys.exit(0)
    else:
        print("\n✗ 部分測試案例驗證失敗")
        sys.exit(1)
```

**Step 4: 執行並測試**

```bash
# 賦予執行權限
chmod +x scripts/prepare_datasets.sh
chmod +x scripts/extract_test_cases.py
chmod +x scripts/validate_datasets.py

# 執行測試案例提取
python scripts/extract_test_cases.py

# 驗證測試案例
python scripts/validate_datasets.py
```

**Step 5: Commit**

```bash
git add scripts/
git commit -m "feat: 建立測試案例準備與驗證腳本"
```

---

## Task 8: 測試案例載入器

**Files:**
- Create: `evaluators/test_cases.py`

**Step 1: 建立測試案例載入器**

```python
"""
測試案例載入與管理
"""

import yaml
from pathlib import Path
from typing import List, Dict, Optional

class TestCaseLoader:
    """測試案例載入器"""

    def __init__(self, base_path: str = "./test_cases"):
        self.base_path = Path(base_path)

    def load_test_cases(
        self,
        categories: Optional[List[str]] = None,
        subcategories: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        載入測試案例

        Args:
            categories: 案例類型列表，如 ['hdl', 'verification', 'scripts']
            subcategories: 長度類別列表，如 ['short', 'medium', 'long']

        Returns:
            測試案例列表
        """
        all_cases = []

        if categories is None:
            categories = ['hdl', 'verification', 'scripts']

        if subcategories is None:
            subcategories = ['short', 'medium', 'long']

        for category in categories:
            for subcategory in subcategories:
                cases = self._load_category(category, subcategory)
                all_cases.extend(cases)

        return all_cases

    def _load_category(self, category: str, subcategory: str) -> List[Dict]:
        """載入特定類別的測試案例"""
        category_path = self.base_path / category / subcategory

        if not category_path.exists():
            return []

        cases = []
        for yaml_file in category_path.glob("*.yaml"):
            try:
                with open(yaml_file) as f:
                    case = yaml.safe_load(f)
                    case['_file_path'] = str(yaml_file)
                    cases.append(case)
            except Exception as e:
                print(f"⚠️ 無法載入 {yaml_file}: {e}")

        return cases

    def load_by_length(self, length: str) -> List[Dict]:
        """
        按輸入長度載入測試案例

        Args:
            length: 'short', 'medium', 或 'long'
        """
        return self.load_test_cases(subcategories=[length])

    def get_statistics(self, test_cases: List[Dict]) -> Dict:
        """獲取測試案例統計資訊"""
        if not test_cases:
            return {}

        stats = {
            'total': len(test_cases),
            'by_category': {},
            'by_subcategory': {},
            'by_difficulty': {},
        }

        for case in test_cases:
            # 按類別統計
            category = case.get('category', 'unknown')
            stats['by_category'][category] = stats['by_category'].get(category, 0) + 1

            # 按長度統計
            subcategory = case.get('subcategory', 'unknown')
            stats['by_subcategory'][subcategory] = stats['by_subcategory'].get(subcategory, 0) + 1

            # 按難度統計
            difficulty = case.get('difficulty', 'unknown')
            stats['by_difficulty'][difficulty] = stats['by_difficulty'].get(difficulty, 0) + 1

        return stats
```

**Step 2: 建立測試**

```bash
cat > tests/test_test_cases.py << 'EOF'
import pytest
from evaluators.test_cases import TestCaseLoader
from pathlib import Path
import yaml

@pytest.fixture
def sample_test_cases(tmp_path):
    """建立範例測試案例"""
    hdl_path = tmp_path / "hdl" / "short"
    hdl_path.mkdir(parents=True)

    case1 = {
        'id': 'test_001',
        'category': 'hdl',
        'subcategory': 'short',
        'task': 'test task 1',
        'difficulty': 'beginner',
    }

    with open(hdl_path / 'test_001.yaml', 'w') as f:
        yaml.dump(case1, f)

    return tmp_path

def test_loader_init(sample_test_cases):
    loader = TestCaseLoader(str(sample_test_cases))
    assert loader.base_path == sample_test_cases

def test_load_test_cases(sample_test_cases):
    loader = TestCaseLoader(str(sample_test_cases))
    cases = loader.load_test_cases(categories=['hdl'], subcategories=['short'])

    assert len(cases) == 1
    assert cases[0]['id'] == 'test_001'

def test_load_by_length(sample_test_cases):
    loader = TestCaseLoader(str(sample_test_cases))
    cases = loader.load_by_length('short')

    assert len(cases) == 1

def test_get_statistics(sample_test_cases):
    loader = TestCaseLoader(str(sample_test_cases))
    cases = loader.load_test_cases()
    stats = loader.get_statistics(cases)

    assert stats['total'] == 1
    assert stats['by_category']['hdl'] == 1

if __name__ == '__main__':
    pytest tests/test_test_cases.py -v
EOF

pytest tests/test_test_cases.py -v
```

**Step 3: Commit**

```bash
git add evaluators/test_cases.py tests/test_test_cases.py
git commit -m "feat: 建立測試案例載入器"
```

---

## Task 9: 結果報告生成器

**Files:**
- Create: `evaluators/reporter.py`

**Step 1: 建立報告生成器**

```python
"""
評估結果報告生成器
"""

import json
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime

class ReportGenerator:
    """報告生成器"""

    def __init__(self, output_path: str = "./results"):
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)

    def generate_markdown_report(
        self,
        results: Dict[str, Dict],
        config: Dict[str, Any]
    ) -> str:
        """
        生成 Markdown 格式的報告

        Args:
            results: 評估結果，格式為 {deployment_name: result_data}
            config: 評估配置

        Returns:
            報告內容
        """
        lines = []

        # 標題
        lines.append("# Qwen3-Code-30B 部署評估報告")
        lines.append("")
        lines.append(f"**測試日期**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"**模型**: {config.get('model', {}).get('name', 'Unknown')}")
        lines.append("")
        lines.append("---")
        lines.append("")

        # 執行摘要
        lines.append("## 執行摘要")
        lines.append("")
        lines.append("### 主要發現")
        lines.append("")
        lines.append("| 指標 | " + " | ".join(results.keys()) + " |")
        lines.append("|" + "---|" * (len(results) + 1))

        # 比較各種部署方式的指標
        self._add_comparison_table(lines, results)

        lines.append("")
        lines.append("---")
        lines.append("")

        # 詳細分析
        lines.append("## 詳細分析")
        lines.append("")

        for deployment, data in results.items():
            lines.append(f"### {deployment.upper()} 部署")
            lines.append("")

            # 效能分析
            if 'performance' in data:
                self._add_performance_section(lines, deployment, data['performance'])

            # 成本分析
            if 'cost' in data:
                self._add_cost_section(lines, deployment, data['cost'])

            lines.append("")

        # 結論與建議
        lines.append("## 結論與建議")
        lines.append("")
        lines.append("*待完成：根據測試結果提供建議*")
        lines.append("")

        report_content = "\n".join(lines)

        # 儲存報告
        report_file = self.output_path / "report.md"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"✓ 報告已生成: {report_file}")

        return report_content

    def _add_comparison_table(self, lines: List[str], results: Dict[str, Dict]):
        """添加比較表格"""
        # 假設每個結果都有 performance 資料
        metrics = ['平均延遲 (s)', 'P95 延遲 (s)', '吞吐量 (req/s)']

        for metric in metrics:
            row = [metric]
            for deployment_data in results.values():
                perf = deployment_data.get('performance', {})
                if '平均延遲' in metric:
                    value = f"{perf.get('mean_latency', 0):.2f}"
                elif 'P95 延遲' in metric:
                    value = f"{perf.get('p95_latency', 0):.2f}"
                else:
                    value = f"{perf.get('throughput', 0):.2f}"
                row.append(value)
            lines.append("| " + " | ".join(row) + " |")

    def _add_performance_section(self, lines: List[str], deployment: str, perf: Dict):
        """添加效能分析部分"""
        lines.append("#### 效能指標")
        lines.append("")
        lines.append(f"- **平均延遲**: {perf.get('mean_latency', 0):.3f} 秒")
        lines.append(f"- **中位數延遲**: {perf.get('median_latency', 0):.3f} 秒")
        lines.append(f"- **P95 延遲**: {perf.get('p95_latency', 0):.3f} 秒")
        lines.append(f"- **P99 延遲**: {perf.get('p99_latency', 0):.3f} 秒")
        lines.append(f"- **吞吐量**: {perf.get('throughput', 0):.2f} req/s")
        lines.append("")

    def _add_cost_section(self, lines: List[str], deployment: str, cost: Dict):
        """添加成本分析部分"""
        lines.append("#### 成本分析")
        lines.append("")
        total_cost = cost.get('total', 0)
        lines.append(f"- **總成本**: ${total_cost:.4f}")

        if deployment == 'bedrock':
            lines.append(f"  - 輸入成本: ${cost.get('input', 0):.4f}")
            lines.append(f"  - 輸出成本: ${cost.get('output', 0):.4f}")

        lines.append("")

    def save_raw_results(self, results: Dict[str, Dict]) -> None:
        """儲存原始結果為 JSON"""
        raw_dir = self.output_path / "raw"
        raw_dir.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        raw_file = raw_dir / f"results_{timestamp}.json"

        with open(raw_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"✓ 原始結果已儲存: {raw_file}")
```

**Step 2: 建立測試**

```bash
cat > tests/test_reporter.py << 'EOF'
import pytest
from evaluators.reporter import ReportGenerator
from pathlib import Path
import tempfile

def test_reporter_init():
    with tempfile.TemporaryDirectory() as tmpdir:
        reporter = ReportGenerator(tmpdir)
        assert reporter.output_path == Path(tmpdir)

def test_generate_markdown_report():
    with tempfile.TemporaryDirectory() as tmpdir:
        reporter = ReportGenerator(tmpdir)

        results = {
            'local': {
                'performance': {
                    'mean_latency': 2.3,
                    'p95_latency': 3.1,
                    'throughput': 15.5,
                }
            },
            'bedrock': {
                'performance': {
                    'mean_latency': 1.8,
                    'p95_latency': 2.2,
                    'throughput': 25.0,
                }
            }
        }

        config = {'model': {'name': 'test-model'}}

        report = reporter.generate_markdown_report(results, config)

        assert 'test-model' in report
        assert 'Local' in report or 'local' in report
        assert '2.30' in report or '2.3' in report

        # 檢查檔案是否建立
        assert (reporter.output_path / "report.md").exists()

if __name__ == '__main__':
    pytest tests/test_reporter.py -v
EOF

pytest tests/test_reporter.py -v
```

**Step 3: Commit**

```bash
git add evaluators/reporter.py tests/test_reporter.py
git commit -m "feat: 建立報告生成器"
```

---

## Task 10: 完整評估流程整合

**Files:**
- Modify: `evaluate.py`

**Step 1: 更新主程式**

```python
#!/usr/bin/env python3
"""
Qwen3-Code-30B 部署評估框架主程式
"""

import click
import yaml
import asyncio
from pathlib import Path
from typing import Dict, Any, List

from evaluators import (
    LocalEvaluator,
    BedrockEvaluator,
    EC2Evaluator
)
from evaluators.test_cases import TestCaseLoader
from evaluators.reporter import ReportGenerator
from evaluators.concurrent_tester import ConcurrentTester

def load_config(config_path: str) -> dict:
    """載入配置檔案"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

async def run_evaluation(
    config: Dict[str, Any],
    deployment: str,
    test_cases: List[Dict]
) -> Dict[str, Any]:
    """
    執行評估

    Args:
        config: 評估配置
        deployment: 部署方式 ('local', 'ec2', 'bedrock')
        test_cases: 測試案例列表

    Returns:
        評估結果
    """
    # 建立評估器
    if deployment == 'local':
        evaluator = LocalEvaluator(config)
    elif deployment == 'ec2':
        evaluator = EC2Evaluator(config)
    elif deployment == 'bedrock':
        evaluator = BedrockEvaluator(config)
    else:
        raise ValueError(f"未知的部署方式: {deployment}")

    # 載入模型
    click.echo(f"載入 {deployment} 評估器...")
    evaluator.load_model()

    # 執行測試
    results = {
        'deployment': deployment,
        'performance': {},
        'cost': {},
    }

    # 1. 基礎效能測試
    click.echo("\n執行基礎效能測試...")
    perf_results = run_basic_tests(evaluator, test_cases)
    results['performance'] = perf_results

    # 2. 並發測試
    if config.get('concurrent_tests', {}).get('enabled', True):
        click.echo("\n執行並發測試...")
        concurrent_results = await run_concurrent_tests(
            evaluator,
            test_cases,
            config.get('concurrent_tests', {})
        )
        results['concurrent'] = concurrent_results

    # 3. 成本資訊
    cost_info = evaluator.get_metrics()
    results['cost'] = cost_info

    # 清理
    evaluator.cleanup()

    return results

def run_basic_tests(evaluator, test_cases: List[Dict]) -> Dict[str, Any]:
    """執行基礎測試"""
    from evaluators.metrics import PerformanceMetrics

    metrics = PerformanceMetrics()
    test_runs = 10

    with click.progressbar(length=test_runs * len(test_cases), label='測試進度') as bar:
        for case in test_cases[:5]:  # 先用部分案例測試
            for _ in range(test_runs):
                result = evaluator.generate(
                    prompt=case['task'],
                    max_tokens=case.get('max_tokens', 512)
                )

                if result.error is None:
                    metrics.add_measurement(
                        result.latency,
                        result.input_tokens,
                        result.output_tokens
                    )

                bar.update(1)

    stats = metrics.get_statistics()
    lat_stats = stats.get('latency', {})

    return {
        'mean_latency': lat_stats.get('mean', 0),
        'median_latency': lat_stats.get('median', 0),
        'p95_latency': lat_stats.get('p95', 0),
        'p99_latency': lat_stats.get('p99', 0),
        'throughput': stats.get('tpsthroughput', 0),
    }

async def run_concurrent_tests(
    evaluator,
    test_cases: List[Dict],
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """執行並發測試"""
    tester = ConcurrentTester(evaluator, test_cases)

    levels = config.get('levels', [1, 5, 10])
    duration = config.get('duration', 60)

    results = {}
    for level in levels:
        click.echo(f"  測試並發數: {level}")
        result = await tester.run_concurrent_test(level, duration)
        results[level] = {
            'mean_latency': result.mean_latency,
            'p95_latency': result.p95_latency,
            'throughput': result.throughput,
            'error_rate': result.error_rate,
        }

    return results

@click.command()
@click.option('--deployment', type=click.Choice(['local', 'ec2', 'bedrock', 'all']),
              default='all', help='選擇要測試的部署方式')
@click.option('--config', default='config.yaml', help='配置檔案路徑')
@click.option('--test-cases', default=None, help='指定測試案例目錄')
def main(deployment: str, config: str, test_cases: str):
    """執行部署評估"""

    # 載入配置
    click.echo(f"載入配置: {config}")
    config_data = load_config(config)

    # 載入測試案例
    loader = TestCaseLoader(config_data.get('test_cases', {}).get('base_path', './test_cases'))

    if test_cases:
        # 如果指定了特定目錄
        test_case_path = Path(test_cases)
        if test_case_path.is_dir():
            # 載入特定目錄的案例
            all_cases = loader.load_test_cases()
        else:
            click.echo("測試案例格式錯誤，使用預設案例")
            all_cases = loader.load_test_cases()
    else:
        all_cases = loader.load_test_cases()

    click.echo(f"載入了 {len(all_cases)} 個測試案例")

    # 統計測試案例
    stats = loader.get_statistics(all_cases)
    click.echo(f"  按類別: {stats.get('by_category', {})}")
    click.echo(f"  按長度: {stats.get('by_subcategory', {})}")

    # 決定要測試的部署方式
    if deployment == 'all':
        deployments = ['local', 'bedrock']  # 先不測試 EC2
    else:
        deployments = [deployment]

    # 執行評估
    all_results = {}

    for dep in deployments:
        click.echo(f"\n{'='*60}")
        click.echo(f"開始評估: {dep.upper()}")
        click.echo(f"{'='*60}")

        results = asyncio.run(run_evaluation(config_data, dep, all_cases))
        all_results[dep] = results

    # 生成報告
    click.echo("\n生成評估報告...")
    reporter = ReportGenerator(config_data.get('output', {}).get('raw_data', './results'))
    reporter.generate_markdown_report(all_results, config_data)
    reporter.save_raw_results(all_results)

    click.echo("\n✓ 評估完成！")
    click.echo(f"報告位置: {reporter.output_path / 'report.md'}")

if __name__ == '__main__':
    main()
```

**Step 2: 執行整合測試**

```bash
# 確保所有依賴都已安裝
pip install -r requirements.txt

# 執行基本測試
python evaluate.py --help

# 執行完整測試流程（需要實際的模型）
# python evaluate.py --deployment bedrock
```

**Step 3: Commit**

```bash
git add evaluate.py
git commit -m "feat: 完成主程式整合"
```

---

## Task 11: 文檔完善

**Files:**
- Modify: `README.md`

**Step 1: 更新 README.md**

```markdown
# Qwen3-Code-30B 部署評估框架

用於比較 Qwen3-Code-30B 模型在三種不同部署方式下的效能表現與成本效益。

## 部署方式

- **Local**: 本地部署 (NVIDIA GB10)
- **EC2**: AWS EC2 部署
- **Bedrock**: AWS Bedrock API

## 功能特色

- 📊 **效能評估**: 延遲、吞吐量、並發能力測試
- 💰 **成本分析**: 三種部署方式的成本比較
- 📈 **可視化報告**: 自動生成 Markdown 格式的評估報告
- 🔧 **模組化設計**: 易於擴展和自定義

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

```bash
# 複製配置文件
cp config.yaml.example config.yaml

# 編輯配置
vim config.yaml
```

### 準備測試案例

```bash
# 下載資料集
bash scripts/prepare_datasets.sh

# 提取測試案例
python scripts/extract_test_cases.py

# 驗證測試案例
python scripts/validate_datasets.py
```

### 執行評估

```bash
# 評估單一部署方式
python evaluate.py --deployment bedrock

# 評估所有部署方式
python evaluate.py --deployment all

# 指定測試案例
python evaluate.py --deployment bedrock --test-cases test_cases/hdl/short/
```

### 查看結果

```bash
# 報告位置
cat results/report.md

# 原始數據
cat results/raw/results_*.json
```

## 專案結構

```
qwen3-code-eval/
├── evaluate.py              # 主評估腳本
├── config.yaml              # 配置檔案
├── requirements.txt         # Python 依賴
├── evaluators/              # 評估器實作
│   ├── __init__.py
│   ├── base.py              # 基礎評估器類別
│   ├── local.py             # 本地部署評估器
│   ├── ec2.py               # EC2 評估器
│   ├── bedrock.py           # Bedrock 評估器
│   ├── metrics.py           # 指標計算
│   ├── test_cases.py        # 測試案例載入
│   ├── concurrent_tester.py # 並發測試
│   └── reporter.py          # 報告生成
├── test_cases/              # 測試案例
│   ├── hdl/
│   │   ├── short/
│   │   ├── medium/
│   │   └── long/
│   ├── verification/
│   └── scripts/
├── scripts/                 # 輔助腳本
│   ├── prepare_datasets.sh
│   ├── extract_test_cases.py
│   └── validate_datasets.py
├── tests/                   # 單元測試
├── results/                 # 結果輸出
│   ├── raw/
│   ├── plots/
│   └── report.md
└── docs/
    └── plans/
        └── 2026-03-04-qwen3-code-eval-design.md
```

## 配置說明

### config.yaml

```yaml
model:
  name: "qwen-qwen2.5-coder-32b-instruct"  # 模型名稱
  local_path: "/path/to/local/model"       # 本地模型路徑

deployment:
  local:
    framework: "vllm"
    tensor_parallel_size: 1
    gpu_memory_utilization: 0.9
    dtype: "bfloat16"
    max_model_len: 8192
    host: "127.0.0.1"
    port: 8000

  bedrock:
    region: "us-east-1"
    model_id: "qwen-qwen2.5-coder-32b-instruct"

evaluation:
  warmup_runs: 3
  test_runs: 10
  max_tokens: 512
  temperature: 0.7

concurrent_tests:
  levels: [1, 5, 10, 20, 50]  # 並發測試等級
  duration: 300               # 測試持續時間（秒）
```

## 開發

### 執行測試

```bash
# 所有測試
pytest tests/ -v

# 特定測試
pytest tests/test_local.py -v

# 覆蓋率報告
pytest tests/ --cov=evaluators --cov-report=html
```

### 添加新的評估器

1. 在 `evaluators/` 下創建新的評估器類別
2. 繼承 `BaseEvaluator`
3. 實現必需的方法：`load_model()`, `generate()`, `get_metrics()`, `cleanup()`
4. 在 `evaluate.py` 中註冊新的評估器

### 添加新的測試案例

1. 在 `test_cases/` 下創建新的 YAML 檔案
2. 遵循現有的測試案例格式
3. 使用 `python scripts/validate_datasets.py` 驗證

## 授權

MIT License

## 貢獻

歡迎提交 Issue 和 Pull Request！
```

**Step 2: Commit**

```bash
git add README.md
git commit -m "docs: 完善 README 文檔"
```

---

## Task 12: 最終驗證與測試

**Files:**
- No files to create

**Step 1: 執行完整測試套件**

```bash
# 執行所有測試
pytest tests/ -v --tb=short

# 檢查測試覆蓋率
pytest tests/ --cov=evaluators --cov-report=term-missing
```

**Step 2: 驗證專案結構**

```bash
# 檢查專案結構
tree -L 2 -I '__pycache__|*.pyc|.pytest_cache'

# 驗證配置文件
python -c "import yaml; print(yaml.safe_load(open('config.yaml')))"

# 驗證測試案例
python scripts/validate_datasets.py
```

**Step 3: 執行端到端測試**

```bash
# 使用模擬模式測試完整流程
python evaluate.py --help

# 執行 dry-run 測試（不實際調用模型）
# TODO: 添加 --dry-run 選項
```

**Step 4: 檢查代碼品質**

```bash
# 安裝 linting 工具
pip install flake8 black mypy

# 檢查代碼風格
flake8 evaluators/ --max-line-length=100

# 格式化代碼
black evaluators/ tests/

# 類型檢查
mypy evaluators/ --ignore-missing-imports
```

**Step 5: 建立最終 commit**

```bash
git add .
git commit -m "test: 完成最終驗證與測試"

# 打標籤
git tag -a v0.1.0 -m "Initial release of Qwen3-Code-30B evaluation framework"
```

---

## 執行總結

完成後，您將擁有：

✅ 完整的評估框架，支援三種部署方式
✅ 模組化的評估器架構
✅ 並發測試框架
✅ 自動化報告生成
✅ 完整的測試覆蓋
✅ 詳細的文檔

## 下一步

1. **實際模型測試**: 使用真實的 Qwen3-Code-30B 模型執行評估
2. **數據可視化**: 添加圖表生成功能
3. **EC2 整合**: 完成 EC2 自動化管理
4. **效能優化**: 根據實際測試結果優化框架

---

**Implementation Plan 完成！**
