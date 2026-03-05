# Metrics Enhancement Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 增強 Qwen3-Code 評估框架，加入完整的 LLM 推理評估指標（TTFT, TPOT, TTL, ITL, Throughput, Token Generation Rate）、逐 token 測量能力、多維度統計分析、以及視覺化報告生成。

**Architecture:** 創建三個新模組（MetricsCalculator、StatisticsAnalyzer、ReportGenerator），更新現有的 BaseEvaluator 和 GenerationResult 類別以支援逐 token 測量，最終整合到評估框架中產生兩層報告（Layer 1 高層次摘要、Layer 2 Scenario-level 詳細分析）。

**Tech Stack:** Python 3.12+, NumPy, SciPy, Matplotlib, Pytest

---

## Task 1: 創建 MetricsCalculator 類別

**Files:**
- Create: `evaluators/metrics_calculator.py`
- Test: `tests/test_metrics_calculator.py`

**Step 1: Write the failing test**

Create file: `tests/test_metrics_calculator.py`

```python
"""
Tests for MetricsCalculator
"""

import pytest
from evaluators.metrics_calculator import MetricsCalculator


def test_calculate_ttft():
    """Test TTFT calculation"""
    timestamps = [0.0, 0.234, 0.252, 0.270, 0.288]
    calculator = MetricsCalculator(timestamps)
    assert calculator.calculate_ttft() == 0.0


def test_calculate_ttl():
    """Test TTL calculation"""
    timestamps = [0.0, 0.234, 0.252, 0.270, 0.288]
    calculator = MetricsCalculator(timestamps)
    assert calculator.calculate_ttl() == 0.288


def test_calculate_itl():
    """Test ITL calculation"""
    timestamps = [0.0, 0.234, 0.252, 0.270, 0.288]
    calculator = MetricsCalculator(timestamps)
    itl = calculator.calculate_itl()
    assert len(itl) == 4
    assert itl[0] == pytest.approx(0.234)
    assert itl[1] == pytest.approx(0.018)
    assert itl[2] == pytest.approx(0.018)
    assert itl[3] == pytest.approx(0.018)


def test_calculate_tpot():
    """Test TPOT calculation"""
    timestamps = [0.0, 0.234, 0.252, 0.270, 0.288]
    calculator = MetricsCalculator(timestamps)
    # TPOT = (0.288 - 0.0) / 4 = 0.072
    assert calculator.calculate_tpot() == pytest.approx(0.072)


def test_calculate_token_rate():
    """Test token generation rate calculation"""
    timestamps = [0.0, 0.234, 0.252, 0.270, 0.288]
    calculator = MetricsCalculator(timestamps)
    # Token rate = 4 / ((0.288 - 0.0) / 1000) = 13888.89
    assert calculator.calculate_token_rate() == pytest.approx(13888.89, rel=0.01)


def test_calculate_all_metrics():
    """Test calculating all metrics at once"""
    timestamps = [0.0, 0.234, 0.252, 0.270, 0.288]
    calculator = MetricsCalculator(timestamps)
    metrics = calculator.calculate_all()

    assert metrics['ttft'] == 0.0
    assert metrics['ttl'] == 0.288
    assert metrics['tpot'] == pytest.approx(0.072)
    assert metrics['token_rate'] == pytest.approx(13888.89, rel=0.01)
    assert len(metrics['itl']) == 4


def test_invalid_timestamps():
    """Test with invalid timestamps"""
    with pytest.raises(ValueError):
        MetricsCalculator([])

    with pytest.raises(ValueError):
        MetricsCalculator([0.1])  # Only one timestamp
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_metrics_calculator.py -v`

Expected: FAIL with "ModuleNotFoundError: No module named 'evaluators.metrics_calculator'"

**Step 3: Write minimal implementation**

Create file: `evaluators/metrics_calculator.py`

```python
"""
Metrics Calculator - 計算 LLM 推理評估指標
"""

from typing import List, Dict


class MetricsCalculator:
    """指標計算器"""

    def __init__(self, timestamps: List[float]):
        """
        初始化指標計算器

        Args:
            timestamps: 每個 token 的時間戳列表（秒）
                       [t0, t1, t2, ..., tN]
                       t0 = 請求發送時間
                       t1 = 第一個 token 到達時間
                       tN = 最後一個 token 到達時間
        """
        if not timestamps:
            raise ValueError("timestamps cannot be empty")
        if len(timestamps) < 2:
            raise ValueError("timestamps must contain at least 2 elements")

        self.timestamps = timestamps

    def calculate_ttft(self) -> float:
        """
        計算 Time To First Token (TTFT)

        Returns:
            TTFT in milliseconds
        """
        return self.timestamps[0] * 1000  # Convert to ms

    def calculate_ttl(self) -> float:
        """
        計算 Time To Last Token (TTL)

        Returns:
            TTL in milliseconds
        """
        return self.timestamps[-1] * 1000  # Convert to ms

    def calculate_itl(self) -> List[float]:
        """
        計算 Inter-Token Latency (ITL)

        Returns:
            List of ITL values in milliseconds
        """
        itl = []
        for i in range(len(self.timestamps) - 1):
            itl.append((self.timestamps[i+1] - self.timestamps[i]) * 1000)
        return itl

    def calculate_tpot(self) -> float:
        """
        計算 Time Per Output Token (TPOT)

        TPOT = (TTL - TTFT) / (N - 1)

        Returns:
            TPOT in ms per token
        """
        ttl_sec = self.timestamps[-1]
        ttft_sec = self.timestamps[0]
        num_tokens = len(self.timestamps) - 1

        if num_tokens <= 0:
            return 0.0

        return ((ttl_sec - ttft_sec) / num_tokens) * 1000

    def calculate_token_rate(self) -> float:
        """
        計算 Token Generation Rate

        Token Rate = (N - 1) / ((TTL - TTFT) / 1000)

        Returns:
            Token generation rate in tokens/second
        """
        ttl_sec = self.timestamps[-1]
        ttft_sec = self.timestamps[0]
        num_tokens = len(self.timestamps) - 1

        if num_tokens <= 0:
            return 0.0

        generation_time = ttl_sec - ttft_sec
        if generation_time <= 0:
            return 0.0

        return num_tokens / generation_time

    def calculate_all(self) -> Dict[str, any]:
        """
        計算所有指標

        Returns:
            Dictionary containing all calculated metrics
        """
        return {
            'ttft': self.calculate_ttft(),
            'ttl': self.calculate_ttl(),
            'tpot': self.calculate_tpot(),
            'token_rate': self.calculate_token_rate(),
            'itl': self.calculate_itl(),
            'num_tokens': len(self.timestamps) - 1
        }
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_metrics_calculator.py -v`

Expected: PASS (all 7 tests pass)

**Step 5: Commit**

```bash
git add tests/test_metrics_calculator.py evaluators/metrics_calculator.py
git commit -m "feat: add MetricsCalculator for TTFT, TPOT, TTL, ITL, token rate

- Implements precise per-token metrics calculation
- Supports TTFT, TTL, ITL, TPOT, and token generation rate
- Includes comprehensive unit tests
- Follows TDD approach"
```

---

## Task 2: 創建 StatisticsAnalyzer 類別

**Files:**
- Create: `evaluators/statistics_analyzer.py`
- Test: `tests/test_statistics_analyzer.py`

**Step 1: Write the failing test**

Create file: `tests/test_statistics_analyzer.py`

```python
"""
Tests for StatisticsAnalyzer
"""

import pytest
import numpy as np
from evaluators.statistics_analyzer import StatisticsAnalyzer


def test_calculate_statistics():
    """Test statistics calculation"""
    analyzer = StatisticsAnalyzer()
    values = [100.0, 200.0, 300.0, 400.0, 500.0]

    stats = analyzer.calculate_statistics(values)

    assert stats['mean'] == 300.0
    assert stats['median'] == 300.0
    assert stats['min'] == 100.0
    assert stats['max'] == 500.0
    assert stats['count'] == 5
    assert stats['p50'] == 300.0
    assert 'p95' in stats
    assert 'p99' in stats
    assert 'std' in stats


def test_calculate_statistics_empty():
    """Test with empty list"""
    analyzer = StatisticsAnalyzer()
    with pytest.raises(ValueError):
        analyzer.calculate_statistics([])


def test_group_by_scenario():
    """Test grouping by scenario"""
    analyzer = StatisticsAnalyzer()
    data = [
        {'scenario_id': 'S_S', 'ttft': 100.0, 'tpot': 10.0, 'ttl': 200.0},
        {'scenario_id': 'S_S', 'ttft': 150.0, 'tpot': 12.0, 'ttl': 250.0},
        {'scenario_id': 'M_M', 'ttft': 200.0, 'tpot': 15.0, 'ttl': 300.0},
    ]

    result = analyzer.group_by_scenario(data, ['ttft', 'tpot', 'ttl'])

    assert 'S_S' in result
    assert 'M_M' in result
    assert result['S_S']['ttft']['mean'] == 125.0
    assert result['S_S']['ttft']['count'] == 2
    assert result['M_M']['ttft']['mean'] == 200.0


def test_group_by_batch_size():
    """Test grouping by batch size"""
    analyzer = StatisticsAnalyzer()
    data = [
        {'batch_size': 1, 'ttft': 100.0, 'throughput': 10.0},
        {'batch_size': 1, 'ttft': 150.0, 'throughput': 12.0},
        {'batch_size': 8, 'ttft': 200.0, 'throughput': 50.0},
    ]

    result = analyzer.group_by_batch_size(data, ['ttft', 'throughput'])

    assert 1 in result
    assert 8 in result
    assert result[1]['ttft']['mean'] == 125.0
    assert result[8]['throughput']['mean'] == 50.0


def test_group_by_concurrency():
    """Test grouping by concurrency level"""
    analyzer = StatisticsAnalyzer()
    data = [
        {'concurrency': 1, 'ttft': 100.0, 'ttl': 200.0},
        {'concurrency': 1, 'ttft': 150.0, 'ttl': 250.0},
        {'concurrency': 10, 'ttft': 300.0, 'ttl': 600.0},
    ]

    result = analyzer.group_by_concurrency(data, ['ttft', 'ttl'])

    assert 1 in result
    assert 10 in result
    assert result[1]['ttft']['mean'] == 125.0
    assert result[10]['ttft']['mean'] == 300.0
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_statistics_analyzer.py -v`

Expected: FAIL with "ModuleNotFoundError: No module named 'evaluators.statistics_analyzer'"

**Step 3: Write minimal implementation**

Create file: `evaluators/statistics_analyzer.py`

```python
"""
Statistics Analyzer - 統計分析與數據分組
"""

from typing import List, Dict, Any
import numpy as np


class StatisticsAnalyzer:
    """統計分析器"""

    def calculate_statistics(self, values: List[float]) -> Dict[str, Any]:
        """
        計算標準統計量

        Args:
            values: 數值列表

        Returns:
            包含統計量的字典

        Raises:
            ValueError: 如果 values 為空
        """
        if not values:
            raise ValueError("values cannot be empty")

        data = np.array(values)

        return {
            'mean': float(np.mean(data)),
            'median': float(np.median(data)),
            'std': float(np.std(data)),
            'p50': float(np.percentile(data, 50)),
            'p95': float(np.percentile(data, 95)),
            'p99': float(np.percentile(data, 99)),
            'min': float(np.min(data)),
            'max': float(np.max(data)),
            'count': len(values)
        }

    def group_by_scenario(
        self,
        data: List[Dict],
        metric_keys: List[str]
    ) -> Dict[str, Dict[str, Dict]]:
        """
        按 scenario 分組並計算統計

        Args:
            data: 測試數據列表，每個元素包含 'scenario_id' 欄位
            metric_keys: 需要計算統計的指標鍵值列表

        Returns:
            按 scenario_id 分組的統計結果
        """
        scenarios = {}
        for item in data:
            scenario_id = item.get('scenario_id', 'unknown')
            if scenario_id not in scenarios:
                scenarios[scenario_id] = []
            scenarios[scenario_id].append(item)

        results = {}
        for scenario_id, items in scenarios.items():
            results[scenario_id] = {}
            for key in metric_keys:
                values = [item.get(key, 0) for item in items if key in item]
                if values:
                    results[scenario_id][key] = self.calculate_statistics(values)

        return results

    def group_by_batch_size(
        self,
        data: List[Dict],
        metric_keys: List[str]
    ) -> Dict[int, Dict[str, Dict]]:
        """
        按 batch size 分組並計算統計

        Args:
            data: 測試數據列表，每個元素包含 'batch_size' 欄位
            metric_keys: 需要計算統計的指標鍵值列表

        Returns:
            按 batch_size 分組的統計結果
        """
        batches = {}
        for item in data:
            batch_size = item.get('batch_size', 1)
            if batch_size not in batches:
                batches[batch_size] = []
            batches[batch_size].append(item)

        results = {}
        for batch_size, items in batches.items():
            results[batch_size] = {}
            for key in metric_keys:
                values = [item.get(key, 0) for item in items if key in item]
                if values:
                    results[batch_size][key] = self.calculate_statistics(values)

        return results

    def group_by_concurrency(
        self,
        data: List[Dict],
        metric_keys: List[str]
    ) -> Dict[int, Dict[str, Dict]]:
        """
        按並發層級分組並計算統計

        Args:
            data: 測試數據列表，每個元素包含 'concurrency' 欄位
            metric_keys: 需要計算統計的指標鍵值列表

        Returns:
            按 concurrency 分組的統計結果
        """
        concurrencies = {}
        for item in data:
            concurrency = item.get('concurrency', 1)
            if concurrency not in concurrencies:
                concurrencies[concurrency] = []
            concurrencies[concurrency].append(item)

        results = {}
        for concurrency, items in concurrencies.items():
            results[concurrency] = {}
            for key in metric_keys:
                values = [item.get(key, 0) for item in items if key in item]
                if values:
                    results[concurrency][key] = self.calculate_statistics(values)

        return results
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_statistics_analyzer.py -v`

Expected: PASS (all 5 tests pass)

**Step 5: Commit**

```bash
git add tests/test_statistics_analyzer.py evaluators/statistics_analyzer.py
git commit -m "feat: add StatisticsAnalyzer for multi-dimensional analysis

- Implements standard statistics calculation (mean, median, std, percentiles)
- Supports grouping by scenario, batch size, and concurrency
- Includes comprehensive unit tests
- Enables Layer 2 reporting with scenario-level analysis"
```

---

## Task 3: 更新 GenerationResult 類別以支援逐 Token 測量

**Files:**
- Modify: `evaluators/base.py:11-18`
- Test: `tests/test_base.py`

**Step 1: Write the failing test**

Add to file: `tests/test_base.py` (create if not exists)

```python
"""
Tests for base evaluator classes
"""

import pytest
from evaluators.base import GenerationResult


def test_generation_result_with_timestamps():
    """Test GenerationResult with timestamps for per-token metrics"""
    result = GenerationResult(
        output="test output",
        latency=1.5,
        input_tokens=100,
        output_tokens=50,
        timestamps=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    )

    assert result.output == "test output"
    assert result.latency == 1.5
    assert result.input_tokens == 100
    assert result.output_tokens == 50
    assert result.timestamps == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    assert result.error is None


def test_generation_result_with_error():
    """Test GenerationResult with error"""
    result = GenerationResult(
        output="",
        latency=0.5,
        input_tokens=0,
        output_tokens=0,
        error="Connection timeout"
    )

    assert result.error == "Connection timeout"
    assert result.output == ""


def test_generation_result_backwards_compatible():
    """Test that old code without timestamps still works"""
    result = GenerationResult(
        output="test",
        latency=1.0,
        input_tokens=50,
        output_tokens=25
        # timestamps is optional
    )

    assert result.output == "test"
    assert result.timestamps is None
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_base.py::test_generation_result_with_timestamps -v`

Expected: FAIL with "TypeError: GenerationResult.__init__() got an unexpected keyword argument 'timestamps'" or similar

**Step 3: Write minimal implementation**

Modify file: `evaluators/base.py` at line 11-18

Find:
```python
@dataclass
class GenerationResult:
    """生成結果"""
    output: str
    latency: float
    input_tokens: int
    output_tokens: int
    ttft: Optional[float] = None  # Time to First Token
    error: Optional[str] = None
```

Replace with:
```python
@dataclass
class GenerationResult:
    """生成結果"""
    output: str
    latency: float
    input_tokens: int
    output_tokens: int
    ttft: Optional[float] = None  # Time to First Token (deprecated, use timestamps)
    timestamps: Optional[List[float]] = None  # Per-token timestamps [t0, t1, t2, ..., tN]
    error: Optional[str] = None
```

Also add import at top of file (line 8):
```python
from typing import Dict, Any, Optional, List
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_base.py -v`

Expected: PASS (all 3 tests pass)

**Step 5: Commit**

```bash
git add evaluators/base.py tests/test_base.py
git commit -m "feat: add timestamps field to GenerationResult for per-token metrics

- Adds optional timestamps field for precise TTFT, TPOT, ITL calculation
- Maintains backwards compatibility (timestamps is optional)
- Deprecates ttft field in favor of timestamps
- Includes unit tests for new functionality"
```

---

## Task 4: 創建 Scenario 類別用於分類

**Files:**
- Create: `evaluators/scenario.py`
- Test: `tests/test_scenario.py`

**Step 1: Write the failing test**

Create file: `tests/test_scenario.py`

```python
"""
Tests for Scenario classification
"""

import pytest
from evaluators.scenario import Scenario, ScenarioClassifier


def test_scenario_from_tokens():
    """Test creating scenario from token counts"""
    # Short input, short output
    s_s = Scenario.from_tokens(50, 50)
    assert s_s.input_length == "short"
    assert s_s.output_length == "short"
    assert s_s.id == "S_S"

    # Medium input, medium output
    m_m = Scenario.from_tokens(500, 200)
    assert m_m.input_length == "medium"
    assert m_m.output_length == "medium"
    assert m_m.id == "M_M"

    # Long input, long output
    l_l = Scenario.from_tokens(1500, 600)
    assert l_l.input_length == "long"
    assert l_l.output_length == "long"
    assert l_l.id == "L_L"


def test_scenario_boundaries():
    """Test scenario boundary conditions"""
    # Boundary: short/medium (input)
    s_m = Scenario.from_tokens(100, 100)  # 100 is still short
    assert s_m.input_length == "short"

    # Boundary: medium/long (input)
    m_l = Scenario.from_tokens(1000, 100)  # 1000 is long
    assert m_l.input_length == "long"

    # Boundary: short/medium (output)
    s_m2 = Scenario.from_tokens(50, 100)  # 100 is medium
    assert s_m2.output_length == "medium"

    # Boundary: medium/long (output)
    m_l2 = Scenario.from_tokens(500, 500)  # 500 is long
    assert m_l2.output_length == "long"


def test_all_9_scenarios():
    """Test all 9 scenario combinations"""
    scenarios = [
        (50, 50, "S_S"),
        (50, 200, "S_M"),
        (50, 600, "S_L"),
        (500, 50, "M_S"),
        (500, 200, "M_M"),
        (500, 600, "M_L"),
        (1500, 50, "L_S"),
        (1500, 200, "L_M"),
        (1500, 600, "L_L"),
    ]

    for input_tokens, output_tokens, expected_id in scenarios:
        scenario = Scenario.from_tokens(input_tokens, output_tokens)
        assert scenario.id == expected_id


def test_scenario_classifier():
    """Test ScenarioClassifier"""
    classifier = ScenarioClassifier()

    result = classifier.classify(50, 50, batch_size=1, concurrency=5)

    assert result['scenario_id'] == "S_S"
    assert result['input_length'] == "short"
    assert result['output_length'] == "short"
    assert result['batch_size'] == 1
    assert result['concurrency'] == 5


def test_scenario_classifier_edge_cases():
    """Test ScenarioClassifier with edge cases"""
    classifier = ScenarioClassifier()

    # Very small tokens
    result = classifier.classify(1, 1)
    assert result['scenario_id'] == "S_S"

    # Very large tokens
    result = classifier.classify(10000, 5000)
    assert result['scenario_id'] == "L_L"
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_scenario.py -v`

Expected: FAIL with "ModuleNotFoundError: No module named 'evaluators.scenario'"

**Step 3: Write minimal implementation**

Create file: `evaluators/scenario.py`

```python
"""
Scenario Classification - 基於輸入/輸出長度的場景分類
"""

from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class Scenario:
    """Scenario 資訊"""
    input_length: str  # "short", "medium", "long"
    output_length: str  # "short", "medium", "long"
    id: str  # e.g., "S_S", "M_M", "L_L"

    # Token boundaries
    SHORT_INPUT_MAX = 100
    MEDIUM_INPUT_MAX = 1000
    SHORT_OUTPUT_MAX = 100
    MEDIUM_OUTPUT_MAX = 500

    @classmethod
    def from_tokens(cls, input_tokens: int, output_tokens: int) -> 'Scenario':
        """
        從 token 數量創建 scenario

        Args:
            input_tokens: 輸入 token 數量
            output_tokens: 輸出 token 數量

        Returns:
            Scenario 物件
        """
        # Classify input length
        if input_tokens <= cls.SHORT_INPUT_MAX:
            input_length = "short"
        elif input_tokens <= cls.MEDIUM_INPUT_MAX:
            input_length = "medium"
        else:
            input_length = "long"

        # Classify output length
        if output_tokens <= cls.SHORT_OUTPUT_MAX:
            output_length = "short"
        elif output_tokens <= cls.MEDIUM_OUTPUT_MAX:
            output_length = "medium"
        else:
            output_length = "long"

        # Generate ID
        id = f"{input_length[0].upper()}_{output_length[0].upper()}"

        return cls(
            input_length=input_length,
            output_length=output_length,
            id=id
        )


class ScenarioClassifier:
    """Scenario 分類器"""

    def classify(
        self,
        input_tokens: int,
        output_tokens: int,
        batch_size: int = 1,
        concurrency: int = 1
    ) -> Dict[str, Any]:
        """
        分類測試為 scenario

        Args:
            input_tokens: 輸入 token 數量
            output_tokens: 輸出 token 數量
            batch_size: batch size
            concurrency: 並發數

        Returns:
            包含 scenario 資訊的字典
        """
        scenario = Scenario.from_tokens(input_tokens, output_tokens)

        return {
            'scenario_id': scenario.id,
            'input_length': scenario.input_length,
            'output_length': scenario.output_length,
            'batch_size': batch_size,
            'concurrency': concurrency
        }
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_scenario.py -v`

Expected: PASS (all 6 tests pass)

**Step 5: Commit**

```bash
git add tests/test_scenario.py evaluators/scenario.py
git commit -m "feat: add Scenario classification for input/output length analysis

- Implements 9 scenarios based on input/output token lengths
- Supports S_S, S_M, S_L, M_S, M_M, M_L, L_S, L_M, L_L combinations
- Includes ScenarioClassifier for easy classification
- Enables multi-dimensional analysis (scenario × batch size × concurrency)
- Comprehensive unit tests for boundary conditions"
```

---

## Task 5: 創建 ReportGenerator 基礎架構

**Files:**
- Create: `evaluators/report_generator.py`
- Test: `tests/test_report_generator.py` (basic structure test)

**Step 1: Write the failing test**

Create file: `tests/test_report_generator.py`

```python
"""
Tests for ReportGenerator
"""

import pytest
from evaluators.report_generator import ReportGenerator


def test_report_generator_initialization():
    """Test ReportGenerator initialization"""
    metadata = {
        'environment': 'NVIDIA GB10',
        'hardware': 'RTX 5090 (24GB)',
        'test_date': '2026-03-05',
        'model': 'Qwen3-Code-30B'
    }

    generator = ReportGenerator({}, metadata)

    assert generator.metadata == metadata
    assert generator.data == {}


def test_report_generator_generate_layer1_structure():
    """Test Layer 1 report generation creates structure"""
    metadata = {'environment': 'test'}
    generator = ReportGenerator({}, metadata)

    report = generator.generate_layer1_report()

    assert isinstance(report, str)
    assert '# Layer 1: Executive Summary' in report
    assert '## Environment' in report


def test_report_generator_generate_layer2_structure():
    """Test Layer 2 report generation creates structure"""
    metadata = {'environment': 'test'}
    generator = ReportGenerator({}, metadata)

    report = generator.generate_layer2_report()

    assert isinstance(report, str)
    assert '# Layer 2: Scenario Analysis' in report
```

**Step 3: Write minimal implementation**

Create file: `evaluators/report_generator.py`

```python
"""
Report Generator - 生成評估報告與視覺化圖表
"""

from typing import Dict, Any, List
from datetime import datetime


class ReportGenerator:
    """報告生成器"""

    def __init__(self, data: Dict[str, Any], metadata: Dict[str, Any]):
        """
        初始化報告生成器

        Args:
            data: 統計分析結果數據
            metadata: 硬體環境資訊
        """
        self.data = data
        self.metadata = metadata

    def generate_layer1_report(self) -> str:
        """
        生成 Layer 1 報告（高層次摘要）

        Returns:
            Markdown 格式的報告
        """
        lines = [
            "# Layer 1: Executive Summary",
            "",
            "## Environment",
            "",
            f"- **Environment**: {self.metadata.get('environment', 'Unknown')}",
            f"- **Hardware**: {self.metadata.get('hardware', 'Unknown')}",
            f"- **Test Date**: {self.metadata.get('test_date', datetime.now().strftime('%Y-%m-%d'))}",
            f"- **Model**: {self.metadata.get('model', 'Unknown')}",
            "",
            "## Key Metrics",
            "",
            "*To be populated with actual metrics data*",
            "",
            "## Cost Analysis",
            "",
            "*To be populated with cost data*",
            "",
            "## Recommendations",
            "",
            "*To be populated with recommendations*",
        ]

        return "\n".join(lines)

    def generate_layer2_report(self) -> str:
        """
        生成 Layer 2 報告（Scenario-level 詳細分析）

        Returns:
            Markdown 格式的報告
        """
        lines = [
            "# Layer 2: Scenario Analysis",
            "",
            "## Scenario Overview",
            "",
            "This report provides detailed analysis across 9 scenarios:",
            "",
            "| Input \\ Output | Short | Medium | Long |",
            "|-----------------|-------|--------|------|",
            "| **Short**       | S_S   | S_M    | S_L  |",
            "| **Medium**      | M_S   | M_M    | M_L  |",
            "| **Long**        | L_S   | L_M    | L_L  |",
            "",
            "## Metrics by Scenario",
            "",
            "*To be populated with scenario-level metrics*",
            "",
            "## Batch Size Analysis",
            "",
            "*To be populated with batch size analysis*",
            "",
            "## Concurrency Analysis",
            "",
            "*To be populated with concurrency analysis*",
        ]

        return "\n".join(lines)

    def generate_charts(self) -> List[str]:
        """
        生成圖表（預留方法，後續實現）

        Returns:
            圖表文件路徑列表
        """
        return []

    def _create_bar_chart(self, data: Dict, title: str) -> str:
        """建立長條圖（預留方法）"""
        pass

    def _create_heatmap(self, data: Dict, title: str) -> str:
        """建立熱力圖（預留方法）"""
        pass

    def _create_boxplot(self, data: Dict, title: str) -> str:
        """建立箱型圖（預留方法）"""
        pass

    def _create_cdf_plot(self, data: Dict, title: str) -> str:
        """建立 CDF 圖（預留方法）"""
        pass

    def _create_line_chart(self, data: Dict, title: str) -> str:
        """建立折線圖（預留方法）"""
        pass
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_report_generator.py -v`

Expected: PASS (all 3 tests pass)

**Step 5: Commit**

```bash
git add tests/test_report_generator.py evaluators/report_generator.py
git commit -m "feat: add ReportGenerator skeleton for two-layer reporting

- Implements basic Layer 1 (executive summary) report structure
- Implements basic Layer 2 (scenario analysis) report structure
- Provides placeholder methods for chart generation
- Includes metadata handling for environment information
- Foundation for future chart implementation"
```

---

## Task 6: 更新 __init__.py 導出新模組

**Files:**
- Modify: `evaluators/__init__.py:5-22`

**Step 1: Update imports**

Modify file: `evaluators/__init__.py`

Find:
```python
from .base import BaseEvaluator, GenerationResult
from .metrics import Metrics, PerformanceMetrics, CostMetrics
from .local import LocalEvaluator
from .bedrock import BedrockEvaluator
from .ec2 import EC2Evaluator
from .mock import MockEvaluator

__all__ = [
    'BaseEvaluator',
    'GenerationResult',
    'LocalEvaluator',
    'BedrockEvaluator',
    'EC2Evaluator',
    'MockEvaluator',
    'Metrics',
    'PerformanceMetrics',
    'CostMetrics'
]
```

Replace with:
```python
from .base import BaseEvaluator, GenerationResult
from .metrics import Metrics, PerformanceMetrics, CostMetrics
from .metrics_calculator import MetricsCalculator
from .statistics_analyzer import StatisticsAnalyzer
from .scenario import Scenario, ScenarioClassifier
from .report_generator import ReportGenerator
from .local import LocalEvaluator
from .bedrock import BedrockEvaluator
from .ec2 import EC2Evaluator
from .mock import MockEvaluator

__all__ = [
    'BaseEvaluator',
    'GenerationResult',
    'MetricsCalculator',
    'StatisticsAnalyzer',
    'Scenario',
    'ScenarioClassifier',
    'ReportGenerator',
    'LocalEvaluator',
    'BedrockEvaluator',
    'EC2Evaluator',
    'MockEvaluator',
    'Metrics',
    'PerformanceMetrics',
    'CostMetrics'
]
```

**Step 2: Verify imports work**

Run: `python -c "from evaluators import MetricsCalculator, StatisticsAnalyzer, Scenario, ReportGenerator; print('All imports successful')"`

Expected: "All imports successful"

**Step 3: Commit**

```bash
git add evaluators/__init__.py
git commit -m "chore: export new modules in __init__.py

- Exports MetricsCalculator for per-token metrics
- Exports StatisticsAnalyzer for multi-dimensional analysis
- Exports Scenario and ScenarioClassifier for classification
- Exports ReportGenerator for report generation"
```

---

## Task 7: 創建整合測試驗證完整流程

**Files:**
- Create: `tests/test_integration_metrics.py`

**Step 1: Write the integration test**

Create file: `tests/test_integration_metrics.py`

```python
"""
Integration tests for metrics enhancement workflow
"""

import pytest
from evaluators import (
    MetricsCalculator,
    StatisticsAnalyzer,
    Scenario,
    ScenarioClassifier,
    ReportGenerator
)


def test_complete_metrics_workflow():
    """Test complete workflow from timestamps to statistics"""
    # Step 1: Simulate token timestamps
    timestamps = [0.0, 0.234, 0.252, 0.270, 0.288, 0.306]

    # Step 2: Calculate metrics
    calculator = MetricsCalculator(timestamps)
    metrics = calculator.calculate_all()

    assert metrics['ttft'] == 0.0
    assert metrics['ttl'] == 306.0
    assert metrics['num_tokens'] == 5

    # Step 3: Classify scenario
    input_tokens = 50
    output_tokens = metrics['num_tokens']
    scenario = Scenario.from_tokens(input_tokens, output_tokens)

    assert scenario.id == "S_S"

    # Step 4: Collect multiple results and analyze
    results = []
    for i in range(10):
        timestamps = [0.0, 0.2 + i*0.01, 0.4 + i*0.01]
        calc = MetricsCalculator(timestamps)
        metrics = calc.calculate_all()

        results.append({
            'scenario_id': scenario.id,
            'ttft': metrics['ttft'],
            'tpot': metrics['tpot'],
            'ttl': metrics['ttl'],
            'batch_size': 1,
            'concurrency': 1
        })

    # Step 5: Analyze statistics
    analyzer = StatisticsAnalyzer()
    stats_by_scenario = analyzer.group_by_scenario(
        results,
        ['ttft', 'tpot', 'ttl']
    )

    assert 'S_S' in stats_by_scenario
    assert stats_by_scenario['S_S']['ttft']['count'] == 10
    assert 'mean' in stats_by_scenario['S_S']['ttft']

    # Step 6: Generate report
    metadata = {
        'environment': 'Test Environment',
        'test_date': '2026-03-05',
        'model': 'Test Model'
    }

    generator = ReportGenerator(stats_by_scenario, metadata)
    layer1_report = generator.generate_layer1_report()
    layer2_report = generator.generate_layer2_report()

    assert '# Layer 1: Executive Summary' in layer1_report
    assert '# Layer 2: Scenario Analysis' in layer2_report
    assert 'Test Environment' in layer1_report


def test_multi_scenario_analysis():
    """Test analysis across multiple scenarios"""
    analyzer = StatisticsAnalyzer()

    # Generate data for different scenarios
    results = []
    scenarios_data = [
        (50, 50, 'S_S'),
        (500, 200, 'M_M'),
        (1500, 600, 'L_L'),
    ]

    for input_tokens, output_tokens, expected_id in scenarios_data:
        scenario = Scenario.from_tokens(input_tokens, output_tokens)

        for i in range(5):
            results.append({
                'scenario_id': scenario.id,
                'ttft': 100.0 + i * 10,
                'tpot': 10.0 + i,
                'ttl': 200.0 + i * 20,
                'batch_size': 1,
                'concurrency': 1
            })

    # Analyze by scenario
    stats = analyzer.group_by_scenario(results, ['ttft', 'tpot', 'ttl'])

    assert 'S_S' in stats
    assert 'M_M' in stats
    assert 'L_L' in stats
    assert stats['S_S']['ttft']['count'] == 5


def test_batch_size_analysis():
    """Test batch size analysis"""
    analyzer = StatisticsAnalyzer()

    results = []
    for batch_size in [1, 8, 16]:
        for i in range(10):
            results.append({
                'scenario_id': 'S_S',
                'ttft': 100.0 + batch_size,
                'throughput': 10.0 * batch_size,
                'batch_size': batch_size,
                'concurrency': 1
            })

    stats = analyzer.group_by_batch_size(results, ['ttft', 'throughput'])

    assert 1 in stats
    assert 8 in stats
    assert 16 in stats
    assert stats[1]['throughput']['mean'] == pytest.approx(10.0)
    assert stats[8]['throughput']['mean'] == pytest.approx(80.0)


def test_concurrency_analysis():
    """Test concurrency analysis"""
    analyzer = StatisticsAnalyzer()

    results = []
    for concurrency in [1, 10, 50]:
        for i in range(10):
            results.append({
                'scenario_id': 'S_S',
                'ttft': 100.0 * (1 + concurrency / 10),
                'ttl': 200.0 * (1 + concurrency / 10),
                'concurrency': concurrency
            })

    stats = analyzer.group_by_concurrency(results, ['ttft', 'ttl'])

    assert 1 in stats
    assert 10 in stats
    assert 50 in stats
```

**Step 2: Run integration tests**

Run: `pytest tests/test_integration_metrics.py -v`

Expected: PASS (all 4 tests pass)

**Step 3: Commit**

```bash
git add tests/test_integration_metrics.py
git commit -m "test: add integration tests for metrics enhancement workflow

- Tests complete workflow from timestamps to statistics
- Validates multi-scenario analysis
- Tests batch size analysis
- Tests concurrency analysis
- Ensures all modules work together correctly"
```

---

## Task 8: 更新配置文件範例

**Files:**
- Create: `config/metrics_example.yaml`

**Step 1: Create example configuration**

Create file: `config/metrics_example.yaml`

```yaml
# Metrics Enhancement Configuration Example

# Scenarios to test
scenarios:
  # Short input / Short output
  - id: S_S
    input_tokens: 50
    output_tokens: 50
  - id: S_M
    input_tokens: 50
    output_tokens: 200
  - id: S_L
    input_tokens: 50
    output_tokens: 500

  # Medium input / Short output
  - id: M_S
    input_tokens: 500
    output_tokens: 50
  - id: M_M
    input_tokens: 500
    output_tokens: 200
  - id: M_L
    input_tokens: 500
    output_tokens: 500

  # Long input / Short output
  - id: L_S
    input_tokens: 1000
    output_tokens: 50
  - id: L_M
    input_tokens: 1000
    output_tokens: 200
  - id: L_L
    input_tokens: 1000
    output_tokens: 500

# Batch sizes to test
batch_sizes:
  - 1
  - 8
  - 16

# Concurrency levels to test
concurrency:
  low:
    - 1
    - 5
  medium:
    - 10
    - 20
    - 50
  high:
    - 100
    - 200

# Metrics to collect
metrics:
  - ttft      # Time To First Token
  - tpot      # Time Per Output Token
  - ttl       # Time To Last Token
  - itl       # Inter-Token Latency
  - throughput # Throughput
  - token_rate # Token Generation Rate

# Statistics to calculate
statistics:
  - mean
  - median
  - std
  - p50
  - p95
  - p99
  - min
  - max

# Report configuration
report:
  layers:
    - layer1  # Executive summary
    - layer2  # Scenario analysis

  # Output directory
  output_dir: "results"

  # Chart types to generate
  charts:
    - bar
    - heatmap
    - boxplot
    - cdf
    - line

# Metadata template
metadata:
  environment: "{{ ENVIRONMENT_NAME }}"
  hardware: "{{ HARDWARE_SPEC }}"
  test_date: "{{ TEST_DATE }}"
  model: "{{ MODEL_NAME }}"
  vllm_version: "{{ VLLM_VERSION }}"
```

**Step 2: Commit**

```bash
git add config/metrics_example.yaml
git commit -m "docs: add metrics enhancement configuration example

- Provides example configuration for new metrics system
- Defines all 9 scenarios with token counts
- Specifies batch sizes and concurrency levels
- Lists all metrics and statistics to collect
- Includes report configuration and metadata template"
```

---

## Task 9: 創建文檔說明使用方式

**Files:**
- Create: `docs/metrics-enhancement-guide.md`

**Step 1: Create documentation**

Create file: `docs/metrics-enhancement-guide.md`

```markdown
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
```

**Step 2: Commit**

```bash
git add docs/metrics-enhancement-guide.md
git commit -m "docs: add metrics enhancement usage guide

- Documents all 6 core metrics (TTFT, TPOT, TTL, ITL, Throughput, Token Rate)
- Explains 9-scenario classification system
- Provides usage examples for all modules
- Includes configuration and testing instructions"
```

---

## Summary

此實現計劃將創建：

1. **MetricsCalculator** - 精確計算 TTFT、TPOT、TTL、ITL、Token Rate
2. **StatisticsAnalyzer** - 多維度統計分析（scenario、batch size、concurrency）
3. **Scenario** - 9 個場景的分類系統
4. **ReportGenerator** - 兩層報告生成（Layer 1 + Layer 2）
5. **更新的 GenerationResult** - 支援逐 token 測量
6. **完整的測試** - 單元測試 + 整合測試
7. **配置範例與文檔** - 使用指南

所有任務遵循 TDD 原則，每個步驟 2-5 分鐘可完成，頻繁提交。
