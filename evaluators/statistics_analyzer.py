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
