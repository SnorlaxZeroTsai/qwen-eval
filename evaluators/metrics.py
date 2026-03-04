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
            'throughput': len(self.latencies) / sum(self.latencies) if self.latencies else 0,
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

# Metrics alias for compatibility
Metrics = PerformanceMetrics
