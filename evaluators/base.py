"""
基礎評估器抽象類別
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import time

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
