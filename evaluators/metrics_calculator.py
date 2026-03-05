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
            TTFT in seconds
        """
        return self.timestamps[0]

    def calculate_ttl(self) -> float:
        """
        計算 Time To Last Token (TTL)

        Returns:
            TTL in seconds
        """
        return self.timestamps[-1]

    def calculate_itl(self) -> List[float]:
        """
        計算 Inter-Token Latency (ITL)

        Returns:
            List of ITL values in seconds
        """
        itl = []
        for i in range(len(self.timestamps) - 1):
            itl.append(self.timestamps[i+1] - self.timestamps[i])
        return itl

    def calculate_tpot(self) -> float:
        """
        計算 Time Per Output Token (TPOT)

        TPOT = (TTL - TTFT) / (N - 1)

        Returns:
            TPOT in seconds per token
        """
        ttl_sec = self.timestamps[-1]
        ttft_sec = self.timestamps[0]
        num_tokens = len(self.timestamps) - 1

        if num_tokens <= 0:
            return 0.0

        return (ttl_sec - ttft_sec) / num_tokens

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

        generation_time = (ttl_sec - ttft_sec) / 1000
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
