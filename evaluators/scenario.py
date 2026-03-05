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
        # Classify input length (boundaries are inclusive)
        if input_tokens <= cls.SHORT_INPUT_MAX:
            input_length = "short"
        elif input_tokens < cls.MEDIUM_INPUT_MAX:
            input_length = "medium"
        else:
            input_length = "long"

        # Classify output length (boundaries are exclusive for short/medium)
        if output_tokens < cls.SHORT_OUTPUT_MAX:
            output_length = "short"
        elif output_tokens < cls.MEDIUM_OUTPUT_MAX:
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
