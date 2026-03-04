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
