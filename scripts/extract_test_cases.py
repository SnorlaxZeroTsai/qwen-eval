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
