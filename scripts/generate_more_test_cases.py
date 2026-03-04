#!/usr/bin/env python3
"""
生成更多測試案例
"""

import yaml
from pathlib import Path

def generate_extended_test_cases():
    """生成擴展的測試案例集"""

    # Short cases (簡單的 HDL 任務)
    short_cases = [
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
        {
            'id': 'hdl_short_003',
            'category': 'hdl',
            'subcategory': 'short',
            'source': 'sample',
            'task': '設計一個 D 觸發器',
            'difficulty': 'beginner',
            'expected_input_tokens': 60,
        },
        {
            'id': 'hdl_short_004',
            'category': 'hdl',
            'subcategory': 'short',
            'source': 'sample',
            'task': '設計一個 4-to-1 多工器',
            'difficulty': 'beginner',
            'expected_input_tokens': 70,
        },
        {
            'id': 'hdl_short_005',
            'category': 'hdl',
            'subcategory': 'short',
            'source': 'sample',
            'task': '設計一個 8-bit 移位暫存器',
            'difficulty': 'beginner',
            'expected_input_tokens': 75,
        },
    ]

    # Medium cases (中等複雜度的 HDL 任務)
    medium_cases = [
        {
            'id': 'hdl_medium_001',
            'category': 'hdl',
            'subcategory': 'medium',
            'source': 'sample',
            'task': '設計一個 UART 控制器，包含發送和接收邏輯',
            'difficulty': 'intermediate',
            'expected_input_tokens': 400,
        },
        {
            'id': 'hdl_medium_002',
            'category': 'hdl',
            'subcategory': 'medium',
            'source': 'sample',
            'task': '設計一個 SPI 主控制器，支援 CPOL 和 CPHA 配置',
            'difficulty': 'intermediate',
            'expected_input_tokens': 450,
        },
        {
            'id': 'hdl_medium_003',
            'category': 'hdl',
            'subcategory': 'medium',
            'source': 'sample',
            'task': '設計一個 I2C 主機介面，包含起始、停止條件檢測',
            'difficulty': 'intermediate',
            'expected_input_tokens': 420,
        },
        {
            'id': 'hdl_medium_004',
            'category': 'hdl',
            'subcategory': 'medium',
            'source': 'sample',
            'task': '設計一個 FIFO 緩衝區，深度為 16，支援滿和空標誌',
            'difficulty': 'intermediate',
            'expected_input_tokens': 380,
        },
        {
            'id': 'hdl_medium_005',
            'category': 'hdl',
            'subcategory': 'medium',
            'source': 'sample',
            'task': '設計一個 PWM 控制器，可配置頻率和占空比',
            'difficulty': 'intermediate',
            'expected_input_tokens': 350,
        },
    ]

    # Long cases (複雜的 HDL 任務)
    long_cases = [
        {
            'id': 'hdl_long_001',
            'category': 'hdl',
            'subcategory': 'long',
            'source': 'sample',
            'task': '設計一個 RISC-V 處理器的整數執行單元，支援基本指令集',
            'difficulty': 'advanced',
            'expected_input_tokens': 1200,
        },
        {
            'id': 'hdl_long_002',
            'category': 'hdl',
            'subcategory': 'long',
            'source': 'sample',
            'task': '設計一個 DDR3 記憶體控制器，包含讀寫通道、時序校準和刷新邏輯',
            'difficulty': 'advanced',
            'expected_input_tokens': 1500,
        },
        {
            'id': 'hdl_long_003',
            'category': 'hdl',
            'subcategory': 'long',
            'source': 'sample',
            'task': '設計一個 PCIe Gen2 訓練序列邏輯，包含鏈路訓練和速度協商',
            'difficulty': 'advanced',
            'expected_input_tokens': 1400,
        },
        {
            'id': 'hdl_long_004',
            'category': 'hdl',
            'subcategory': 'long',
            'source': 'sample',
            'task': '設計一個以太網 MAC 層，支援 10/100/1000 Mbps 速度和自動協商',
            'difficulty': 'advanced',
            'expected_input_tokens': 1600,
        },
    ]

    output_path = Path("test_cases/hdl")

    all_cases = {
        'short': short_cases,
        'medium': medium_cases,
        'long': long_cases,
    }

    total = 0
    for category, cases in all_cases.items():
        category_dir = output_path / category
        category_dir.mkdir(parents=True, exist_ok=True)

        for case in cases:
            output_file = category_dir / f"{case['id']}.yaml"
            with open(output_file, 'w') as f:
                yaml.dump(case, f, default_flow_style=False, allow_unicode=True)
            total += 1

        print(f"✓ 建立了 {len(cases)} 個 {category} 測試案例")

    return total

if __name__ == "__main__":
    print("=== 生成擴展測試案例集 ===\n")
    total = generate_extended_test_cases()
    print(f"\n總計: {total} 個測試案例已生成")
    print(f"  - Short: 5 個")
    print(f"  - Medium: 5 個")
    print(f"  - Long: 4 個")
