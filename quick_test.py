#!/usr/bin/env python3
"""
快速測試腳本 - 驗證框架功能
"""

import sys
sys.path.insert(0, '/home/zero/qwen3-code-eval')

from evaluators import MockEvaluator
from evaluators.test_cases import TestCaseLoader
from evaluators.reporter import ReportGenerator
import yaml

def quick_test():
    """快速測試框架功能"""
    print("=== Qwen3-Code-30B 評估框架快速測試 ===\n")

    # 1. 載入配置
    print("1. 載入配置...")
    with open('config.yaml') as f:
        config = yaml.safe_load(f)
    print("   ✓ 配置載入成功")

    # 2. 載入測試案例
    print("\n2. 載入測試案例...")
    loader = TestCaseLoader('./test_cases')
    test_cases = loader.load_test_cases()[:3]  # 只用 3 個案例
    print(f"   ✓ 載入了 {len(test_cases)} 個測試案例")

    # 3. 初始化評估器
    print("\n3. 初始化 Mock 評估器...")
    evaluator = MockEvaluator(config)
    evaluator.load_model()

    # 4. 執行測試
    print("\n4. 執行測試 (3 個案例 x 2 次)...")
    for i, case in enumerate(test_cases, 1):
        print(f"   測試案例 {i}: {case['id']}")
        for j in range(2):
            result = evaluator.generate(case['task'], max_tokens=100)
            print(f"     第 {j+1} 次: 延遲 {result.latency:.3f}s, "
                  f"輸入 {result.input_tokens} tokens, "
                  f"輸出 {result.output_tokens} tokens")

    # 5. 獲取指標
    print("\n5. 獲取評估指標...")
    metrics = evaluator.get_metrics()
    print(f"   總請求數: {metrics['total_requests']}")
    print(f"   平均延遲: {metrics['mean_latency']:.3f}s")
    print(f"   P95 延遲: {metrics['p95_latency']:.3f}s")
    print(f"   吞吐量: {metrics['throughput']:.2f} req/s")
    print(f"   總輸入 tokens: {metrics['total_input_tokens']}")
    print(f"   總輸出 tokens: {metrics['total_output_tokens']}")

    # 6. 生成報告
    print("\n6. 生成測試報告...")
    results = {
        'mock': {
            'deployment': 'mock',
            'performance': {
                'mean_latency': metrics['mean_latency'],
                'p95_latency': metrics['p95_latency'],
                'throughput': metrics['throughput'],
            },
            'cost': metrics,
        }
    }

    reporter = ReportGenerator('./results')
    reporter.generate_markdown_report(results, config)

    # 7. 清理
    print("\n7. 清理資源...")
    evaluator.cleanup()

    print("\n=== 測試完成 ===")
    print(f"✓ 框架功能正常")
    print(f"✓ 測試報告: {reporter.output_path / 'report.md'}")

if __name__ == '__main__':
    quick_test()
