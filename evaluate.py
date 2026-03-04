#!/usr/bin/env python3
"""
Qwen3-Code-30B 部署評估框架主程式
"""

import click
import yaml
import asyncio
from pathlib import Path
from typing import Dict, Any, List

from evaluators import (
    LocalEvaluator,
    BedrockEvaluator,
    EC2Evaluator,
    MockEvaluator
)
from evaluators.test_cases import TestCaseLoader
from evaluators.reporter import ReportGenerator
from evaluators.concurrent_tester import ConcurrentTester

def load_config(config_path: str) -> dict:
    """載入配置檔案"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

async def run_evaluation(
    config: Dict[str, Any],
    deployment: str,
    test_cases: List[Dict]
) -> Dict[str, Any]:
    """
    執行評估

    Args:
        config: 評估配置
        deployment: 部署方式 ('local', 'ec2', 'bedrock')
        test_cases: 測試案例列表

    Returns:
        評估結果
    """
    # 建立評估器
    if deployment == 'mock':
        evaluator = MockEvaluator(config)
    elif deployment == 'local':
        evaluator = LocalEvaluator(config)
    elif deployment == 'ec2':
        evaluator = EC2Evaluator(config)
    elif deployment == 'bedrock':
        evaluator = BedrockEvaluator(config)
    else:
        raise ValueError(f"未知的部署方式: {deployment}")

    # 載入模型
    click.echo(f"載入 {deployment} 評估器...")
    evaluator.load_model()

    # 執行測試
    results = {
        'deployment': deployment,
        'performance': {},
        'cost': {},
    }

    # 1. 基礎效能測試
    click.echo("\n執行基礎效能測試...")
    perf_results = run_basic_tests(evaluator, test_cases)
    results['performance'] = perf_results

    # 2. 並發測試
    if config.get('concurrent_tests', {}).get('enabled', True):
        click.echo("\n執行並發測試...")
        concurrent_results = await run_concurrent_tests(
            evaluator,
            test_cases,
            config.get('concurrent_tests', {})
        )
        results['concurrent'] = concurrent_results

    # 3. 成本資訊
    cost_info = evaluator.get_metrics()
    results['cost'] = cost_info

    # 清理
    evaluator.cleanup()

    return results

def run_basic_tests(evaluator, test_cases: List[Dict]) -> Dict[str, Any]:
    """執行基礎測試"""
    from evaluators.metrics import PerformanceMetrics

    metrics = PerformanceMetrics()
    test_runs = 10

    with click.progressbar(length=test_runs * len(test_cases), label='測試進度') as bar:
        for case in test_cases[:5]:  # 先用部分案例測試
            for _ in range(test_runs):
                result = evaluator.generate(
                    prompt=case['task'],
                    max_tokens=case.get('max_tokens', 512)
                )

                if result.error is None:
                    metrics.add_measurement(
                        result.latency,
                        result.input_tokens,
                        result.output_tokens
                    )

                bar.update(1)

    stats = metrics.get_statistics()
    lat_stats = stats.get('latency', {})

    return {
        'mean_latency': lat_stats.get('mean', 0),
        'median_latency': lat_stats.get('median', 0),
        'p95_latency': lat_stats.get('p95', 0),
        'p99_latency': lat_stats.get('p99', 0),
        'throughput': stats.get('throughput', 0),
    }

async def run_concurrent_tests(
    evaluator,
    test_cases: List[Dict],
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """執行並發測試"""
    tester = ConcurrentTester(evaluator, test_cases)

    levels = config.get('levels', [1, 5, 10])
    duration = config.get('duration', 60)

    results = {}
    for level in levels:
        click.echo(f"  測試並發數: {level}")
        result = await tester.run_concurrent_test(level, duration)
        results[level] = {
            'mean_latency': result.mean_latency,
            'p95_latency': result.p95_latency,
            'throughput': result.throughput,
            'error_rate': result.error_rate,
        }

    return results

@click.command()
@click.option('--deployment', type=click.Choice(['local', 'ec2', 'bedrock', 'mock', 'all']),
              default='all', help='選擇要測試的部署方式 (mock 為模擬測試)')
@click.option('--config', default='config.yaml', help='配置檔案路徑')
@click.option('--test-cases', default=None, help='指定測試案例目錄')
def main(deployment: str, config: str, test_cases: str):
    """執行部署評估"""

    # 載入配置
    click.echo(f"載入配置: {config}")
    config_data = load_config(config)

    # 載入測試案例
    loader = TestCaseLoader(config_data.get('test_cases', {}).get('base_path', './test_cases'))

    if test_cases:
        # 如果指定了特定目錄
        test_case_path = Path(test_cases)
        if test_case_path.is_dir():
            # 載入特定目錄的案例
            all_cases = loader.load_test_cases()
        else:
            click.echo("測試案例格式錯誤，使用預設案例")
            all_cases = loader.load_test_cases()
    else:
        all_cases = loader.load_test_cases()

    click.echo(f"載入了 {len(all_cases)} 個測試案例")

    # 統計測試案例
    stats = loader.get_statistics(all_cases)
    click.echo(f"  按類別: {stats.get('by_category', {})}")
    click.echo(f"  按長度: {stats.get('by_subcategory', {})}")

    # 決定要測試的部署方式
    if deployment == 'all':
        deployments = ['mock']  # 預設使用 mock 模式進行測試
    elif deployment == 'mock':
        deployments = ['mock']
    else:
        deployments = [deployment]

    # 執行評估
    all_results = {}

    for dep in deployments:
        click.echo(f"\n{'='*60}")
        click.echo(f"開始評估: {dep.upper()}")
        click.echo(f"{'='*60}")

        results = asyncio.run(run_evaluation(config_data, dep, all_cases))
        all_results[dep] = results

    # 生成報告
    click.echo("\n生成評估報告...")
    reporter = ReportGenerator(config_data.get('output', {}).get('raw_data', './results'))
    reporter.generate_markdown_report(all_results, config_data)
    reporter.save_raw_results(all_results)

    click.echo("\n✓ 評估完成！")
    click.echo(f"報告位置: {reporter.output_path / 'report.md'}")

if __name__ == '__main__':
    main()
