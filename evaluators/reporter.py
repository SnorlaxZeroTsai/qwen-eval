"""
評估結果報告生成器
"""

import json
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime

class ReportGenerator:
    """報告生成器"""

    def __init__(self, output_path: str = "./results"):
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)

    def generate_markdown_report(
        self,
        results: Dict[str, Dict],
        config: Dict[str, Any]
    ) -> str:
        """
        生成 Markdown 格式的報告

        Args:
            results: 評估結果，格式為 {deployment_name: result_data}
            config: 評估配置

        Returns:
            報告內容
        """
        lines = []

        # 標題
        lines.append("# Qwen3-Code-30B 部署評估報告")
        lines.append("")
        lines.append(f"**測試日期**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"**模型**: {config.get('model', {}).get('name', 'Unknown')}")
        lines.append("")
        lines.append("---")
        lines.append("")

        # 執行摘要
        lines.append("## 執行摘要")
        lines.append("")
        lines.append("### 主要發現")
        lines.append("")
        lines.append("| 指標 | " + " | ".join(results.keys()) + " |")
        lines.append("|" + "---|" * (len(results) + 1))

        # 比較各種部署方式的指標
        self._add_comparison_table(lines, results)

        lines.append("")
        lines.append("---")
        lines.append("")

        # 詳細分析
        lines.append("## 詳細分析")
        lines.append("")

        for deployment, data in results.items():
            lines.append(f"### {deployment.upper()} 部署")
            lines.append("")

            # 效能分析
            if 'performance' in data:
                self._add_performance_section(lines, deployment, data['performance'])

            # 成本分析
            if 'cost' in data:
                self._add_cost_section(lines, deployment, data['cost'])

            lines.append("")

        # 結論與建議
        lines.append("## 結論與建議")
        lines.append("")
        lines.append("*待完成：根據測試結果提供建議*")
        lines.append("")

        report_content = "\n".join(lines)

        # 儲存報告
        report_file = self.output_path / "report.md"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"✓ 報告已生成: {report_file}")

        return report_content

    def _add_comparison_table(self, lines: List[str], results: Dict[str, Dict]):
        """添加比較表格"""
        # 假設每個結果都有 performance 資料
        metrics = ['平均延遲 (s)', 'P95 延遲 (s)', '吞吐量 (req/s)']

        for metric in metrics:
            row = [metric]
            for deployment_data in results.values():
                perf = deployment_data.get('performance', {})
                if '平均延遲' in metric:
                    value = f"{perf.get('mean_latency', 0):.2f}"
                elif 'P95 延遲' in metric:
                    value = f"{perf.get('p95_latency', 0):.2f}"
                else:
                    value = f"{perf.get('throughput', 0):.2f}"
                row.append(value)
            lines.append("| " + " | ".join(row) + " |")

    def _add_performance_section(self, lines: List[str], deployment: str, perf: Dict):
        """添加效能分析部分"""
        lines.append("#### 效能指標")
        lines.append("")
        lines.append(f"- **平均延遲**: {perf.get('mean_latency', 0):.3f} 秒")
        lines.append(f"- **中位數延遲**: {perf.get('median_latency', 0):.3f} 秒")
        lines.append(f"- **P95 延遲**: {perf.get('p95_latency', 0):.3f} 秒")
        lines.append(f"- **P99 延遲**: {perf.get('p99_latency', 0):.3f} 秒")
        lines.append(f"- **吞吐量**: {perf.get('throughput', 0):.2f} req/s")
        lines.append("")

    def _add_cost_section(self, lines: List[str], deployment: str, cost: Dict):
        """添加成本分析部分"""
        lines.append("#### 成本分析")
        lines.append("")
        total_cost = cost.get('total', 0)
        lines.append(f"- **總成本**: ${total_cost:.4f}")

        if deployment == 'bedrock':
            lines.append(f"  - 輸入成本: ${cost.get('input', 0):.4f}")
            lines.append(f"  - 輸出成本: ${cost.get('output', 0):.4f}")

        lines.append("")

    def save_raw_results(self, results: Dict[str, Dict]) -> None:
        """儲存原始結果為 JSON"""
        raw_dir = self.output_path / "raw"
        raw_dir.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        raw_file = raw_dir / f"results_{timestamp}.json"

        with open(raw_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"✓ 原始結果已儲存: {raw_file}")
