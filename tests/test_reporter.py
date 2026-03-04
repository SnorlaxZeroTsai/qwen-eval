import pytest
from evaluators.reporter import ReportGenerator
from pathlib import Path
import tempfile

def test_reporter_init():
    with tempfile.TemporaryDirectory() as tmpdir:
        reporter = ReportGenerator(tmpdir)
        assert reporter.output_path == Path(tmpdir)

def test_generate_markdown_report():
    with tempfile.TemporaryDirectory() as tmpdir:
        reporter = ReportGenerator(tmpdir)

        results = {
            'local': {
                'performance': {
                    'mean_latency': 2.3,
                    'p95_latency': 3.1,
                    'throughput': 15.5,
                }
            },
            'bedrock': {
                'performance': {
                    'mean_latency': 1.8,
                    'p95_latency': 2.2,
                    'throughput': 25.0,
                }
            }
        }

        config = {'model': {'name': 'test-model'}}

        report = reporter.generate_markdown_report(results, config)

        assert 'test-model' in report
        assert 'Local' in report or 'local' in report
        assert '2.30' in report or '2.3' in report

        # 檢查檔案是否建立
        assert (reporter.output_path / "report.md").exists()
