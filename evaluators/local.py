"""
本地部署評估器（使用 vLLM）
"""

import time
import subprocess
from typing import Dict, Any
from openai import OpenAI
from .base import BaseEvaluator, GenerationResult

class LocalEvaluator(BaseEvaluator):
    """本地部署評估器"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.vllm_config = config.get('deployment', {}).get('local', {})
        self.host = self.vllm_config.get('host', '127.0.0.1')
        self.port = self.vllm_config.get('port', 8000)
        self.base_url = f"http://{self.host}:{self.port}/v1"
        self.client = None
        self.server_process = None

    def load_model(self) -> None:
        """啟動 vLLM 伺服器"""
        # 檢查伺服器是否已經在運行
        if self._is_server_running():
            print(f"✓ vLLM 伺服器已在 {self.base_url} 運行")
        else:
            print(f"啟動 vLLM 伺服器於 {self.base_url}...")
            self._start_vllm_server()

        # 初始化 OpenAI client
        self.client = OpenAI(
            base_url=self.base_url,
            api_key="dummy"  # vLLM 不需要真實 API key
        )

        self._initialized = True
        print("✓ 本地評估器初始化完成")

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs) -> GenerationResult:
        """執行推論"""
        if not self._initialized:
            raise RuntimeError("評估器未初始化，請先呼叫 load_model()")

        start_time = time.time()

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=kwargs.get('temperature', 0.7),
            )

            end_time = time.time()
            latency = end_time - start_time

            return GenerationResult(
                output=response.choices[0].message.content,
                latency=latency,
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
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

    def get_metrics(self) -> Dict[str, Any]:
        """獲取系統指標"""
        try:
            import torch

            return {
                'gpu_memory_allocated': torch.cuda.memory_allocated() / 1024**3,  # GB
                'gpu_memory_reserved': torch.cuda.memory_reserved() / 1024**3,  # GB
                'gpu_memory_free': (torch.cuda.get_device_properties(0).total_memory -
                                   torch.cuda.memory_allocated()) / 1024**3,  # GB
            }
        except Exception:
            return {'error': 'GPU metrics not available'}

    def cleanup(self) -> None:
        """清理資源"""
        if self.server_process:
            print("停止 vLLM 伺服器...")
            self.server_process.terminate()
            self.server_process.wait()
        self._initialized = False

    def _is_server_running(self) -> bool:
        """檢查 vLLM 伺服器是否已運行"""
        try:
            import requests
            response = requests.get(f"http://{self.host}:{self.port}/health", timeout=2)
            return response.status_code == 200
        except:
            return False

    def _start_vllm_server(self) -> None:
        """啟動 vLLM 伺服器"""
        # TODO: 實際啟動 vLLM 伺服器
        # 這裡先使用 subprocess，之後可以改為更好管理的方式
        pass
