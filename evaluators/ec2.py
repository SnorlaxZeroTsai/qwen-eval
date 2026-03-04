"""
AWS EC2 評估器
"""

import time
from typing import Dict, Any
import boto3
from openai import OpenAI
from .base import BaseEvaluator, GenerationResult
from .metrics import CostMetrics

class EC2Evaluator(BaseEvaluator):
    """AWS EC2 部署評估器"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.ec2_config = config.get('deployment', {}).get('ec2', {})
        self.region = self.ec2_config.get('region', 'us-east-1')
        self.instance_type = self.ec2_config.get('instance_type', 'p4d.24xlarge')
        self.ami_id = self.ec2_config.get('ami_id')

        # EC2 client
        self.ec2_client = boto3.client('ec2', region_name=self.region)

        # vLLM 配置（與本地相同）
        self.vllm_port = 8000
        self.client = None
        self.instance_id = None

        # 成本追蹤
        hourly_rate = self._get_instance_pricing()
        self.cost_metrics = CostMetrics(
            deployment_type='ec2',
            ec2_hourly_rate=hourly_rate,
        )

    def load_model(self) -> None:
        """啟動 EC2 執行個體並載入模型"""
        # 1. 檢查是否有運行中的執行個體
        self.instance_id = self._get_or_create_instance()

        # 2. 等待執行個體準備就緒
        self._wait_for_instance_ready()

        # 3. 等待 vLLM 服務啟動
        self._wait_for_vllm_ready()

        # 4. 初始化 client
        public_ip = self._get_instance_public_ip()
        self.client = OpenAI(
            base_url=f"http://{public_ip}:{self.vllm_port}/v1",
            api_key="dummy"
        )

        self.cost_metrics.start_time = time.time()
        self._initialized = True
        print(f"✓ EC2 評估器初始化完成 (執行個體: {self.instance_id})")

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

            # 更新運行時間
            hours = (end_time - self.cost_metrics.start_time.timestamp()) / 3600
            self.cost_metrics.ec2_hours = hours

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
        """獲取評估指標"""
        cost_info = self.cost_metrics.get_total_cost()

        return {
            'instance_id': self.instance_id,
            'instance_type': self.instance_type,
            'running_hours': self.cost_metrics.ec2_hours,
            'total_cost': cost_info.get('total', 0),
        }

    def cleanup(self) -> None:
        """清理資源"""
        if self.instance_id:
            print(f"終止 EC2 執行個體: {self.instance_id}")
            self.ec2_client.terminate_instances(InstanceIds=[self.instance_id])
        self._initialized = False

    def _get_instance_pricing(self) -> float:
        """取得執行個體定價（簡化版）"""
        pricing = {
            'p4d.24xlarge': 32.77,
            'p5.48xlarge': 98.68,
        }
        return pricing.get(self.instance_type, 32.77)

    def _get_or_create_instance(self) -> str:
        """取得或創建執行個體"""
        # TODO: 實現執行個體管理邏輯
        # 這裡先返回一個假 ID
        return "i-xxxxxxxx"

    def _wait_for_instance_ready(self) -> None:
        """等待執行個體準備就緒"""
        pass

    def _wait_for_vllm_ready(self) -> None:
        """等待 vLLM 服務準備就緒"""
        pass

    def _get_instance_public_ip(self) -> str:
        """取得執行個體的公開 IP"""
        return "0.0.0.0"  # TODO: 實際取得 IP
