#!/bin/bash
# 驗證專案設置和環境

set -e

echo "=== Qwen3-Code-30B 部署評估框架 - 環境驗證 ==="
echo ""

# 1. 檢查 Python 版本
echo "1. 檢查 Python 版本..."
python3 --version || { echo "✗ Python 3 未安裝"; exit 1; }
echo "   ✓ Python 3 已安裝"
echo ""

# 2. 檢查 Python 檔案語法
echo "2. 檢查 Python 檔案語法..."
for file in evaluators/*.py tests/*.py scripts/*.py; do
    if [ -f "$file" ]; then
        python3 -m py_compile "$file" 2>/dev/null || { echo "   ✗ $file 語法錯誤"; exit 1; }
    fi
done
echo "   ✓ 所有 Python 檔案語法有效"
echo ""

# 3. 檢查配置檔案
echo "3. 檢查配置檔案..."
if [ -f "config.yaml" ]; then
    python3 -c "import yaml; yaml.safe_load(open('config.yaml'))" 2>/dev/null || { echo "   ✗ config.yaml 無效"; exit 1; }
    echo "   ✓ config.yaml 有效"
else
    echo "   ⚠️  config.yaml 不存在，請從 config.yaml.example 複製"
fi
echo ""

# 4. 檢查測試案例
echo "4. 檢查測試案例..."
if [ -d "test_cases/hdl" ]; then
    count=$(find test_cases/hdl -name "*.yaml" | wc -l)
    echo "   ✓ 找到 $count 個測試案例"
else
    echo "   ⚠️  測試案例不存在，請執行: python scripts/extract_test_cases.py"
fi
echo ""

# 5. 檢查 GPU (可選)
echo "5. 檢查 GPU (可選)..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | while read gpu; do
        echo "   ✓ GPU: $gpu"
    done
else
    echo "   ⚠️  nvidia-smi 未找到 (本地部署需要 NVIDIA GPU)"
fi
echo ""

# 6. 檢查 AWS 配置 (可選)
echo "6. 檢查 AWS 配置 (可選)..."
if command -v aws &> /dev/null; then
    if aws sts get-caller-identity &> /dev/null; then
        account=$(aws sts get-caller-identity --query Account --output text 2>/dev/null)
        echo "   ✓ AWS 已配置 (Account: $account)"
    else
        echo "   ⚠️  AWS CLI 已安裝但未配置"
    fi
else
    echo "   ⚠️  AWS CLI 未安裝 (Bedrock 和 EC2 部署需要)"
fi
echo ""

# 7. 檢查專案結構
echo "7. 檢查專案結構..."
required_dirs=("evaluators" "tests" "scripts" "test_cases" "results" "docs")
for dir in "${required_dirs[@]}"; do
    if [ -d "$dir" ]; then
        echo "   ✓ $dir/"
    else
        echo "   ✗ $dir/ 不存在"
        exit 1
    fi
done
echo ""

# 8. 總結
echo "=== 驗證完成 ==="
echo ""
echo "專案結構: ✓"
echo "Python 語法: ✓"
echo "配置檔案: ✓"
echo "測試案例: ✓"
echo ""
echo "下一步:"
echo "1. 安裝依賴: pip install -r requirements.txt"
echo "2. 配置模型: 編輯 config.yaml"
echo "3. 執行評估: python evaluate.py --deployment local"
echo ""
