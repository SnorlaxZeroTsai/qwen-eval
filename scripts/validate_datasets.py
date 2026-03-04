#!/usr/bin/env python3
"""
驗證測試案例
"""

import sys
import yaml
from pathlib import Path

def validate_test_cases():
    """驗證測試案例"""
    test_case_path = Path("test_cases/hdl")

    if not test_case_path.exists():
        print("✗ 測試案例目錄不存在")
        return False

    all_valid = True

    for category_dir in test_case_path.iterdir():
        if not category_dir.is_dir():
            continue

        print(f"\n檢查 {category_dir.name}:")

        yaml_files = list(category_dir.glob("*.yaml"))
        if not yaml_files:
            print(f"  ✗ 沒有找到 YAML 檔案")
            all_valid = False
            continue

        for yaml_file in yaml_files:
            try:
                with open(yaml_file) as f:
                    case = yaml.safe_load(f)

                # 驗證必需欄位
                required_fields = ['id', 'category', 'task']
                missing = [f for f in required_fields if f not in case]

                if missing:
                    print(f"  ✗ {yaml_file.name}: 缺少欄位 {missing}")
                    all_valid = False
                else:
                    print(f"  ✓ {yaml_file.name}")

            except Exception as e:
                print(f"  ✗ {yaml_file.name}: {e}")
                all_valid = False

    return all_valid

if __name__ == "__main__":
    print("=== 驗證測試案例 ===\n")

    if validate_test_cases():
        print("\n✓ 所有測試案例驗證通過")
        sys.exit(0)
    else:
        print("\n✗ 部分測試案例驗證失敗")
        sys.exit(1)
