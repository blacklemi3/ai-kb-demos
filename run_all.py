"""
run_all.py
一键依次运行全部 12 个数值验证脚本，验证环境与输出完整性。
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEMO_DIR = ROOT / "demos"


def main():
    scripts = sorted(DEMO_DIR.glob("*.py"))
    passed = 0
    for s in scripts:
        print(f"\n{'#' * 70}\n# 运行: {s.name}\n{'#' * 70}")
        res = subprocess.run([sys.executable, str(s)], cwd=str(ROOT))
        if res.returncode == 0:
            passed += 1
        else:
            print(f"[FAIL] {s.name} 返回码 {res.returncode}")
            sys.exit(res.returncode)
    print(f"\n全部 {passed}/{len(scripts)} 个数值验证脚本运行通过！")


if __name__ == "__main__":
    main()
