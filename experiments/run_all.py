# %%
"""
一键全量实验总控 (PyCharm 直接 Run 本文件即依次执行全部正式实验):

  1. 保真度基准正式网格   run_baselines.py (无参数: 14 方法 x 10 数据集 x MCAR/MAR/MNAR
                             x 缺失率 0.1-0.5 x 种子 0-4, 共 10500 行)
  2. 下游预测效用         run_downstream.py (无参数: 13 个填补方法 + Oracle, 同上全因子网格, 共 10500 行)
  3. MICL v3.1 消融       run_ablation.py (无参数: 9 配置 x 同上全因子网格, 共 6750 次运行, 与 v31_full 配对)

注意: 全因子网格总量很大 (三项合计约 27750 次运行), 实际耗时以各数据集规模与深度方法 epoch 为准,
可中途停止并重复 Run 续跑, 也可先用各子脚本的 --datasets/--seeds/--ratios 参数分批执行。

每一步均逐条追加落盘并断点续跑: 中途中断 (如 PyCharm 点停止) 后再次 Run 本文件,
已完成 (status == ok) 的组合自动跳过、只补剩余部分。注意不要同时启动两个副本。

仓库根目录手工执行等价:
    uv run python experiments/run_all.py              # 执行全部三步
    uv run python experiments/run_all.py --dry-run    # 只打印每步命令、什么都不跑
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

# %%
ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = ROOT / "experiments"

# (步骤名, 脚本相对路径, 附加参数)
STEPS = [
    ("1/3 保真度基准 (14 方法 x 3 机制 x 5 缺失率 x 5 种子)",
     "run_baselines.py", []),
    ("2/3 下游预测效用 (同上全因子网格)",
     "run_downstream.py", []),
    ("3/3 MICL v3.1 消融 (9 配置 x 同上全因子网格)",
     "run_ablation.py", []),
]


# %%
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="一键执行全部正式实验 (保真度/下游/消融, 均为 3 机制 x 5 缺失率 x 5 种子全因子网格)")
    p.add_argument("--dry-run", action="store_true",
                   help="只打印每一步将执行的命令, 不实际运行")
    return p.parse_args()


# %%
def main() -> None:
    args = parse_args()
    print("=" * 88)
    print("全部正式实验依次执行 (每步断点续跑, 中断后重复 Run 即可补齐剩余组合)")
    print("=" * 88)
    for label, script, extra in STEPS:
        cmd = [sys.executable, str(EXPERIMENTS / script), *extra]
        print(f"\n>>> {label}\n>>> {' '.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        t0 = time.time()
        subprocess.run(cmd, cwd=str(ROOT), check=True)
        print(f">>> 完成: {label} ({(time.time() - t0) / 3600:.2f} h)", flush=True)
    print("\n全部步骤执行完毕。结果: experiments/results/{baselines_raw,downstream_raw,ablation_raw}.csv")


# %%
if __name__ == "__main__":
    main()
