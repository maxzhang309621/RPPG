"""exp011：时延分布加权前额和脸颊，融合波形上读峰间隔。

缓存已经在 outputs/train_cache 和 outputs/val_cache 时不要重抽。

```text
C:\\Users\\max\\.conda\\envs\\gs310\\python.exe experiments/exp011_delay_fusion/run.py
```
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else "all"
    if command in ("check", "all"):
        import test_delay

        test_delay.main()
    if command == "extract":
        from data import extract_split, mmpd_stop_reason

        print(mmpd_stop_reason() or "MMPD mat 在盘上", flush=True)
        extract_split("train")
        extract_split("val")
    if command in ("train", "all"):
        from train import train

        train()
    if command in ("infer", "all"):
        from infer import infer

        infer()


if __name__ == "__main__":
    main()
