"""exp010：时延仍由两条因果卷积读，心率另从位置差分的谱峰读。

用 gs310：

```text
C:\\Users\\max\\.conda\\envs\\gs310\\python.exe experiments/exp010_delay_hr/run.py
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
    if command in ("extract", "all"):
        from data import extract_split, mmpd_stop_reason

        print(mmpd_stop_reason() or "MMPD mat 在盘上", flush=True)
        extract_split("train")
        extract_split("val")
    if command in ("train", "all"):
        from train import train

        train()
    if command in ("gap", "all"):
        from heart import write_train_gap

        write_train_gap()
    if command in ("infer", "all"):
        from infer import infer

        infer()


if __name__ == "__main__":
    main()
