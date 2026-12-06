# 两条因果卷积的峰时延

前额一条因果卷积（核长 7、膨胀 2），脸颊另一条。参数不共享，两条波形不做平均。
每个区域切成多块位置，位置轨迹在延迟曲线处停下，不接一致性损失。
背景块只否决带内同样强的周期，不写进峰时刻。

损失是延迟分布的交叉熵，中心是该片段接触式峰门里的前额减脸颊，不是 0。
不用时延换算心率，也不学亮度、绿通道、POS、CHROM 的混合权重。

解释器：`C:\Users\max\.conda\envs\gs310\python.exe`。

```text
python experiments/exp009_delay_net/run.py
```

数据用 `E:\datasets\PURE` 和 `E:\datasets\ubfc_h5`。MMPD 的 mat 不在这两处时，抽帧和推理都停住，不补结果。
验证段按场景留出，只写在 `outputs/val_cache`，训练只读 `outputs/train_cache`。
