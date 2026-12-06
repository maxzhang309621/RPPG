# 时延照报，心率另读谱峰

前额一条因果卷积，脸颊另一条。损失仍是延迟分布的交叉熵，中心是该片段窗内时延，不是 0。
不学亮度、绿通道、POS、CHROM 的四个混合权重，也不借 PhysFormer。

心率不读这组卷积，也不接收时延的毫秒数。各位置原始 RGB 先做差分，再取带内协方差的主方向，
读 0.7–2.6 Hz 里最突出的谱峰。谱是平的就空着，不写成 0。
对照是接触式峰间隔。验证段只在 `outputs/val_cache`，训练只读 `outputs/train_cache`。

解释器：`C:\Users\max\.conda\envs\gs310\python.exe`。

```text
python experiments/exp010_delay_hr/run.py
```

数据用 `E:\datasets\PURE` 和 `E:\datasets\ubfc_h5`。MMPD 的 mat 不在时，抽帧、训练和推理都停住，不补结果。
