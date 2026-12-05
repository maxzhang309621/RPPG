# exp003：前额相对脸颊的峰到达时间差

户外步行、手机自拍。步伐或树影的周期落进心率带时，留下前额相对脸颊的脉搏峰到达时间差，对照接触式峰时刻。时间差不是心率，也不拿来消掉。

三条规则：前额和脸颊都有这个峰；背景谱没有同一个峰；两区到达差稳住。背景里也有的峰丢掉。不计算两区功率谱距离。

绿通道组合（POS，以及一个共享的绿通道权重拟合）和原始亮度各报一个差。两个数都保留。两者接近、并且各自的峰都能对上接触式峰时刻时，这条差标成留下。

手机转 90 度是采集开关，不是图像旋转。成对片段要带 `rotation_deg` 0 和 90，或文件名以 `_rot90` 结尾。没有这种片段就记 `not_collected`。

拟合入口只最大化两区波形和接触式的相关，外加绿通道权重保持最大。损失里没有时间差，也没有谱距离。权重是同一组逐时刻系数，FIR 也是两区共用，避免把到达差训没。

```text
python experiments/exp003_region_arrival/train.py
```

可用数据是带画面和接触式波形的 `.h5`（`imgs` + `bvp`）或 `.npz`（`frames` + `bvp`）。只有关键点、没有像素的缓存不会拿来出时间差。

本机调试档可以指向原始目录，每人最多两名受试者，每段只读 `--max-seconds` 秒。PURE 和 UBFC 按室内调试档读，不写成户外树影。MMPD 若选出 Walking，单独作为步行档；这次默认只用 LED-low，不把自然光和步行的交叉当成户外实验。没有文件名或字段标成 0 度和 90 度的成对视频时，转 90 度仍是 `not_collected`。

```text
python experiments/exp003_region_arrival/train.py --skip-self-check --pure-root F:\datasets\PURE --ubfc-root F:\datasets\ubfc_h5 --mmpd-root F:\datasets\MMPDMamba\data\MMPD --max-subjects 2 --max-seconds 15
```

`--face-model` 指向 YuNet 的 onnx 时，用五个脸点摆已有的前额、脸颊和脸框外背景。没有模型就用固定比例。画面不写入仓库。
