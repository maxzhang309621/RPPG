# 上游

官方仓库：[WJULYW/RPM-Distill](https://github.com/WJULYW/RPM-Distill)

- commit：`43e5c705ae8e3c06c755e87be55a6ff6bc71af6b`
- 时间：2026-08-30 10:32:51（北京时间）
- 说明：Update README.md
- 协议：Apache-2.0，见同目录 `LICENSE`
- 未纳入：`model.png`（4,571,778 字节的结构图，前向不需要）
- 权重：仓库树和 GitHub Releases 里都没有检查点。README 要求自行训练或另行取得冻结的 `RF_conv_decoder`，没有给出下载地址。学生默认从随机初始化训练。

目录保持官方布局：`main.py`、`data/`、`models/`、`losses/`、`utils/`。`forward_smoke.py` 是本仓库加的随机张量前向，不读数据、不训练、不估计心率。

相对上游只改了一处：`models/rgb/FactorizePhys.py` 里心率头原来先 `squeeze()` 再对最后两维求平均。论文和该文件自带示例都用 72×72，此时头的输出是 `[B,1,1,1,1]`，`squeeze()` 会把空间维去掉，随后 `mean(dim=(-2,-1))` 抛 `IndexError`。现改为先对空间维求平均，再收成 `[B,1]`。波形支路没有改。

论文实现细节（arXiv:2606.28089）：采样率 30 Hz，心频带 45–180 bpm，片段长度 T=256，脸裁剪后 72×72。学生是 FactorizePhys，教师是 RF 卷积解码器，只在训练时使用。推理只走 RGB 学生。
