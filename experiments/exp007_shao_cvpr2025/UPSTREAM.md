# 停止：没有公开的模型代码

论文：Hang Shao、Lei Luo、Jianjun Qian、Mengkai Yan、Shuo Chen、Jian Yang。*Remote Photoplethysmography in Real-World and Extreme Lighting Scenarios*。CVPR 2025。arXiv:2503.11465。

没有把网络写进这个分支。

查过的位置：

- CVPR 2025 开放获取页的相关材料只有 pdf、补充材料和 arXiv，没有代码链接。
- 正文脚注只有两处代码：人脸关键点用的 [Sachiel0916/repss-track1-top3](https://github.com/Sachiel0916/repss-track1-top3)，评测用的 [phuselab/pyVHR](https://github.com/phuselab/pyVHR)。这两处都不是他们的视频 Transformer。
- [seven0813/Awesome-rPPG](https://github.com/seven0813/Awesome-rPPG)（页内标注更新到 2026-08-01）把这篇的 Code 列成 `-`。
- Papers with Code 条目没有挂 GitHub 仓库。

驾驶数据是 MR-NIRP-DRV。本机 `E:\datasets` 没有这份数据。即便以后放出代码，现在也不能训练或报心率。
