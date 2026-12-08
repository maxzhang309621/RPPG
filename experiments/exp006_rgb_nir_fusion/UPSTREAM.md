# 上游

官方仓库：[Stanwang218/RGB-NIR-rPPG](https://github.com/Stanwang218/RGB-NIR-rPPG)

WACV 2026 正文写实现和训练配置放在 GitHub，PDF 里的链接没有展开成文字。第二作者 Ziyuan Wang 的提交署名是 Wang Ziyuan，个人主页把这篇 WACV 2026 列为自己的论文，仓库训练入口 `test_double.py` 用的就是双解码器 `double_disentangle_cross`。

- commit：`b78c8596bf50cf8a99c9b28a128d4582f14a0dc9`
- 时间：2025-09-17 16:20:31（北京时间）
- 说明：Update README.md
- 协议：仓库没有 LICENSE 文件

`official/` 是该提交去掉 `.git` 后的源码。

## 数据

论文只在 MR-NIRP Car 上训练。本机 `E:\datasets` 没有 MR-NIRP，也没有 PhysDrive。不训练、不报心率。

## 相对上游

网络文件没有改。`test_double.py` 从当前目录导入 `mrnirp_dataset`，文件实际在 `utils/dataset/mrnirp_dataset.py`，而且要先有切好的 STMap。冒烟不走这个入口，直接构造 `test_double.py` 里的 `double_disentangle_cross(video_length=224)`，输入是随机的 6 通道图，对应 CPG 一类 STMap 的通道数，不是驾驶视频。

## 前向

`C:\Users\max\.conda\envs\gs310\python.exe experiments/exp006_rgb_nir_fusion/forward_smoke.py`

RTX 4060 Laptop，CUDA。随机 6 通道图 `[1,6,224,224]`，`video_length=224`，未加载权重。

- 三个头输出各 `[1,1]`（未训练，不是心率）
- ecg `[1,224]`
- recon_rgb `[1,6,224,224]`
- recon_nir `[1,3,224,224]`

数值有限，打印 `forward_ok`。没有读 MR-NIRP，没有训练，没有心率。
