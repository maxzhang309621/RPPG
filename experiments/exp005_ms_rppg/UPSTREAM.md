# 上游

官方仓库：[ziiho08/MS-rPPG](https://github.com/ziiho08/MS-rPPG)

论文 arXiv:2606.21115 写代码在这个地址。账号 ziiho08 与作者 Jiho Choi 的提交署名一致。

- commit：`a900e49230a2dd813e839b0189869e1e0864b5bb`
- 时间：2026-11-24 13:20:24（北京时间，提交记录为 2026-11-24 00:20:24 -0500）
- 说明：Add files via upload
- 协议：Responsible AI Source Code Porting License，见 `official/LICENSE`

`official/` 是该提交的源码。没有纳入 `pretrained_models/` 里的两个检查点（各约 10 MB，`MRNIRP_MSMamba.pth`、`PhysDrive_MSMamba.pth`），也没有 `tools/output_signal_viz/sample_output.pickle`。仓库根 `.gitignore` 忽略 `*.pth`。随机初始化即可做前向，不读取检查点。

## 数据

推理配置指向 MR-NIRP、PhysDrive、MS-Drive。本机 `E:\datasets` 只有 `MMPDMamba`、`PURE`、`ubfc_h5`。这三份驾驶数据都不在。不训练、不报心率。

## 相对上游

网络文件没有改。`requirements.txt` 固定 `mamba-ssm==2.2.2`、`causal-conv1d==1.0.0`、`timm==1.0.11`。`MsMamba.py` 直接 `from mamba_ssm.modules.mamba_simple import Mamba`。`timm==1.0.11` 已装进 `gs310`。Mamba 的 CUDA 扩展没有装上，也没有改成别的扫描实现。

## 前向

没有跑通。

`mamba-ssm==2.2.2` 的安装依赖包含 `triton`，pip 在 Windows 上没有任何版本。改用 `--no-deps --no-build-isolation` 从源码编 `causal-conv1d==1.0.0` 和 `mamba-ssm==2.2.2` 时，setup 去 GitHub Releases 猜过预编译包名（`causal_conv1d-1.0.0+cu122torch2.9cxx11abiTRUE-cp310-cp310-win_amd64.whl` 和对应的 `mamba_ssm`），两个都没有。接着本地编译，报 `Microsoft Visual C++ 14.0 or greater is required`。这台机器没有 `cl.exe`，也没有 Visual Studio。Dao-AILab/causal-conv1d 和 state-spaces/mamba 的 Releases 里没有 `win_amd64` 包。

因此 `forward_smoke.py` 在导入 `MsMamba` 时停住，CUDA 前向没有执行。没有读驾驶数据，没有训练，没有心率。
