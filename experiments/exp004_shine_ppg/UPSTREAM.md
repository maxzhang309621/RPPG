# 上游

官方仓库：[Edmond-Yang/SHINE-PPG](https://github.com/Edmond-Yang/SHINE-PPG)

论文在摘要里给出的地址就是这个仓库。作者是 Shih-Yu Yang（GitHub 账号 Edmond-Yang）。

- commit：`fa9e09b7a4c979699c0bc6add6784c27ebe71992`
- 时间：2026-06-22 16:51:20（北京时间）
- 说明：change description about model in README
- 协议：仓库没有 LICENSE 文件

目录 `shine/` 是该提交的全部源码：`__init__.py`、`module.py`、`component.py`、`loss.py`、`adain.py`、`template.py`、`params.yaml`、`README.md`。

## 数据

驾驶协议用的是 MR-NIRP Car。本机 `E:\datasets` 只有 `MMPDMamba`、`PURE`、`ubfc_h5`，仓库已有的也是 PURE / UBFC 的 h5。没有 MR-NIRP，也没有 PhysDrive。按约定不训练、不报心率。

## 相对上游

网络文件没有改。

发布的 `template.py` 在导入时需要 `utils.path`、`utils.metrics` 和 `thop`，这三个都不在该仓库里，所以官方 `Model` 类不能直接导入。`forward_smoke.py` 只在进程里放了三个空桩，让 `Model` 和 `Model.inference` 能建起来。桩没有被推理调用。

`params.yaml` 的空间尺寸是 64。`ModelParams.length` 默认 320。冒烟用这一对尺寸。

## 前向

`C:\Users\max\.conda\envs\gs310\python.exe experiments/exp004_shine_ppg/forward_smoke.py`

RTX 4060 Laptop，CUDA。随机张量 `[1,3,320,64,64]`。

- illumination `[1,3,320,64,64]`
- specular `[1,3,320,64,64]`
- `Model.inference` 的 rPPG 波形 `[1,320]`

数值有限，打印 `forward_ok`。没有读数据，没有训练，没有心率。
