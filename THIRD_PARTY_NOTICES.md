# 第三方来源与许可

## Day 5 深度模型

使用 [Depth Anything V2 Small 的固定模型卡](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/blob/5426e4f0f36572d16453bbda7a8389317b1bef99/README.md)，revision `5426e4f0f36572d16453bbda7a8389317b1bef99`，模型卡声明 Apache-2.0。固定四个文件的大小、官方 Git blob/LFS 身份与实际 SHA256 见 [depth_model.json](data/manifests/depth_model.json)。模型权重和来源逐帧派生数组留在本地；公开来源、配置、哈希和聚合日志。沿用已锁定的 Transformers/PyTorch 环境，不把模型卡中的基准指标当作本项目实测。

本仓库的 MIT 许可适用于本仓库有权许可的原创代码与文档，不改变第三方数据、软件、编解码库、模型或输出的许可。

## Day 2 实际使用的资源

| 资源 | 官方来源与固定版本 | 声明来源 | 本项目用途及公开方式 |
| --- | --- | --- | --- |
| ALOHA insertion human 仿真数据 | [LeRobot 固定数据卡](https://huggingface.co/datasets/lerobot/aloha_sim_insertion_human/blob/a7de9cf6a59d1ad641d4c8e17e4f586abfe70580/README.md)，revision `a7de9cf6a59d1ad641d4c8e17e4f586abfe70580` | 固定数据卡声明 `license: mit`；保留原来源与引用信息 | 下载前 3 个完整 episode，用于字段/时间审计；不提交源 Parquet、MP4、视频帧或逐帧向量，只公开必要摘要、获取方法与哈希 |
| PyArrow | [PyPI 26.0.1](https://pypi.org/project/pyarrow/26.0.1/) | 安装包 METADATA：`Apache-2.0`，随包 `LICENSE.txt` / `NOTICE.txt` | 本地读取 Parquet；仓库保存版本和 wheel 哈希，不分发 wheel |
| PyAV | [PyPI 19.0.2](https://pypi.org/project/av/19.0.2/) | 安装包 METADATA：`BSD-3-Clause`，随包 `LICENSE.txt` 与作者声明 | 本地 CPU 视频解码；编解码库自身声明仍适用，仓库不分发 wheel 或 DLL |

数据卡中的结构示例仍写 v2.0，实际固定 revision 的 `meta/info.json` 写 v2.1；运行按经校验的实际文件解释。数据集中的 `sim` 表示仿真，不能写成真机采集。完整文件清单与官方预期标识见 [aloha_source.json](data/manifests/aloha_source.json)。

实际[数据获取记录](reports/runs/day2-source-download/run.json)和[环境安装记录](reports/runs/day2-environment/run.json)已保存。原始输入留在被忽略的目录，源逐帧输出也不纳入公开仓库；公开原创合成 parent/注入 case 不复制第三方源轨迹，不能被宣传为真实机器人样本。

## 后续资源

Day 2 尚未下载模型权重。Day 3 实际引入的 SAM2 见下文；Grounding DINO、Depth Anything、VLM、FoundationPose 等仍为后续候选。后续引入时分别记录官方来源、固定版本、代码/权重/数据的具体条款、用途和允许公开的范围；本项目 MIT 许可不替代这些条件。

## Day 3 模型与实现来源

模型为[官方 facebook/sam2.1-hiera-tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5)，固定revision `de431c4043854a71d8101e17995dfe596bf101a5`，模型卡声明Apache-2.0。实际五文件及官方标识/本地SHA-256见 [模型清单](data/manifests/sam2_model.json)。权重保留本地，通过官方下载脚本重建，不提交Git。

推理使用Transformers 4.57.6 的官方Sam2Video移植实现，原始算法来源[Meta SAM 2](https://github.com/facebookresearch/sam2)。本仓没有重新实现基础视觉网络或训练这些权重；自行实现来源适配、mask契约、质检、受控测试与证据链。完整Python依赖及wheel哈希见 [day3.lock.txt](requirements/day3.lock.txt)，各包许可随安装包提供。

## Day 4 使用范围

继续使用上述固定 ALOHA 数据和 SAM2 模型，数据扩为同一任务连续前十集；仍仅公开必要元数据/提示/哈希与汇总，不提交原视频、来源像素mask或审核文件。没有引入新模型或第三方运行依赖；独立原创评价算例与来源数据分开。
