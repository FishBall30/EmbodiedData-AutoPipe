# 已验证环境与依赖

## 补全阶段：CPU视觉与独立CUDA VLM

CPU保持 [day3.lock.txt](day3.lock.txt) 的完整环境。新completion wrapper显式使用float32/eager、4个intra-op线程和1个interop线程；旧Day3/5后端及历史单线程证据不变。

独立 `.venv-vlm` 使用 [vlm.lock.txt](vlm.lock.txt)，实际安装torch2.11.0+cu128、torchvision0.26.0+cpu、Transformers4.57.6、tokenizers0.22.2及锁内全部依赖。torchvision的CPU构建用于图像预处理，不能据此宣称其CUDA算子已验证。VLM模型使用CUDA BF16；模型实际运行成功与否另看推理日志。

当前机器可信CA路径为 `C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt`；下面历史命令中的mingw64路径是当时记录，若本机不存在，应明确传入当前可信CA，不能关闭TLS。

```powershell
python -m venv .venv
.venv/Scripts/python.exe scripts/setup_day3.py --ca-bundle 'C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt'
.venv/Scripts/python.exe scripts/setup_vlm.py --output reports/runs/my-vlm-environment
```

已有环境不要重复创建。GPU setup支持显式复用经大小/官方SHA核验的CUDA wheel；默认可按锁从官方源安装。失败环境恢复要提供真实失败receipt的`--resume-from`并写新日志目录；保留原失败。CUDA torch要求`setuptools<82`，此锁固定81.0.0，不能盲目沿用CPU环境的84.2.1。

本次正式completion新克隆复用已验证环境和逐文件核验的资产缓存，声明为fresh code/reused environment/cache；不得写成重新装环境或新下载。源码和wheel锁提供后续重建依据，但不能替代已经发生的实际运行记录。

## Day 3 模型环境

Day 3 在本仓独立 `.venv` 内安装 Windows x64 / Python 3.14 CPU 环境：PyTorch 2.14.1+cpu、torchvision 0.29.1+cpu、Transformers 4.57.6、NumPy 2.5.5、Pillow 13.0.0，并保留 PyArrow 26.0.1、PyAV 19.0.2。完整传递依赖和 wheel SHA-256 见 [day3.lock.txt](day3.lock.txt)。这是配套的 CPU torch/torchvision 版本，不沿用另一项目的 torch 版本推定二进制兼容。

```powershell
python -m venv .venv
.venv/Scripts/python.exe scripts/setup_day3.py --ca-bundle 'C:/Program Files/Git/mingw64/etc/ssl/certs/ca-bundle.crt'
.venv/Scripts/python.exe scripts/fetch_model.py --ca-bundle 'C:/Program Files/Git/mingw64/etc/ssl/certs/ca-bundle.crt'
```

普通复现使用已提交锁文件，不使用维护参数 `--resolve-lock`。setup 和模型下载均支持 `--output <新日志目录>`；默认日志在 reports/runs/day3-environment 与 day3-model-download。模型放在 ignored checkpoints/sam2-tiny，通过固定 Hugging Face revision、官方文件标识与实际 SHA-256 验证；仅加载本地 safetensors，不执行远端自定义代码。

本次运行官方 Transformers 的 SAM2 视频实现移植版，未安装原生 facebookresearch/sam2 CUDA 扩展。采用 CPU、float32、单线程、eager attention、固定种子；实际推理及跨目录重建结果以 Day 3 实验记录为准，不承诺跨平台逐位一致。机器虽有 GPU，本阶段不声明 GPU 吞吐或 CUDA 训练。

## Day 2 历史环境

Day 2 使用独立 `.venv`：**Windows x86-64、Python 3.14.6、PyArrow 26.0.1、PyAV 19.0.2**。PyArrow 读取 Parquet；PyAV 使用 CPU 实际解码视频及 PTS。本阶段没有安装或调用 PyTorch、GPU 模型、SAM、深度模型或 VLM；结构检查和原创合成逻辑使用 Python 标准库。

[day2.lock.txt](day2.lock.txt)固定两项包版本及已验证的 CPython 3.14 / Windows x86-64 wheel SHA-256。该锁文件不自动适用于其他 Python、操作系统或架构。

在新的 Windows 环境中，先确认 `python --version` 为对应版本，再于仓库根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple --only-binary=:all: --require-hashes -r requirements/day2.lock.txt
```

本机安装时显式追加了 `--cert "C:\Program Files\Git\mingw64\etc\ssl\certs\ca-bundle.crt"`，使用已安装的可信 CA bundle。数据下载脚本对应参数为 `--ca-bundle`；均保留证书链与主机名验证。其他机器按实际信任环境配置，不复制不存在的路径、不关闭 TLS 验证。

[环境安装记录](../reports/runs/day2-environment/run.json)含实际命令、起止时间与退出码。[首轮开发运行](../reports/runs/20261206T120027371750+0800-day2/run.json)记录 69 项测试通过、源字节未变及两条路径独立重建一致；该次工作区不干净，源码快照已归档，不能替代后续正式提交的验证。

Day 3 的模型环境见本页开头；不能从 Day 2 的 CPU 数据读取成功推定 GPU 或模型兼容。依赖、代码或平台改变后按影响复验，不承诺跨平台逐位一致。第三方声明见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

[全新克隆验证](../reports/runs/day2-clean-clone/verification.json)已实际重新创建 `.venv` 并按锁文件安装，69 项测试通过，全部流水线产物与[正式运行](../docs/experiments/20261206T121040690143+0800-day2.md)一致。

## Day 4 继续使用已验证环境

Day4 未新增第三方依赖，复用 [day3.lock.txt](day3.lock.txt) 和 setup_day3.py 的精确 Windows CPython3.14 CPU 环境。不要复制 RoleRec-LLM 的 torch 版本；本仓 SAM2 后端严格要求自己的配套 torch/torchvision。正式克隆仍新建 `.venv` 安装锁文件并执行真实模型，不用主仓环境充当独立安装。

## Day 5 复用环境

新增 Depth Anything V2 不增加依赖，复用 Day3 的 Windows CPython 3.14 CPU 精确 wheel 锁；同版本与同硬件逐字节重建的结论不得外推到不同平台/GPU。当前本机可信 CA 为 `C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt`，早期日志的 `mingw64` 路径属于当时环境；新机器显式传实际可信路径。
