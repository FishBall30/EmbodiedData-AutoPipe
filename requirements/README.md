# 已验证环境与依赖

Day 2 使用独立 `.venv`：**Windows x86-64、Python 3.14.6、PyArrow 26.0.1、PyAV 19.0.2**。PyArrow 读取 Parquet；PyAV 使用 CPU 实际解码视频及 PTS。本阶段没有安装或调用 PyTorch、GPU 模型、SAM、深度模型或 VLM；结构检查和原创合成逻辑使用 Python 标准库。

[day2.lock.txt](day2.lock.txt)固定两项包版本及已验证的 CPython 3.14 / Windows x86-64 wheel SHA-256。该锁文件不自动适用于其他 Python、操作系统或架构。

在新的 Windows 环境中，先确认 `python --version` 为对应版本，再于仓库根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple --only-binary=:all: --require-hashes -r requirements/day2.lock.txt
```

本机安装时显式追加了 `--cert "C:\Program Files\Git\mingw64\etc\ssl\certs\ca-bundle.crt"`，使用已安装的可信 CA bundle。数据下载脚本对应参数为 `--ca-bundle`；均保留证书链与主机名验证。其他机器按实际信任环境配置，不复制不存在的路径、不关闭 TLS 验证。

[环境安装记录](../reports/runs/day2-environment/run.json)含实际命令、起止时间与退出码。[首轮开发运行](../reports/runs/20261206T120027371750+0800-day2/run.json)记录 69 项测试通过、源字节未变及两条路径独立重建一致；该次工作区不干净，源码快照已归档，不能替代后续正式提交的验证。

后续接入模型时再建立适用的模型环境、固定权重 revision 和框架/驱动版本，并执行实际验证；不能从这次 CPU 数据读取成功推定 GPU 或模型兼容。依赖、代码或平台改变后按影响复验，不承诺跨平台逐位一致。第三方声明见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

[全新克隆验证](../reports/runs/day2-clean-clone/verification.json)已实际重新创建 `.venv` 并按锁文件安装，69 项测试通过，全部流水线产物与[正式运行](../docs/experiments/20261206T121040690143+0800-day2.md)一致。
