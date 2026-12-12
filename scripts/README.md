# 运行入口与历史记录

新增只读CPU入口`render_dense_bridge.py`核验已提交dense/prepare/VLM receipt和固定示例字节；不调用模型。预览与全量门禁、隐藏启动/恢复合同见[展示交接](../docs/dense_reporting_and_launch.md)。正式图仍等待55,000帧实际完成。

## 补全阶段的新入口

完整命令、资源与面试原理见 [completion_walkthrough.md](../docs/completion_walkthrough.md)。以下脚本均已落盘；实验是否完成、模型输出是否有效，以实际run的状态和指标分别判断。

| 脚本 | 实际作用 |
| --- | --- |
| `fetch_completion_parallel.py` | 固定官方资产、TLS验证、有界Range下载/复用、最终官方hash；不接受任意远程模型 |
| `setup_vlm.py` | 建立独立CUDA环境，完整wheel hash锁、保留安装失败；不修改CPU `.venv` |
| `prepare_coffee.py` | 实际完整解码55,000帧，保存250张稀疏RGB与PTS/hash |
| `run_coffee_vision.py` | `perception`真实Grounding/DINO/Depth；`tracking`真实双向分段SAM候选 |
| `run_geometry_completion.py` | 固定BOP校准/留出深度、GT框SAM评价、传感器/oracle-mask PCA/ICP |
| `run_coffee_vlm.py` | 本地Qwen-VL实际生成；保留非法JSON/截断，无自动修写 |
| `analyze_coffee.py` | 不再推理模型，核验输入并生成密度、时间导数、受控编辑评测、五维矩阵和复核拼图 |
| `run_signal_segmentation.py` | 全55,000行原生状态，以仅development拟合阈值生成夹爪变化和速度极值边界候选；没有语义GT |
| `record_completion.py` / `verify_completion_clone.py` | `cpu`、`cpu_resume`、`vlm_raw`、`analysis`、`signal`独立阶段；恢复仅做几何并保存旧失败及继承哈希；新代码克隆、显式复用环境/缓存，记录原始流/时间/退出码 |

输出目录必须尚不存在，来源逐帧结果限制在ignored `data/processed`。`vlm_raw`可在CPU的prepare完成后先执行，receipt只证明prepare，不伪称整个CPU运行完成。最终analysis必须等完整CPU/VLM完成且RGB哈希一致。

程序退出0代表该实验步骤执行完成，**不代表每条模型回答正确**；VLM格式失败计数仍可能大于0。程序错误/超时保留非零退出码及原始stderr。新正式编排用Windows Job Object约束自己启动的进程树，先挂起入Job再恢复；超时清理子孙进程。正常父进程退出却遗留子进程时记125，不能伪装完成。

## Day 2 历史入口

当前已实现固定来源下载、字段/时间质检、原创合成异常基准、HTML 汇总及运行留证。完整操作与原理见 [Day 2 教学](../docs/day2_walkthrough.md)。这些入口不运行 SAM、VLM、深度估计、6D 位姿或模型训练。

以下 PowerShell 命令在仓库根目录执行。来源读取与完整测试需要 PyArrow/PyAV；已核验环境的轮子版本和哈希见 [day2.lock.txt](../requirements/day2.lock.txt)，该锁定文件面向 **CPython 3.14 / Windows x86-64**，其他平台需另行验证。

## 1. 获取固定来源切片

```powershell
.\.venv\Scripts\python.exe scripts/fetch_dataset.py
```

默认按 [来源清单](../data/manifests/aloha_source.json) 获取 `lerobot/aloha_sim_insertion_human` 固定 revision `a7de9cf6a59d1ad641d4c8e17e4f586abfe70580` 的十个文件，保存到 `data/raw/aloha-v21`：四个说明/元数据文件、三个 Parquet、三个视频。来源是 **simulation**；实际视频解码不意味着数据来自真机。

- 可选参数：`--manifest`、`--output-dir`、`--ca-bundle`、`--timeout`、`--max-file-bytes`、`--max-seconds`。
- 默认单次网络超时 30 秒、单文件上限 8 MiB、总下载时间预算 300 秒；保持 TLS 证书和主机名校验。
- `--output-dir` 必须是本仓库 `data/raw` 下的子目录。已存在文件先验证，不能静默覆盖不匹配文件；失败的部分文件保留，需查明原因后处理。
- 标准输出为 JSON 下载/校验记录；成功后本地保留 `download.json`。退出码 **0** 为成功，捕获的下载/校验失败为 **1**，命令行参数错误为 **2**。

## 2. 运行质检与合成基准

```powershell
.\.venv\Scripts\python.exe scripts/run_pipeline.py --mode synthetic --output data/processed/my-synthetic-run
.\.venv\Scripts\python.exe scripts/run_pipeline.py --mode source --output data/processed/my-source-run
```

两条命令应分别执行，每次立即检查 `$LASTEXITCODE`。输出目录必须尚不存在；再次运行时换新名称，保留旧证据。

| 参数/模式 | 实际行为 |
| --- | --- |
| `--mode synthetic`（默认） | 仅使用版本化 [episodes.json](../data/samples/episodes.json)，拒绝 `--data-dir`；六个 parent 派生 78 个 case |
| `--mode source` | 默认读取 `data/raw/aloha-v21`；先核验固定文件，再解析表格并实际解码 RGB；可用 `--data-dir` 指定同一固定来源的本地目录 |
| `--config` | 默认 [day2.json](../configs/day2.json)，仅接受两个已定义的质检参数 |
| `--output` | 必需；source 的逐帧输出必须留在本仓库被忽略的 `data/processed` 内 |

每次输出 `episodes/`、`predictions.jsonl`、`summary.json` 和 `report.html`；synthetic 另有 `injection_manifest.jsonl`。汇总包含配置/输入哈希、数据来源、检查状态、告警与适用边界。标准输出为 JSON 汇总。退出码 **0** 表示流程完成，**2** 表示参数或处理失败；失败目录可能保留部分产物，不能仅凭文件存在判断完成。

source 没有独立异常真值，不报告真实异常召回率。synthetic 的弱时间扰动可以漏检，标签不随检测阈值改写。HTML 只是规则报告。

## 3. 运行测试并归档证据

单独检查：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py' -v
.\.venv\Scripts\python.exe scripts/check_scaffold.py
```

单元测试失败返回非零；骨架检查通过/失败分别返回 **0/1**。骨架检查只覆盖文件、模板、链接和忽略规则。

源码和配置提交后，从干净工作区记录完整流程：

```powershell
.\.venv\Scripts\python.exe scripts/record_run.py --mode both
```

`record_run.py` 支持 `--mode synthetic|source|both`（默认 both）、`--timeout`（每步骤默认 180 秒，可设 1–600）与显式 `--allow-dirty`。开发运行若允许未提交改动，会保留源码快照并标记 `working_tree_clean=false`；不能称为干净提交复现。

`both` 依次记录测试、synthetic、synthetic 独立重建、source、source 独立重建、骨架检查，共六步；下载不在此流程内。每步保存命令、stdout/stderr、退出码，并比较两次构建的全部产物哈希。来源逐帧产物留本地，公开目录保存汇总与原创 synthetic 证据。

记录器成功返回 **0**，步骤失败/重建不一致/源码运行中变化返回 **1**；未允许脏工作区或参数不合法返回 **2**。子进程超时在运行记录中标为 **124**，整次记录判为失败。

## 已有记录

[首轮 Day 2 开发记录](../reports/runs/20261206T120027371750+0800-day2/run.json) 的六步均退出 0；69 个测试通过，两个模式的独立重建文件哈希一致。该次是有源码快照的 **非干净开发运行**。这份记录不替代后续干净源码提交上的正式运行。

[正式干净运行与独立克隆](../docs/experiments/20261206T121040690143+0800-day2.md)已完成，保留全部命令、stdout/stderr 和哈希；开发记录仍单独存档。

## Day 3 分割候选与mask质检

安装模型环境和固定权重后执行：

```powershell
.venv/Scripts/python.exe scripts/run_segmentation.py --mode synthetic --output data/processed/my-day3-masks
.venv/Scripts/python.exe scripts/run_segmentation.py --mode source --output data/processed/my-day3-source
```

输出目录必须尚不存在。synthetic是独立原创mask规则基准，不调用SAM；source验证官方数据和模型后运行真实SAM2视频传播。source仅允许写本仓data/processed，逐帧mask/RGB叠加图及review-sheet留本地；stdout和report.html只含汇总。缺少数据/权重、非法配置/提示、输出对象或帧缺失均非零退出，不生成成功summary。

`--config`选择采样与规则配置，`--prompts`选择固定来源提示，`--data-dir`/`--model-dir`指定已校验本地路径。默认分别为configs/day3.json、configs/day3_source_prompts.json、data/raw/aloha-v21、checkpoints/sam2-tiny。

正式代码提交后运行 `.venv/Scripts/python.exe scripts/record_day3.py --mode both`。开发可加`--allow-dirty`保留源码快照。它执行全部测试、Day2两模式逐文件回归、新的合成基准和真实模型候选、骨架检查，保存实际命令/时刻/退出码/hash。`verify_day3_clone.py --code-commit <已推送A完整SHA> --reference-run <成功开发run.json> --output <新公开记录目录> --ca-bundle <可信CA>`从GitHub新克隆、建新环境、重新获取数据和模型，在干净状态调用record_day3.py完成正式测试/回归/两模式推理，再与开发产物比较字节；正式记录身份来自clone中的A，开发记录只作对照。报告原样复制回主仓并核验，来源逐帧仍在ignored目录。

## Day 4 来源扩展、复核和重评

[fetch_day4_dataset.py](fetch_day4_dataset.py) 在独立 ignored 目录获取连续前十集，旧三集入口不变。复用 setup_day3.py 与 day3.lock.txt 环境，未新增依赖。[run_review.py](run_review.py) 的 source/synthetic 模式生成候选和待填写模板；evaluate 模式校验填写后的 review/annotation，对已有 bundle 重新评价而不加载模型。具体参数、输入路径和人审步骤见 [Day4 教程](../docs/day4_walkthrough.md)。成功退出 0，处理失败非零；已有输出不覆盖。

[record_day4.py](record_day4.py) 记录全测试、Day2两模式、Day3合成回归、Day4两模式及骨架检查。--allow-dirty仅开发留档。代码A推送后用 verify_day4_clone.py --code-commit <A完整SHA> --reference-run <成功开发run.json> --output <新证据目录> --ca-bundle <可信CA> 建全新clone和环境、下载固定输入并正式执行；新输出逐字节对照开发产物，源码和输入前后校验。

## Day 5

- `fetch_depth_model.py`：官方 HTTPS 下载固定四文件，校验大小和 SHA256，保留失败与 partial 文件；可信 CA 可显式指定。
- `run_depth.py --mode synthetic|source --output <new-dir>`：原创手算几何或真实相对深度；source 必须提供 `--review-dir`，全部候选须与 Day4 正式哈希匹配。运行成功 0，处理错误 2；拒绝覆盖。
- `record_day5.py --mode both`：全测试、Day2 两模式、Day3 mask synthetic、Day4 两模式逐文件回归，再执行 Day5 两模式；默认要求干净代码，`--allow-dirty` 会保存源码快照。
- `verify_day5_clone.py --code-commit <40hex> --reference-run <development-run.json> --output <new-dir> --ca-bundle <trusted-ca>`：全新 GitHub clone、新 venv、新数据和两个新模型下载，再运行正式记录器；比较所有新产物哈希。
