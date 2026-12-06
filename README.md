# EmbodiedData-AutoPipe

机器人操作数据的可追溯质检学习项目。**当前完成 Day 2 数据与时间轴基础闭环，实际工作日期为 2026-12-06。** Day 2 是冲刺阶段，不是回填的日历日期。

已实现固定来源核验、Parquet/RGB 读取、字段与时序规则、原创合成异常基准、JSON/HTML 报告和运行证据归档。分割追踪、VLM、深度推理、几何与 6D 位姿仍是后续模块。

## 已实现与证据范围

| 内容 | 当前实现 | 结论边界 |
| --- | --- | --- |
| 固定来源 | LeRobot ALOHA 仿真插入任务，固定 v2.1 revision，前三个完整 episode | 3 集共 1,500 帧，只作流程验证，不是真机采集 |
| 读取与审计 | 10 个源文件校验；PyArrow 读取；PyAV 实际解码 RGB 与 PTS | 不按 FPS 编造视频时间轴；保留原始输入 |
| 字段与时间 | 时间戳、帧 ID、state/action 形状和有限值、RGB 缺失与时间对齐 | 无告警仅表示启用规则未发现问题，不证明任务成功 |
| 合成评测 | 6 个原创 parent × 13 个 case = 78；各 split 26 个 | 受控注入标签独立于检测器；不是来源数据真实异常标签 |
| 报告 | 逐例告警、注入清单、混淆计数、覆盖与未知项、HTML | 材质/光照/遮挡未知；几何和 mask 为不可评估 |
| 测试与复现 | 69 项单元/集成测试；两种模式各独立重建并比较文件哈希 | 运行状态及数量见真实日志，模型效果未评估 |

正式干净运行与全新克隆复现均已完成：69 项测试通过，synthetic 82 文件和 source 6 文件的 SHA-256 全部一致。合成测试集任意告警 TP=20、FP=0、FN=2、TN=4，Precision=100%、Recall=90.91%；两个 FN 为预先设计的弱时间扰动。来源三集没有触发已启用规则，但无独立真实异常标签，因此不报告真实召回率。

- [正式实验与分母、限制](docs/experiments/20261206T121040690143+0800-day2.md)，源码 A：`240556a4d8bd648ddb24a8ed90ea3219d8df7cd8`。
- [干净运行记录](reports/runs/20261206T121040690143+0800-day2/run.json)和[全新克隆验证](reports/runs/day2-clean-clone/verification.json)。
- [来源汇总](reports/runs/20261206T121040690143+0800-day2/source.summary.json)、[合成汇总](reports/runs/20261206T121040690143+0800-day2/synthetic.summary.json)、[合成 HTML](reports/runs/20261206T121040690143+0800-day2/synthetic.report.html)。
- [开发运行原始记录](reports/runs/20261206T120027371750+0800-day2/run.json)另保留未提交源码快照；[全部实验](docs/experiments/README.md)与[证据索引](reports/runs/README.md)。

## 快速复现

以下命令在仓库根目录逐条执行，每步检查退出码。已验证环境为 Windows 11、Python 3.14.6；锁文件只包含本次 Windows CPython 3.14 可用 wheel 的精确哈希，未宣称跨平台验证。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --require-hashes -r requirements/day2.lock.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py' -v
.\.venv\Scripts\python.exe scripts/run_pipeline.py --mode synthetic --output data/processed/my-synthetic-run
```

本机实际安装显式使用了可信 Git CA 包，完整命令与依赖见[环境说明](requirements/README.md)。如证书验证失败，修正信任链，不关闭 TLS 校验。

```powershell
.\.venv\Scripts\python.exe scripts/fetch_dataset.py --ca-bundle "C:\Program Files\Git\mingw64\etc\ssl\certs\ca-bundle.crt"
.\.venv\Scripts\python.exe scripts/run_pipeline.py --mode source --output data/processed/my-source-run
```

下载脚本固定 revision，核验文件大小及官方 Git blob/LFS 标识。后续流水线在运行前后再次核验输入。无需模型、GPU 或 API Token。已有输出目录不会覆盖；复跑时使用新目录。

代码与配置提交后，在干净工作区执行正式记录器：

```powershell
.\.venv\Scripts\python.exe scripts/record_run.py --mode both
```

记录器运行测试、合成流水线及独立重建、来源流水线及独立重建、骨架检查，保存真实命令、时间、退出码、源码和输出哈希。开发时可显式加 `--allow-dirty`，这会标记非干净状态并保存源码快照。

## 输入和判断逻辑

来源：[`lerobot/aloha_sim_insertion_human`](https://huggingface.co/datasets/lerobot/aloha_sim_insertion_human/tree/a7de9cf6a59d1ad641d4c8e17e4f586abfe70580)，revision `a7de9cf6a59d1ad641d4c8e17e4f586abfe70580`。MIT 数据卡与实际文件哈希见[来源清单](data/manifests/aloha_source.json)。

来源为 50 FPS、640×480 RGB、各 14 维 state/action；单位未建立，不能把前三维叫末端 XYZ，也不计算米制速度/加速度/jerk。`next.done` 不等同任务成功。深度、内外参和 mask 均缺失。

`gap_factor=1.5`：50 FPS 名义间隔 0.02 秒，实际相邻间隔大于约 0.03 秒报警；RGB 对齐容差为 0.002 秒。保留帧顺序和缺失情况，不排序、补零或删掉恢复动作来消除问题。规则和参数见[配置](configs/day2.json)。

先按原始 group 哈希切分，再生成异常版本，避免同源泄漏。来源三组实际为 development=2、test=1、validation=0；没有可用于来源验证的独立 cohort。原创合成六个 parent 有意保证每个 split 两个，并不服从自然采样比例。

合成名义 10 FPS，弱时间扰动把间隔从 0.10 秒增至 0.12 秒，未超过 0.15 秒检测阈值。保留其独立注入标签与 FN，不事后改标签或用测试集调阈值。指标按 episode-case / 异常类型归账，重复帧告警不重复计 TP；零分母为 null。

## 阅读顺序与目录

1. [逐步原理与十个面试追问](docs/day2_walkthrough.md)。
2. [数据契约与来源边界](data/README.md)、[环境](requirements/README.md)、[命令与退出码](scripts/README.md)。
3. [检查器](src/embodied_data/quality.py)、[注入和评价](src/embodied_data/benchmark.py)、[来源适配器](src/embodied_data/lerobot_adapter.py)、[测试](tests/README.md)。
4. [失败/漏报分析](docs/bad_cases.md)、[设计决策](docs/decisions.md)、[Day 2 日报](docs/daily/2026-12-06-day2.md)。
5. [实验模板](docs/templates/experiment.md)、[运行模板](docs/templates/run.json)、[每日模板](docs/templates/daily.md)。

`data/raw`、`data/processed` 与 `.venv` 被忽略。原始表格/视频及来源逐帧派生结果留在本地；公开来源元数据、哈希、汇总和原创合成样例/预测。日志不以示例数字填充，不沿用准备材料的参考指标。

## 后续阶段

在今天的输入契约上增加少量人工核验帧，再分别接入分割追踪、语义候选标签及其失败检查。相对深度不能替代度量深度；没有尺度、内外参、坐标变换和独立真值，不能把 OBB/ICP 可视化叫准确 6D 位姿、接触或穿模检测。本阶段没有训练或业务提效倍数结论。

正式证据采用“代码提交 A → 干净运行 → 引用 A 的结果提交 B → 推送并核对远端”。本次设计、代码、测试与文档由 AI 辅助实施；面试时按实际贡献说明，不将自动辅助生成的内容描述为独立手写或未做过的人工标注。
