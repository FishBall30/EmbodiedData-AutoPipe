# EmbodiedData-AutoPipe

信号段VLM已完成部分现有[独立100调用复算](reports/runs/segment-vlm-independent-audit-v1/result.json)和[EMB-05需求映射](reports/completion_requirement_evidence.json)：旧3/50与新4/100分列。完整55,000帧仍未运行，后续只按[实际字段合同](docs/dense_final_update_fields.md)更新，不能用探针代填。

## 新增逐帧与信号段桥接：代码和 CPU 检查阶段

原文“每帧 Mask”和“信号分段后抽起/中/止帧送入 VLM”正在独立补全，旧 250 帧/50 次模型结果继续保留。有界50帧双向SAM2、clip/跨块候选track ID、显式缺失和原子前缀恢复已通过[342项CPU检查](reports/runs/dense-completion-development-v3/run.json)，固定dev 100帧的[CUDA探针](reports/runs/dense-gpu-probe-v1/run.json)已实际运行81.737秒；**完整55,000帧尚待GPU串行窗口**。信号桥接[正式100次调用](reports/runs/segment-vlm-formal-v1/run.json)已完成：覆盖预声明100/1,925段，300次图引用对应299张唯一源图，严格合同有效4/100，96次失败保留；8个有效输出段均不可作物理信号判定，不能声称全部段语义完成。接口、恢复与追问见[阶段教程](docs/dense_completion_walkthrough.md)、[实验记录](docs/experiments/2026-12-12-dense-bridge.md)及[固定展示/隐藏启动](docs/dense_reporting_and_launch.md)。以下数字属于先前已提交的稀疏/条件几何实验。

## 原规划 Day8–9 补全阶段：真实数据与多模型流水线

2026-12-12已完成这轮可执行模型、信号与分析实验：真实 ALOHA coffee 50集、55,000帧完整解码，固定每集5帧、共250帧实际运行 GroundingDINO→SAM2、相对深度及DINOv2；50集各一次本机Qwen-VL；完整状态序列自动分割；另以独立BOP数据做条件几何评价。范围和阈值见[冻结协议](docs/completion_scope.md)，真实结果及失败见[实验记录](docs/experiments/2026-12-12-completion.md)。**这不代表全部模型效果良好，也不代表人工标注与coffee物理标定已补齐。**

| 实际验收 | 结果 | 解释边界 |
| --- | --- | --- |
| 新代码克隆与审计 | 最新315项测试；独立审计15/15 | 环境/缓存显式核验复用，不能称全新环境 |
| 自动分割/跟踪 | 1,390个mask，纯传播215个可比/26个低一致 | 一致性不是独立mask准确率，人审pending |
| 本机VLM | 严格契约3/50通过、47/50失败 | 没有修写输出或测试提示调优；不是语义成功率 |
| 独立BOP深度/SAM | 12张留出MAE0.3152 m；GT框条件microIoU0.7938 | 6张用于校准，不是coffee米制度量或自动检测准确率 |
| 独立BOP姿态 | 12固定对中5可评、7排除；ICP收敛0/5 | 未收敛的最终估计保留，不能称成功定位 |
| 原生信号/编辑基准 | 55,000行→1,925候选段；12个编辑/控制case | 无语义边界GT；状态跳变Precision0.5，mask漂移0.2857 |

原A1视觉阶段完成后因无效BOP姿态注释失败；[A5恢复](reports/runs/20261212T012628365045+0800-completion-cpu_resume/run.json)保留失败并只重做几何，前三阶段按A1产物哈希继承。[独立审计](reports/runs/completion-evidence-audit/formal-v1/result.json)核对各A提交、原始流、资产、像素/配对和实际统计，未重复模型推理。[11项验收表](reports/completion_requirement_evidence.json)保留`human_pending`、`blocked_input`与独立数据替代范围，不能统一写成全部目标已验证。

学习入口：[逐步运行、原理与面试追问](docs/completion_walkthrough.md) · [模型笔记](docs/completion_model_notes.md) · [K/SE(3)、6D旋转与数据生态](docs/geometry_and_data_ecosystem.md) · [原生信号切分](docs/signal_segmentation_walkthrough.md) · [五道基础题与IoU/NMS/ICP/滤波/BFS/NumPy卷积](docs/day8_day9_algorithms.md)。视频、mask数组、深度、点云、语义全文和权重留在ignored本地；公开代码、来源、原始执行日志和聚合证据，另公开一张预指定development示例的[MIT来源归属面板](reports/figures/completion-coffee-development-episode1-sample0.attribution.json)。新clone复用显式记录的环境及逐文件核验缓存，不称新环境/重新下载。

coffee缺少K、米制深度和独立人审，物理接触/空抓与真实任务成功率仍不可评；BOP的条件几何成绩不会移植成coffee的6D成绩。Qwen-VL权重为研究/评价许可，其他资源许可证分别见[第三方声明](THIRD_PARTY_NOTICES.md)。以下Day2–5段落保留其当时的历史状态。

## Day 5：相对深度与有条件的几何计算

本阶段接续原规划的深度模块，**实际实现与新克隆复现已于 2026-12-11 完成**：固定 Depth Anything V2 Small 权重，沿用 Day4 的十集、50 帧与 100 个 SAM2 候选。重新解码 RGB/PTS，核对全部 Day4 候选产物哈希，再实际推理未经归一化的相对深度；本地保存 float32 数组、候选区域统计和 RGB/Mask/深度/边缘四面板。RGB 与深度边缘的一致性是图像复核线索，不是准确率。[正式实验](docs/experiments/2026-12-11-day5.md)保存分母、耗时与限制。

[全新 GitHub 克隆](reports/runs/day5-clean-clone/run.json)绑定代码 A `5638c1c841f55a4828d1acf011de7784b6c1f27d`，重新创建环境并下载数据、SAM2 和深度权重；[正式运行](reports/runs/20261211T214541170568+0800-day5/run.json)的 **245 项测试、9 个步骤全部通过**，109 个新增产物与开发运行逐字节一致，250 个历史产物回归一致。正式流水线 1,595.51 秒，其中深度来源步骤 306.14 秒（包含解码、校验、统计及绘图，不是纯 forward 耗时）。

[独立证据审计](reports/runs/day5-evidence-audit/formal-v1/audit_result.json) 11/11 通过：87 个源码文件与 A Git blob 一致，重新解码 5,000 原始视频帧、核对 50 张 RGB/PTS/深度数组，并独立复算 100 个候选区域统计、双向边缘计数和原创几何算例；审计不调用项目的深度、几何或质检实现。

新增严格的米制度量深度、针孔内参与坐标契约，只有条件齐备才反投影。原创平面与独立手算误差基准验证点云、投影、MAE/RMSE/AbsRel 和无效值处理。当前来源缺少度量深度、内参及独立深度 GT，故来源点云数量为 0、来源深度/6D 准确率为 null；合成几何不能填补这些缺口。详见 [Day5 范围](docs/day5_scope.md)、[逐步原理与面试追问](docs/day5_walkthrough.md)。

```powershell
.\.venv\Scripts\python.exe scripts/fetch_depth_model.py --ca-bundle "C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt"
.\.venv\Scripts\python.exe scripts/run_depth.py --mode synthetic --output data/processed/my-day5-synthetic
.\.venv\Scripts\python.exe scripts/record_day5.py --mode both
```

记录器要求源码先提交；开发阶段显式加 `--allow-dirty` 会保留源码快照。来源输出仅留在 ignored `data/processed`，GitHub 公开聚合报告、模型/输入/输出哈希与原创合成算例。CPU、float32、单线程沿用既有 Day3 锁定环境；不宣称 GPU 吞吐。VLM、自动语义检测、真实 6D、独立人工标签和 50–100 集规模继续列在后续计划。

## Day 4 与此前的历史记录

机器人操作数据的可追溯质检学习项目。**Day 4 实现和正式克隆复现已完成，实际日期 2026-12-07。** 已核验十集共 5,000 原始帧，真实 SAM2 CPU 推理 50 帧/100 个候选；180 项测试通过，158 个 Day4 产物和6个重新评价产物逐字节重建一致。**人工审核/独立像素标签仍为 pending，真实 IoU/Dice 为 null。** Day 是阶段名称，不回填连续日期。

Day 2 的来源、字段、时间与注入基准继续保留。Day 3 新增实际 SAM 视频传播、提示记录、标准库 mask 规则、独立原创 mask 基准及本地复核图。以下保留截至 Day4 的历史状态，Day5 新增相对深度与合成几何见上方。

```mermaid
flowchart LR
    A[固定来源视频与模型哈希] --> B[采样 RGB 与真实 PTS]
    B --> C[首帧点提示与独立视频会话]
    C --> D[SAM2 传播及原尺寸掩码]
    D --> E[RLE 与二维质检]
    E --> F[候选复核页与哈希绑定表单]
    B --> I[只含原图的盲标页]
    I --> J[等待真实独立像素标注]
    J --> K[IoU与Dice评价或缺标null]
    D --> K
    F --> H[干净提交及重建证据]
    K --> H
```

## Day 4：来源扩展与复核闭环

按现有下一步扩展同一仿真任务的连续前 10 个完整 episode，每集固定 `[0,120,240,360,480]` 五个原始帧；复用固定 SAM2 tiny 生成 50 帧、100 个对象候选的协议，实际执行结果见[Day4实验记录](docs/experiments/2026-12-07-day4.md)。名义 2.4 秒采样与 Day3 的 0.8 秒不同，不能用告警数量变化直接宣称算法提升。原始 group 不改，development=6、validation=1、test=3；新增 episode 不等于新增场景，尚未达到原计划 50–100 集规模。

新增 [严格复核与标注契约](src/embodied_data/review.py)、[运行与评价 CLI](scripts/run_review.py)、[十集固定来源](data/manifests/aloha_day4_source.json)和[逐步教程/面试追问](docs/day4_walkthrough.md)。每条审核绑定原图、帧、对象与候选哈希；定性审核与独立像素 GT 分开。AI/copy 标签不进入真实独立 GT 指标，完全遮挡/未知/缺标单列；空空 IoU/Dice 返回 null。默认 source 全部 pending，不能自动填成人已审核。

使用 Day3 已锁定环境；安装、模型获取与首次环境创建见下方历史入口。运行 source 前获取扩展来源，使用尚不存在的输出目录：

```powershell
.\.venv\Scripts\python.exe scripts/fetch_day4_dataset.py --ca-bundle "C:/Program Files/Git/mingw64/etc/ssl/certs/ca-bundle.crt"
.\.venv\Scripts\python.exe scripts/run_review.py --mode synthetic --output data/processed/my-day4-synthetic
.\.venv\Scripts\python.exe scripts/run_review.py --mode source --output data/processed/my-day4-source
```

source 的 `local-review.html`、original RGB、overlay、`review_bundle.json`、审核/标注模板均在 ignored `data/processed`。真实填写后可用 `--mode evaluate` 重新评价已有 bundle；也可不传填写文件，验证 pending 保持不变，均无需再跑 SAM；具体命令见教程。公开 `summary.json/report.html` 仅含聚合信息，原创 synthetic 算例可完整公开。

[记录器](scripts/record_day4.py)实际执行全测试、Day2 两模式回归、Day3 原创 mask 回归、Day4 两模式和骨架检查；[全新克隆验证](scripts/verify_day4_clone.py)继续“代码 A → 干净实验 → 结果 B”协议。旧 source SAM2 不在回归项中重跑，Day4 直接以新采样运行同一后端。人审与独立来源像素 GT 尚待真实输入，深度/标定/VLM/6D/训练/业务提效仍未完成。

正式[运行记录](reports/runs/20261207T172216669256+0800-day4/run.json)与[原始测试日志](reports/runs/20261207T172216669256+0800-day4/tests.stderr.txt)绑定代码 A `46fc29bfe1590956b50aa1e9a8900bfb992b9bcb`；[首次克隆](reports/runs/day4-clean-clone/run.json)保留模型网络失败，[恢复记录](reports/runs/day4-clean-clone-resumed/run.json)在同一全新clone继续运行，未覆写失败。来源产生21条相邻IoU复核提示，未认定真实错误。[独立证据审计v3](reports/runs/day4-evidence-audit-v3/audit_result.json)10/10通过，前两次审计器解析失败及一条测试fixture资源警告均保留，全部限制见实验记录；浏览器工具拒绝file协议，HTML实际渲染/按钮交互尚未验证，CLI和页面内容隔离已有测试。

## Day 3：历史分割证据

先读 [Day 3 教程与面试追问](docs/day3_walkthrough.md)。模型为 `facebook/sam2.1-hiera-tiny`，固定 revision `de431c4043854a71d8101e17995dfe596bf101a5`；使用官方 Transformers `Sam2VideoModel` 移植实现，不是原生 SAM 仓库运行时。环境固定 Transformers 4.57.6、torch 2.14.1+cpu、torchvision 0.29.1+cpu，CPU float32、单线程、eager attention；每集独立推理状态，原图后处理 logits `> 0` 得到二值候选。[模型清单](data/manifests/sam2_model.json) · [后端](src/embodied_data/sam2_backend.py)

[配置](configs/day3.json)对原有三集各取原始帧 `0..480`、步长 40，实际得到 13×3=39 帧、两个对象共 78 个 mask。名义间隔 0.8 秒，实际计算取解码 PTS；这是稀疏输入，不是对全部 1,500 帧做分割。来源仍为仿真，分组仍是 development=2、validation=0、test=1，没有扩大场景覆盖。

[初始提示](configs/day3_source_prompts.json)为 AI 辅助观察首帧后选择的点坐标，object 1/2 分别描述红色/蓝色可见对象，不能冒充独立人工真值或自动语义识别。没有来源像素级 GT，`human_review_status=pending`；相邻 IoU、面积变化、图像质心 px/s 与对角线/s、同帧重叠只提示复核，不报告真实 IoU 准确率或真实异常召回。ID 保持一致也不证明视觉身份始终正确。

以下命令在本仓库根目录逐条执行；使用 Windows x64 Python 3.14 环境，已有 `.venv` 时复用，首次使用先创建它。来源数据已存在时下载脚本会核验；所有输出目录必须尚不存在。

```powershell
Set-Location D:\learning\interview_prep\projects\EmbodiedData-AutoPipe
.\.venv\Scripts\python.exe scripts/setup_day3.py
.\.venv\Scripts\python.exe scripts/fetch_model.py
.\.venv\Scripts\python.exe scripts/fetch_dataset.py --ca-bundle "C:\Program Files\Git\mingw64\etc\ssl\certs\ca-bundle.crt"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py' -v
.\.venv\Scripts\python.exe scripts/run_segmentation.py --mode synthetic --output data/processed/day3-mask-synthetic-manual
.\.venv\Scripts\python.exe scripts/run_segmentation.py --mode source --output data/processed/day3-mask-source-manual
```

每条命令后立即检查 `$LASTEXITCODE`。安装/模型获取默认 CA 路径为本机可信 Git CA 包；其他机器用 `--ca-bundle` 指定实际可信文件，不关闭 TLS。`run_segmentation.py` 完成返回 0，处理失败返回 2；失败目录保留，不覆盖重试。source 输出必须在本仓库被忽略的 `data/processed` 下，包含逐集 `frame_map.json`、`prompts.json`、`masks.jsonl`、`quality.json`、叠加图，以及本地 `review-sheet.png` / `review.template.json`；公开只保留汇总与哈希。

[原创 mask 基准](src/embodied_data/mask_benchmark.py)由 6 个 parent×10 case=60 例组成，每 split 20 例；每 split 两个 `unknown_time` 的真值未知，从混淆计数排除。面积 16→64 的独立注入标签保留，而规则为严格 `ratio > 4`，实际每 split 保留两例 FN。test 的 18 个可评价 case 为 TP=10、FP=0、FN=2、TN=6，Precision=100%、Recall=83.33%；其余 2 个 unknown case 排除。这是规则算例成绩，不是 SAM 准确率。

正式证据：[实验记录与限制](docs/experiments/20261207T112525845844+0800-day3.md)、[干净运行](reports/runs/20261207T112525845844+0800-day3/run.json)、[全新克隆](reports/runs/day3-clean-clone/run.json)。来源 39 帧/78 个候选中出现 7 条低相邻 IoU 提示（各集 4/2/1），其余规则为 0，初始点一致性 6/6；没有独立来源准确率。Day 2 的 88 个产物回归一致。开发、4 次失败冒烟和成功冒烟仍保留，人工复核 pending。

源码与配置提交 A 并 push 后，直接在新克隆、新环境中执行正式验收，与成功开发运行比较：

```powershell
.\.venv\Scripts\python.exe scripts/verify_day3_clone.py --code-commit bebd108853c017f64794257c9fd87ed8c8596964 --reference-run reports/runs/20261207T111046136039+0800-day3/run.json --output reports/runs/my-day3-clean-clone --ca-bundle "C:/Program Files/Git/mingw64/etc/ssl/certs/ca-bundle.crt"
```

[归档器](scripts/record_day3.py)保存全部测试、Day 2 两模式逐产物回归、Day 3 两模式、骨架检查及真实退出码；`--allow-dirty` 仅用于带源码快照的开发记录。[独立克隆验证器](scripts/verify_day3_clone.py)按 `--code-commit`、`--reference-run`、`--output`、`--ca-bundle` 指定已推送的 A、成功开发对照、新日志目录与可信 CA，从 GitHub 新克隆、新环境、新下载数据和权重，在干净状态调用 record_day3.py 执行正式测试、回归和模型推理，并比较开发产物。正式身份来自新克隆中的干净运行，开发记录只作产物比较；新增报告导致运行后工作区有证据文件，不称为整树仍干净。结果提交 B 引用 A，原始运行记录不回填 B 自己的 SHA。

## Day 2 已完成的历史证据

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

## Day 2 入口（保留）

以下保留 Day 2 数据流水线命令。Day 2 锁文件只含当时的数据读取依赖；运行当前全部测试需先完成上述 Day 3 安装。已验证平台为 Windows 11、Python 3.14.6；未宣称跨平台验证。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --require-hashes -r requirements/day2.lock.txt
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

1. [Day 3 分割候选与复核](docs/day3_walkthrough.md)、[Day 2 字段与时间原理](docs/day2_walkthrough.md)。
2. [数据契约与来源边界](data/README.md)、[环境](requirements/README.md)、[命令与退出码](scripts/README.md)。
3. [检查器](src/embodied_data/quality.py)、[注入和评价](src/embodied_data/benchmark.py)、[来源适配器](src/embodied_data/lerobot_adapter.py)、[测试](tests/README.md)。
4. [失败/漏报分析](docs/bad_cases.md)、[设计决策](docs/decisions.md)、[Day 2 日报](docs/daily/2026-12-06-day2.md)。
5. [实验模板](docs/templates/experiment.md)、[运行模板](docs/templates/run.json)、[每日模板](docs/templates/daily.md)。

`data/raw`、`data/processed` 与 `.venv` 被忽略。原始表格/视频及来源逐帧派生结果留在本地；公开来源元数据、哈希、汇总和原创合成样例/预测。日志不以示例数字填充，不沿用准备材料的参考指标。

## 后续阶段

Day4 已为有记录的用户复核、独立像素标注和新原始 episode 组建立入口；下一步由用户实际审核并获得独立标签，再扩展新场景、比较模型与语义标签。相对深度不能替代度量深度；没有尺度、内外参、坐标变换和独立真值，不能把 OBB/ICP 可视化叫准确 6D 位姿、接触或穿模检测。本阶段没有训练或业务提效倍数结论。

正式证据采用“代码提交 A → 干净运行 → 引用 A 的结果提交 B → 推送并核对远端”。本次设计、代码、测试与文档由 AI 辅助实施；面试时按实际贡献说明，不将自动辅助生成的内容描述为独立手写或未做过的人工标注。
