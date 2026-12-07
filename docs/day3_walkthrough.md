# Day 3：从真实 RGB 到可追溯的分割候选与复核提示

本文对应 **2026-12-07 的 Day 3 阶段**。实现与命令已落盘，真实模型冒烟已完成 development episode 0 的 3 帧、6 个 mask；完整正式运行、实际测试数和独立克隆复验仍待完成。参见[冒烟记录](../reports/runs/day3-environment/sam2-smoke-v5/run.json)与[原始输出](../reports/runs/day3-environment/sam2-smoke-v5/stdout.txt)。冒烟不是分割准确率或完整验收。

本阶段在 [Day 2 的输入与时间轴](day2_walkthrough.md) 上增加三件事：按固定规则取得真实 RGB 帧并记录提示；实际使用 SAM 2.1 视频模型传播两个对象的 mask；计算有限范围的 2D 复核信号，并用独立原创二值 mask 测试这些算法。模型输出始终是候选，人工审核状态保持 `pending`，直到用户确实核验并留下记录。

## 1. 今天解决的问题与交付边界

Day 2 已回答“这些文件来自哪里、能否解码、时间和字段是否符合契约”。Day 3 要回答“某个分割候选对应哪张真实图像、由什么提示和模型产生、哪些变化值得复核”。

| 环节 | 本阶段固定范围 | 需要保留的边界 |
| --- | --- | --- |
| 视频输入 | 原有 ALOHA 仿真 episode 0、1、2，各取 13 帧 | 仍是原来的三集，没有扩大任务或场景覆盖 |
| 提示 | 初始帧上的两个对象提示及其来源记录 | 由 AI 辅助观察选取，不是独立人工真值 |
| 模型 | 官方 SAM 2.1 hiera tiny，真实视频 mask 传播 | 使用已有权重推理，没有训练或微调 |
| 2D 规则 | 面积、形状、相邻 IoU、质心变化与对象重叠 | 只产生复核提示，不证明物理异常或分割正确 |
| 算法验证 | 原创二值 mask、独立注入清单与手算案例 | 只验证规则与评价代码，不是 SAM 准确率 |
| 发布 | 代码、配置、版本、哈希、必要提示参数、公开汇总 | 源图像、逐帧 mask 及其他来源逐帧产物留本地 |

本阶段没有 VLM、深度推理、相机标定、6D 位姿、机器人控制或真实机器人实验。现有 state/action 的单位仍未知，不能把视觉质心或 14 维关节向量改名为末端三维位置。

## 2. 固定来源、模型与环境

来源沿用 [Day 2 数据清单](../data/manifests/aloha_source.json)：`lerobot/aloha_sim_insertion_human`，revision `a7de9cf6a59d1ad641d4c8e17e4f586abfe70580`。实际读取的格式为 v2.1；数据卡中的旧 v2.0 示例不能替代文件审计。它是 **simulation**，不是用户采集的真机数据。

模型固定为 `facebook/sam2.1-hiera-tiny`，revision `de431c4043854a71d8101e17995dfe596bf101a5`，使用 safetensors 权重。官方固定版本页面声明 Apache-2.0；模型与来源数据分别保留许可、获取入口及完整性记录，项目自己的 MIT 许可不替代它们。[官方固定模型版本](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5)

锁定环境为 Transformers 4.57.6、PyTorch 2.14.1+cpu、torchvision 0.29.1+cpu，CPU、float32、单线程、eager attention，seed=20261207。使用官方 Transformers `Sam2VideoModel` 移植实现，不是原生 SAM 仓库运行时。[后端](../src/embodied_data/sam2_backend.py)要求权重完整加载、没有 missing/unexpected/mismatched keys，并在前后校验本地五个模型文件。固定 seed、线程与版本不自动承诺跨硬件逐位一致。

SAM 2 是受提示驱动的图像/视频分割模型，输入点或框可指定感兴趣对象，视频接口保留传播状态。这里使用其视频路径，不能用逐帧独立图片分割冒充有状态的视频传播。概念与接口参考 [Transformers 4.57.1 SAM2 Video 官方文档](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/sam2_video)；该页面版本与本次安装的 4.57.6 不同，实际调用必须由锁定实现与测试确认。

## 3. 为什么同时保存原始帧号与真实 PTS

每集固定选原始帧号：

```text
0, 40, 80, 120, 160, 200, 240, 280, 320, 360, 400, 440, 480
```

即每集 13 帧，三集共 39 帧、每帧两个对象，完整运行目标为 78 个 mask。这个数字是[配置](../configs/day3.json)的协议，实际输出仍需完整运行核对。选择不依赖模型分割结果，不能在看到结果后丢掉难帧来提高展示效果。

视频输入流中的序号 `0..12` 是模型采样序列的下标，不能替代原始帧号 `0..480`。每张图像至少要能回溯到来源 episode、原始帧号、真实 PTS/time base、秒级时间、图像尺寸及内容哈希。原始 episode 的所有抽帧、提示、mask 和后续修订均继承同一 group/split。

若源视频为 50 FPS，步长 40 对应名义间隔 `40 / 50 = 0.8` 秒。**这是采样协议的名义间隔，计算时仍使用实际解码时间**：

```text
rgb_time_s = PTS × time_base
dt = 当前抽样帧 rgb_time_s - 上一抽样帧 rgb_time_s
```

不要以 `sample_index / 50` 重建时间。那会把两张相隔约 0.8 秒的抽样图像误当成相隔 0.02 秒，使变化率相差约 40 倍。缺失、重复或倒序时间必须显式处理，不能补造时间后继续宣称测量有效。

更稀疏的输入也会改变传播难度：相邻输入之间可能存在明显位移、遮挡或外观变化。今天验证的是这个固定采样协议下的候选生成流程，不是原 50 FPS 全视频跟踪能力。

## 4. 提示记录与真值为什么分开

两个对象的数值标识固定为 `object_id=1` 和 `2`，[提示配置](../configs/day3_source_prompts.json)分别描述 red/blue visible object。这些描述表达提示意图；它们不是分类模型识别出的类别，也不证明对象的任务角色、材质或物理状态。每集原始帧 0 为各对象提供一个正点，原图 640×480、左上原点、坐标顺序 x/y。

初始提示由 AI 辅助查看实际首帧后选择。记录应包含提示所在的原始帧、对象标识、坐标约定、实际点/框参数和选择来源。坐标必须对应原图尺寸；如处理器内部缩放图像，输入提示和输出 mask 的坐标还原须遵循实际 API，不能混用原图与模型内部坐标。

需要清楚区分三层信息：

1. **提示**：告诉模型希望选取哪个区域，来源为本次 AI 辅助观察。
2. **模型候选**：模型在固定提示与采样序列下输出的 mask，包含传播失败的可能。
3. **独立核验**：有人按事先定义的对象与可见性标准检查并记录结果；未执行时保持 `pending`。

点落在物体上，不等于获得整个物体边界真值。AI 看过叠加图，也不等于用户完成了独立人工标注。不能直接用模型自己的 mask 作为真值，再计算一个自我比较的高 IoU。

本地复核页可以供用户逐帧检查：目标是否选对、边界是否合理、遮挡后是否换了对象、提示是否不充分、哪些帧无法判断。修订记录应保留审核来源和原版本；不能覆盖原始候选后把修订后的输出称为首轮结果。

## 5. 视频传播的工程数据流

```text
固定来源文件及哈希
  → 实际视频解码、按原始帧号取样、保存真实 PTS
  → 原图尺寸与提示参数记录
  → 每集独立创建视频推理状态
  → 为两个对象添加初始提示
  → 在该集采样序列中传播并取得候选 mask
  → 对齐回原图尺寸与原始帧号
  → RLE / 2D 统计 / 复核提示 / 本地查看产物
  → 公开汇总、运行与产物哈希
```

不同 episode 的传播状态必须独立，不能把前一集的记忆带进下一集。同一集两个对象的标识也不能在输出过程中互换。对象 ID 连续只表明程序保留标识，不证明语义身份一直正确。

后端使用每集独立 video session，先加入两个对象的点提示，再调用视频传播接口。mask 后处理还原为原图 480×640，有限 logits 严格 `> 0` 为前景。处理器会修改传入的待处理对象列表，因此实现传入 ID 列表副本，再核对输出 ID 顺序与数量；这种程序关联检查仍不能识别语义上的身份交换。参数、提示、权重或图像处理改变后，产物属于新实验，不能覆盖旧输出再沿用旧运行身份。

## 6. 从二值 mask 得到可解释的 2D 数字

设图像高 `H`、宽 `W`，二值 mask 为 `M(y,x)`。实际规则见 [mask_quality.py](../src/embodied_data/mask_quality.py) 与 [配置](../configs/day3.json)：面积为 0 标记 `empty_mask`；非零面积 `<4` 标记 `small_mask`；相邻面积比 `>4` 标记 `area_change`；相邻 IoU `<0.05` 标记 `low_adjacent_iou`；质心变化率 `>0.5` 对角线/秒标记 `high_centroid_speed`；同帧对象 IoU `>0.2` 标记 `object_overlap`。均为严格不等号，等于阈值不触发。

### 面积与形状

```text
A = sum(M)                        # 前景像素数，单位 pixel
area_ratio = max(A_previous, A_current) / min(A_previous, A_current)
```

`area_ratio` 对增大和缩小对称，仅在相邻 mask 都非空且时间前提有效时计算。面积为零是可计算结果，不能填小正数隐藏；零面积 mask 的质心和框为 null。缺失 mask、尺寸错误和合法的全零 mask 不是同一种情况：结构错误拒绝处理，合法全零输出记录 `empty_mask`。

面积突然变化值得查看，但可能来自物体转动、真实遮挡、进入/离开视野或分割错误。尺寸、二值格式或编码长度错误属于数据契约问题；正确的形状和较平滑的面积不能证明分割准确。

### 相邻候选 IoU

对于原图坐标下相邻两张 mask：

```text
intersection = sum(M_previous & M_current)
union = sum(M_previous | M_current)
IoU = intersection / union
```

这里比较的是相邻时刻的两个**预测候选**，不是预测与人工真值。正常物体移动也可能导致较低的相邻 IoU，特别是本次约 0.8 秒的稀疏间隔。它只能提供时序复核信号，不能命名为模型分割准确率。

本协议中空 mask 对应的相邻比较应显式标记不可评估；尤其两个空 mask 不能把 `0 / 0` 解释成完美匹配。没有图像配准或运动补偿时，也不要把相邻 IoU 解读为已排除正常运动后的跟踪误差。

### 图像质心变化率

对非空 mask，以像素坐标求质心：

```text
cx = sum((x + 0.5) × M(y,x)) / A
cy = sum((y + 0.5) × M(y,x)) / A
displacement_px = sqrt((cx_current - cx_previous)^2
                     + (cy_current - cy_previous)^2)
speed_px_per_s = displacement_px / dt
image_diagonal_px = sqrt(W^2 + H^2)
speed_diagonal_per_s = speed_px_per_s / image_diagonal_px
```

质心采用像素中心 `(x+0.5,y+0.5)`，框使用半开像素边界 `xyxy`。这些是**图像平面上 mask 质心的变化率**。`px/s` 和“图像对角线/秒”都不是米/秒；视角、遮挡和候选边界变化本身就能移动质心。没有深度与标定，不得把它称为机器人末端速度或物体真实运动速度。

例如质心位移 8 pixel、真实 `dt=0.8s`，图像变化率为 10 px/s。若任一 mask 为空、尺寸关系不成立或 `dt` 缺失/非正，该相邻变化率为 `not_evaluable`，不通过填零或跨越失效帧制造连续轨迹。

### 同帧两个对象的重叠

同帧 red/blue 使用交集/并集的 IoU，严格大于 `max_overlap_iou=0.2` 时为两个对象各记一个 `object_overlap`。检查次数按无序对象对计数，告警次数按帧/对象计数，因此一次重叠可对应两条对象告警；不能误当两个独立碰撞。任一 mask 为空时该对为 `not_evaluable`。

二维重叠不证明物理穿模或接触，也不一定是错误：前后遮挡、边界模糊和对象定义都会影响解释。当前只把它加入复核队列，不输出三维接触结论。

## 7. RLE 为什么也需要独立测试

实际 RLE 恰含 `size:[H,W]` 和 `counts`：按行展开、第一段为零、未压缩整数长度，之后交替 1/0。首像素为 1 时首段长度为 0；所有段长度之和必须为 `H×W`，拒绝 bool 冒充整数和超界尺寸。它不是 COCO 压缩字符串格式。例：`[[false,true,true],[false,false,true]]` 展开后编码为 `size=[2,3], counts=[1,2,2,1]`；全零六像素为 `[6]`，全一为 `[0,6]`。

至少用手算小图验证：全零、全一、单像素、交替像素、矩形，以及非法长度/非整数计数。编码后解码必须恢复每个像素，不能只比较前景总面积。编码一致性只是表示正确的证据，不是模型候选语义正确的证据。

## 8. 独立原创 mask 基准证明什么

来源三集没有独立人工 mask 真值。为验证规则实现，可以另建原创二值图形与预先定义的变化，明确记录 parent/group、编辑操作、位置、强度与预期复核类别，再让检测器单独处理。

实际 [mask_benchmark.py](../src/embodied_data/mask_benchmark.py)取原创六个 parent，每个生成十例：`stationary`、`gentle_motion`、`valid_recovery`、`empty_middle`、`single_pixel`、`large_area_burst`、`displaced_mask`、`subthreshold_area_burst`、`identity_overlap`、`unknown_time`。共 60 例、每 split 20 例，各例三帧、两个 32×24 二值矩形对象，时间间隔 0.1 秒；这些是原创分析图形，不是真实图像模型推理。

标签来自固定编辑与事前契约，不由检测器输出反填。`unknown_time` 的 expected_flags 为 null，每 split 两例排除混淆计数；它们不是负例，也不是零分失败。其面积及同帧重叠仍可计算，跨缺失时间的相邻检查不可评估。其余每 split 18 例参与计分。

`subthreshold_area_burst` 将 4×4 改为 8×8，面积 16→64、ratio=4。独立标签仍为 `area_change`，但检测规则严格 `ratio>4`，协议预期每 split 两例 FN，不能为提高指标改标签或用测试调阈值。正式实测计数仍待运行填写。三个 split 使用重复的分析形状，只验证规则，不能称为独立形状泛化实验。

若报告混淆计数，必须注明评价单位、分子分母和原始 parent 数，派生副本继承 parent 的 split。同一长异常多次报警不能随意放大为多个独立 TP；无可用分母时使用 `null` 并解释原因。

这个基准能够发现 RLE、面积、IoU、质心、时间与统计代码中的错误。它不能证明 SAM 在 ALOHA 上的分割精度、真实异常召回、跨场景泛化或人工标注效率。

## 9. 为什么今天不在三集来源上调参

原有 group 分配保持不变：development 两集、test 一集、validation 零集。详细 ID 见 [数据切分](../data/README.md)。不能为了填满表格换 seed，也不能把同一集的相邻帧随机分到验证与测试。

本次固定的采样、提示流程与规则用于可追溯探索；没有独立来源验证组时，不依据来源 test 的表现调模型或规则，再把结果称为独立测试。用户后续对这些帧的审核也会改变其作为独立留出数据的用途，应在新实验协议中说明。

下一阶段若需要比较模型或选择阈值，应增加新的独立原始组和适当场景，预先固定开发/验证/测试范围，并建立有来源的对象边界与可见性标注。仅增加同一任务的帧数不等于扩大场景覆盖。

## 10. 执行与正式留证顺序

入口已落盘。以下在仓库根目录、Windows x64 Python 3.14 环境执行；已有 `.venv` 时复用，首次创建后再安装：

```powershell
Set-Location D:\learning\interview_prep\projects\EmbodiedData-AutoPipe
.\.venv\Scripts\python.exe scripts/setup_day3.py
.\.venv\Scripts\python.exe scripts/fetch_model.py
.\.venv\Scripts\python.exe scripts/fetch_dataset.py --ca-bundle "C:\Program Files\Git\mingw64\etc\ssl\certs\ca-bundle.crt"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py' -v
.\.venv\Scripts\python.exe scripts/run_segmentation.py --mode synthetic --output data/processed/day3-tutorial-synthetic
.\.venv\Scripts\python.exe scripts/run_segmentation.py --mode source --output data/processed/day3-tutorial-source
```

每步立即查看 `$LASTEXITCODE`。安装与模型下载可用 `--ca-bundle` 指定实际可信 CA，始终验证 TLS。`run_segmentation.py` 的 `--output` 必填，成功返回 0，处理失败返回 2；目录已存在即拒绝。可选 `--config`、`--prompts`、`--model-dir`、`--data-dir`，默认分别为 `configs/day3.json`、`configs/day3_source_prompts.json`、`checkpoints/sam2-tiny`、`data/raw/aloha-v21`。

source 输出只能在本仓库 `data/processed` 内；逐集保存 `frame_map.json`、`prompts.json`、`masks.jsonl`、`quality.json` 和叠加图。`review-sheet.png` 为每集首/中/末采样帧（默认原帧 0/240/480）的九格摘要，`review.template.json` 的 decision/reviewer/notes 保持 null。它是定性复核入口，不是像素真值。`summary.json`/`report.html` 只含公开汇总；synthetic 另存 `cases.jsonl` 与 `predictions.jsonl`。

正式操作顺序为：

1. 核验来源输入与模型的固定版本、许可和文件哈希，安装已锁定依赖。
2. 先运行手算 mask、RLE、规则与 CLI 的小测试，并保留 Day 2 回归。
3. 进行有来源快照的开发验证，检查实际取样、提示坐标、模型加载及完整传播；失败与原始输出保留。
4. 完成代码/配置提交 A，在干净源码上执行正式记录器，保存命令、时区、stdout/stderr、原始退出码、环境、输入和产物哈希。
5. 本次把第 4 步正式运行直接安排在公开远端 A 的全新克隆中：创建新环境、重新下载固定输入与权重，在干净状态调用正式记录器；再与开发产物逐文件比较，同一次执行验证干净源码和独立环境。
6. 将引用 A 的实验、结果与教学提交为 B，推送后核对远端版本和链接。

代码 A 提交后执行 `.venv/Scripts/python.exe scripts/record_day3.py --mode both`。默认要求干净工作区，开发时 `--allow-dirty` 保存源码快照；`--timeout` 为每步骤 1–7200 秒，默认 1800。归档器运行全部测试、Day 2 synthetic/source 并与其正式产物逐文件比较、Day 3 两模式和骨架检查。成功返回 0、运行失败 1、参数/未允许脏工作区为 2，子步骤超时记录 124。

`scripts/verify_day3_clone.py` 必需参数为 `--code-commit`（已推送的 A 完整 SHA）、`--reference-run`（成功且运行中源码未变的开发 run.json，只作产物对照）、`--output`（新日志目录）、`--ca-bundle`。它从远端克隆 A，新建 venv、重新安装、重新下载来源与模型，在确认干净后调用 `record_day3.py --mode both` 完成正式测试/回归/两模式。正式运行及原始输出原样复制回主仓并核验字节，来源逐帧与旧流水线产物只复制到 ignored 目录；正式失败报告也保留。最终与开发产物比对，并验证 clone 无源码修改；新报告是运行后预期出现的 untracked 证据。

完整正式推理、全部测试、复现比较和指标均 **待正式运行填入**。进程退出 0、文件生成、逐字节复现和候选准确是不同结论。当前克隆验证器以全部产物字节一致为通过条件；如出现差异，保留失败，不临时改容差后沿用原验证结论。

运行期间不得改写输入、提示或模型。Git 工作区干净不代表忽略目录里的数据和权重没有变化，因此运行前后还需校验这些文件。正式证据沿用 [实验模板](templates/experiment.md) 和 [运行记录约定](../reports/runs/README.md)，实际实验链接在完成后补入。

## 11. 哪些内容公开，哪些只留本地

来源 MP4/Parquet、抽取 RGB、逐帧 mask、逐帧派生记录及本地复核页保存在被忽略目录。公开记录保留汇总、哈希、固定版本、必要的采样/提示配置与可重建代码，提示参数明确标为 AI 辅助选择。公开 HTML 不嵌入源帧或完整来源逐帧输出。

原创合成 mask 与其独立注入证据可按原创样例公开，但不能包装成来源数据的人工标注。下载的模型权重也不进入普通 Git。最终路径和实际公开清单须由交付检查核对，不能仅凭文件扩展名判断是否适合发布。

## 12. 面试时逐步讲清楚

**这次与 Day 2 相比新增了什么？**

Day 2 核验表格与真实视频时间轴；Day 3 的目标是在这条证据链上实际运行视频分割，保留图像、提示、权重和候选之间的对应关系，再提供有明确边界的复核信号。是否完成及具体规模以正式日志为准。

**为什么只有 13 帧，还叫视频传播？**

视频传播指使用同一 episode 的时序输入和传播状态，不要求一定输入原始每一帧。本次实际能力只覆盖固定稀疏序列；0.8 秒左右间隔可能增加跟踪困难，不能据此声称原始全视频每帧都已验证。

**为什么用真实 PTS，而不是原始帧号除以 FPS？**

FPS 是名义速率，PTS 是解码得到的时间证据。尤其抽帧后模型下标与原始帧号不同，直接用模型下标除以原 FPS 会严重改变时间差和变化率。

**红色/蓝色对象是谁识别的？**

它们是首帧 AI 辅助选取提示时赋予的对象标识，不是模型输出的类别标签。SAM 根据提示分割，后续身份和边界仍需核验。

**相邻 IoU 很高，是否说明模型很准？**

不能。模型可能一直分错同一块区域而得到高相邻 IoU。分割准确率需要独立参考边界；这里的 IoU 是候选之间的时序关系。

**面积突变或两对象重叠能证明漂移、碰撞吗？**

不能直接证明。面积还会受真实运动与遮挡影响，二维重叠缺少深度含义。当前输出是复核提示，需要查看原帧和独立证据解释。

**为什么质心变化率不叫物理速度？**

它来自图像像素，并受投影、遮挡和分割边界影响。没有度量深度、标定与坐标变换，只能报告 px/s 或图像对角线/秒。

**空 mask 是程序失败还是物体消失？**

单独一个空候选无法确定原因。先区分合法全零输出、缺失数据与结构错误；可记录面积为零，但不计算无定义质心，也不把后续比较填成正常。

**合成 benchmark 全部通过是否证明 SAM 可靠？**

不能。它验证的是原创受控变化下的规则与统计实现；SAM 的边界准确性和真实异常标签需要独立核验。没有真实运行时，也不能先声称合成基准全部通过。

**今天最重要的后续缺口是什么？**

独立人工对象边界/可见性标注、新原始组和场景，以及用这些数据建立模型选择与独立评价协议。VLM、几何与 6D 各自还有额外数据前提，不能用这次 2D 推理代替。

本项目由 AI 辅助实现与核验。用户需实际阅读、复跑并理解关键路径后，按真实贡献描述工作；AI 选提示、模型推理、自动检查和用户亲自审核分别记录。
