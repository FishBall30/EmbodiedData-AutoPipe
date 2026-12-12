# Day 4：从模型候选走到可审阅、可评价的数据

本阶段按 README 的下一步补复核闭环和新的原始 episode 组。Day 是项目阶段，不是连续提交日期；实际日期为 2026-12-07。代码、测试、提示选择和说明由 AI 辅助完成，不能把自动产物说成用户已经手工标注。

## 1. 先解释为什么今天做这个

Day 3 的 SAM2 确实执行了推理，但“产生 mask”与“mask 正确”是两件需要不同证据的事。相邻候选 IoU 高，可以是一贯分错；IoU 低，也可能来自真实位移和遮挡。没有独立标签就不能测量分割准确率。

因此今天把流程拆成来源校验、候选生成、定性复核、独立像素标注、评价五步。前三步可以由程序生成材料；人工判断和独立标注必须等真实行为发生才有记录。程序会保持 pending 和 null，不把空表当成已完成审核。

## 2. 扩展数据，同时保留原有证据

[Day4 来源清单](../data/manifests/aloha_day4_source.json)继续固定同一 ALOHA 仿真插入任务 revision，采用连续前十集 0..9。下载完整十集与稀疏推理五帧/集分别计数；不是仅下载五帧，也不是完成了原计划的 50–100 集目标。

新配置固定原帧 `[0,120,240,360,480]`，名义间隔 2.4 秒，实际时间来自视频 PTS。它与 Day3 的 0.8 秒采样不同，不能把两次告警数量差异直接解释成算法改进。仍使用同一 SAM2.1 tiny、CPU float32、单线程和首帧点提示，每集新建视频状态。

固定 group 哈希不变，十集为 development=6、validation=1、test=3。旧三集和它们的测试结果已经被观察过；“test”只是固定协议中的角色，不会因为新命名重新变成未见数据。一个 validation episode 不足以稳定选模型，新增同任务 episode 也不等于新增光照、材质、相机或真实机器人场景。

旧 Day2/3 清单、接口、正式结果保持原来的含义。Day4 完整记录器重建 Day2 两模式以及 Day3 原创 mask 算例；历史 Day3 source 的模型结果引用其原证据，不声称今天重新跑了旧采样。

## 3. 一个对象的证据如何串起来

[运行入口](../scripts/run_review.py)解码视频、核验首帧 RGB 哈希与提示，再生成候选。原图使用左上角原点的像素坐标，mask 使用原分辨率 RLE。每个对象记录绑定原始组、帧、对象 ID、原图哈希和候选哈希。

RGB 哈希作用于解码后的 RGB24 连续字节；PNG 文件另有文件哈希。二者不能混用：同一像素图可以有不同 PNG 压缩字节。原图用于独立标注，overlay 用于候选审阅，二者分开保存。

[核心契约](../src/embodied_data/review.py)检查 review/annotation 是否对应正确的对象和输入版本。它拒绝重复对象、错图错候选、非法状态、错误尺寸和畸形 RLE。修改模型预测后，旧审核不能无声继承到新预测上。

哈希证明内容绑定，不能证明签名人的身份，更不能证明其真的没有偷看候选。当前是本地研究工具，人的身份与独立性仍靠可信标注流程和记录负责，不是认证系统。

## 4. 定性审核与独立像素标注分别做什么

`review_bundle.json` 保存候选及默认 pending；`reviews.template.json` 是待填写的定性审核表；`annotations.template.json` 是待填写的独立像素标签表。默认模板不是实验完成证据。

审核者可以看 overlay 决定接受、拒绝或不确定并留下说明。这个决定本身不提供逐像素 IoU 真值。像素标注者需要先只看原始 RGB，按统一对象与可见区域定义绘制边界，记录来源、标注人以及是否看过候选。复制候选或 AI 生成标签不能当作独立人工 GT。

可见和部分可见对象要求有效的可见区域 mask；已确认不存在可以有空 mask；完全遮挡、未知和未标注保留独立状态。完全遮挡不自动等于物体不存在，不把它们静默转成空 GT。

源码校验这些声明之间的逻辑一致性，但并不能自动核实人的行为。当前来源审核和独立像素标注尚待真实执行，真实评价结果保持 null。原创小图算例则可以由程序保存解析真值，用于验证评价器数学和排除规则。

## 5. 理解 IoU、Dice 和分母

令候选像素集合为 P，真值为 G。交集 I=|P∩G|，并集 U=|P∪G|：

- IoU=I/U。
- Dice=2I/(|P|+|G|)。
- 像素 TP=I，FP=|P−G|，FN=|G−P|。

例如候选与真值各四个像素、交集两个，IoU=2/6=1/3，Dice=4/8=1/2。这是可手算的测试预期，不从被测函数生成答案。

若二者都为空，IoU 和 Dice 是 0/0。本项目返回 null 并从对应 macro 平均分母排除；另记录正确空预测，不能用大量背景把均值抬高。真值空而预测非空则有 FP，IoU/Dice 为 0。

macro 先算每对象指标再平均；micro 先汇总像素计数再求比。micro 会偏向大物体，两者都不等于 episode 成功率。缺少 GT、遮挡和非独立标签分别计入评价排除项；定性审核的不确定单独记录，不决定独立 GT 的入选。审核决定不能用来挑走难例，也不自动算作通过。源数据仍没有机器人任务成功或物理异常标签，因此不能报告真实异常召回率。

## 6. 自己复跑和填写审核

在仓库根目录使用已验证的 Windows x64 Python 3.14 环境，先建 `.venv`（不存在时），依次运行。每条命令后检查 `$LASTEXITCODE`；输出目录必须是新目录。

```powershell
.\.venv\Scripts\python.exe scripts/setup_day3.py --output reports/runs/my-day4-environment
.\.venv\Scripts\python.exe scripts/fetch_day4_dataset.py --ca-bundle "C:/Program Files/Git/mingw64/etc/ssl/certs/ca-bundle.crt"
.\.venv\Scripts\python.exe scripts/fetch_model.py --output reports/runs/my-day4-model
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py' -v
.\.venv\Scripts\python.exe scripts/run_review.py --mode synthetic --output data/processed/my-day4-synthetic
.\.venv\Scripts\python.exe scripts/run_review.py --mode source --output data/processed/my-day4-source
```

需要独立像素标注时，先打开 source 输出中的 `blind-annotation.html`；它只包含原始 RGB，不含候选内容。定性审核则打开 `local-review.html`。为保证独立像素标注，应先只看 originals，不打开候选 overlay；若已经看过候选，应如实记录，不再声称是未看候选的独立标签。复制 JSON 模板到新文件后填写真实审核/标注；只做了定性审核时不要编造像素 mask。

```powershell
.\.venv\Scripts\python.exe scripts/run_review.py --mode evaluate --bundle data/processed/my-day4-source/review_bundle.json --reviews data/processed/my-day4-source/my-reviews.json --annotations data/processed/my-day4-source/my-annotations.json --output data/processed/my-day4-evaluation
```

评价已有 bundle 不需要重新运行 SAM2；结果写新目录，保存填写输入的哈希。没有标注文件时可省略 `--annotations`，真实分割指标仍为空；没有审核文件时可省略 `--reviews`，保持尚未审核状态。

第一次建议只做一条定性审核：在 `local-review.html` 找到相应 episode/frame，确认红/蓝对象是否正确、边界是否遗漏或串到夹爪、遮挡处是否仍能判断。复制完整 `reviews.template.json`，其余行保持 pending，仅改你实际检查的一行：

| 字段 | 如何填写 |
| --- | --- |
| `record_id`、`binding_sha256`、`schema_version` | 保持原样，绑定的是当前这张图和这份候选 |
| `status` | 实际检查后改为 `completed` |
| `reviewer_id`、`reviewer_kind` | 你使用的审核标识、`human` |
| `verdict` | `accepted`、`rejected` 或 `uncertain`；拿不准就保留不确定 |
| `reviewed_at` | 实际审核时刻的 ISO8601，例如形式 `YYYY-MM-DDTHH:MM:SS+08:00`，不要照抄实验时间 |
| `notes` | 写出看见的具体问题或接受理由，避免只写“很好” |

将新文件作为 `--reviews` 输入即可。完成一行只会增加一条已审核记录，不会把其余 99 条批量通过，也不会产生像素准确率。页面提供 JSON 编辑和下载，当前不包含画笔标注器或身份认证。

独立像素标签使用行优先、从零段开始的 RLE。例如 4×4 小图只有第一行前两像素为前景，表示为 `{"size":[4,4],"counts":[0,2,14]}`，总长度必须为 16。这只是解释编码的原创算例，不是来源标签。来源标签必须在原始 640×480 像素坐标中来自真实标注，不能把这个例子或候选 mask 填进去。对真实图像逐像素制标，后续可接入专用标注工具导入；当前严格接收 RLE JSON 并验证来源声明。

公开仓库只保存版本、必要提示、哈希、聚合结果及原创算例；原视频、来源图像/逐帧mask/审核与独立标注留在 ignored 目录。面试现场可本地展示，但不要直接把整批 ignored 数据 `git add -f`。

## 7. 正式实验与提交怎么对应

[record_day4.py](../scripts/record_day4.py)保存原始 stdout/stderr、退出码、测试数量、源码哈希、输入与产物哈希。带 `--allow-dirty` 的运行是开发证据，会保存当时完整源码快照，不称为干净提交实验。

源码提交 A 推送后，[verify_day4_clone.py](../scripts/verify_day4_clone.py)从 GitHub 新克隆 A、新建环境并重新下载固定输入，直接在干净 clone 上正式执行记录器；比较开发运行产物，核验来源与源码没有变化。新报告产生后会有未跟踪证据文件，不能把“运行前干净”说成“运行后整树仍干净”。结果提交 B 引用 A，不改写原始日志填入 B 的 SHA。

同机同版本逐字节一致只支持这个已验证条件；它不能自动推广到别的操作系统、GPU、依赖或模型版本。完整结果与失败情况以当天实验记录为准。

## 8. 面试时可能怎么追问

**为什么不直接继续做 6D 位姿？** 当前数据缺乏标定、度量深度和独立边界真值。先把候选、审核和标签之间的证据边界做清楚；深度、坐标变换、可观测性和独立 6D 真值是后续独立任务，不能用漂亮叠加图替代。

**同一 episode 的帧随机分到不同 split 有什么问题？** 相邻帧高度相关，可能把同一对象与场景状态泄漏到训练和评价两侧。本项目以原始 episode group 分组，所有派生帧与候选继承该组。不过同任务组之间也可能相关，十集仍不足以说明跨场景泛化。

**为什么 pending 也算实现成果？** 候选与证据工具链可以完整实现并实际测试，人工标签是另一个真实输入。保留未知说明系统没有越过证据边界；把 pending 改成 passed 才会破坏可审计性。

**审核通过是否等于 IoU 达标？** 不等于。定性判断回答候选是否可接受；像素指标回答在已定义的独立标注协议上像素集合是否一致。两者都有适用范围和人的误差。

**100 个对象记录是否等于 100 个独立样本？** 不等于。同集帧与两条轨迹相关。需要报告原始 episode 数、对象记录数、有效 GT 数和 split；不能把帧数当成独立场景数来放大证据。

**如何证明测试不是自己验证自己？** 边界算例使用手算集合；检查错误hash、重复、缺标、空空、非独立标签等反例；正式再做新克隆与不同实现的只读证据审计。这些提高可信度，不等于人审已发生或模型真实准确率已证实。

**这些代码是谁写的？** 本轮由 AI 辅助实现与测试。你应实际阅读、复跑并亲自填写至少一组审核，再能准确讲述自己理解、调试和判断的部分；不要声称未发生的独立手写、训练、标注或业务部署。
