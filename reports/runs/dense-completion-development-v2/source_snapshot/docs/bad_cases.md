# 失败案例

## Day 5：实际发现与修复边界

- **嵌套 attention 配置未继承。** 真实 [首次深度冒烟](../reports/runs/day5-depth-assets/inference-smoke-v1/run.json) 在权重加载后失败：Transformers 4.57.6 的 DPT 顶层 eager 设置未传播给 DINOv2 backbone。显式配置两层后，[第二次冒烟](../reports/runs/day5-depth-assets/inference-smoke-v2/result.json) 完成真实 forward；全模块 eager 检查保留，没有删除失败门禁。
- **浮点 oracle 使用了精确相等。** 几何质心出现 `2.0000000000000004`，与手算 2 的精确比较失败。只把这个比较改为 `atol=1e-12, rtol=0`；计算公式不改。原始工具返回的 [转录记录](../reports/runs/day5-geometry-development/README.md) 明确区分了转录和未捕获的原始 stdout/stderr。
- **极端有限数导致派生统计溢出。** `[[-1e308,1e308]]` 的朴素 min/max 与 `[[1e308,1e308]]` 的中位数产生 NaN/Inf；混合布尔输入也被隐式转换。采用先缩放再计算并拒绝布尔混入，加入回归检查。[实际探针转录](../reports/runs/day5-quality-development/README.md) 保留修复前现象；本轮真实 float32 模型数据没有触发该边界。
- **图像复查不能代替真值。** AI 实际查看开发运行 ep0/frame0 的四面板：小红/蓝目标在相对深度图中的边界不突出，这是待复核现象，未据此认定深度错误或调整阈值。人工审核与独立深度真值仍缺失，不能报告来源准确率。
- **HTTP 错误响应未释放。** 开发全测通过但保留 ResourceWarning，定位到旧 Day4 下载测试的 HTTPError 延迟回收。两个下载器在异常分支显式 close，保持原重试规则；补充 404/503 关闭与失败记录检查。[修复后定向验证](../reports/runs/day5-resource-fix/run.json) 共 34 项通过，启用 `-W error::ResourceWarning`，无资源警告。[最终代码的正式新克隆测试](../reports/runs/20261211T214541170568+0800-day5/tests.stderr.txt) 共 245 项通过，原始日志没有 ResourceWarning。

Day 2 已有规则质检的漏报证据；Day 3 增加真实 SAM 视频推理的接口故障、合成 mask 漏报和待复核候选。程序执行成功、异常全部检出与分割准确是不同结论。

新增案例时记录：case_id、来源 run_id、代码 SHA、输入/数据版本、预期行为、实际输出、复现命令、已确认原因或待验证假设、修复与复验结果。保留原始失败证据，不用重跑成功覆盖第一次失败。

## Day 2：弱时间间隔扰动未检出

- 来源：[首轮开发运行](../reports/runs/20261206T120027371750+0800-day2/run.json)，代码基线 `855ce558a202a664b8e6707eb9d717c305b1a874` 加该目录 `source_snapshot` 的实际未提交源码；不能把基线 SHA 单独说成实现版本。
- case 类型：`subthreshold_gap`，六个 parent 各一个版本，test 中两个；具体 ID、编辑位置、输入/输出哈希和标签见该运行 `synthetic/injection_manifest.jsonl`，检测见 `synthetic/predictions.jsonl`。
- 操作：10 FPS 的正常周期为 0.1 秒，后缀表格与 RGB 时间共同增加 0.02 秒，边界 `dt=0.12` 秒。独立标签为 `TIME_GAP`，语义是“已注入时间间隔扰动”，不是机器人发生物理故障。
- 实际：固定检测阈值约 0.15 秒，因此没有 `TIME_GAP` 告警。test 任意告警 TP=20、FP=0、FN=2、TN=4；test 的 TIME_GAP 类型 TP=4、FP=0、FN=2、TN=20，召回率 4/6。
- 已确认原因：检测阈值刻意留有容差，弱扰动不跨阈值。不是输入未修改，也不是标签由检测器导出；测试会核验注入差异、阈值边界及 FN。
- 处理：保留该局限，不为追求 100% 事后调整标签或测试阈值。未来若需要检测更弱偏差，应先定义领域容差与独立人工标签，在开发/验证范围选规则，再用新测试数据验证误报代价。
- 复现：按环境说明安装后，执行 `python scripts/run_pipeline.py --mode synthetic --output data/processed/new-case-review`（使用项目虚拟环境的 Python，输出目录须不存在）。

## Day 2：无法评估不等于失败或通过

来源缺少深度、内外参与 mask，当前也未实现对应检查，报告保留 `not_evaluable`；不会把缺字段填成“几何正常”。材质、光照、遮挡信息未知，覆盖统计保留未知计数。来源 validation=0，不可据此开展来源验证集参数选择。

首次安装、下载与开发运行都成功结束，没有观察到需要伪造补充的运行崩溃。单位测试中的坏 JSON、非法参数、损坏视频等是有意构造的防护案例，与真实运行失败记录分开。

正式确认：[干净运行](../reports/runs/20261206T121040690143+0800-day2/run.json)在代码 A `240556a4d8bd648ddb24a8ed90ea3219d8df7cd8` 上复现同样漏报，测试集 case 为 synthetic-parent-004:subthreshold_gap, synthetic-parent-007:subthreshold_gap。全新克隆结果也一致。

## Day 2 交付检查：检查路径过宽导致失败状态

正式运行后更新结果文档，交付检查使用 `git diff HEAD -- src scripts ...` 判断算法是否改变，误将刻意更新的 `scripts/README.md` 算作算法代码修改。此步骤返回失败，但当次骨架/113 个文档链接检查通过，未发生算法测试失败。

保留 `reports/runs/day2-delivery-check/run.json` 和 `diagnosis.json`。随后精确选择 src/scripts/tests 下的 Python 文件及配置、依赖锁和原创 fixture，共 15 个文件，与 A 的 Git blob 逐一比较 SHA-256，全部一致；再次文档检查通过，记录在 `reports/runs/day2-delivery-check-corrected/run.json`。未覆盖第一次记录或为了通过检查修改算法。

## Day 3：三个实际接口问题与四次失败冒烟

以下是 2026-12-07 真实加载官方固定 SAM 2.1 tiny、在 CPU 上处理 development episode 0 的帧 0/40/80 时遇到的失败，不是故意构造的负对照。模型 revision 为 `de431c4043854a71d8101e17995dfe596bf101a5`，实际实现是 Transformers 4.57.6 的视频接口。每次日志分别保留脚本/后端/模型清单哈希、实际时间和退出码；v1–v4 退出 1，v5 退出 0。

| 问题 | 实际证据 | 处理与结论 |
| --- | --- | --- |
| 传播接口不接受参数 | [v1 stderr](../reports/runs/day3-environment/sam2-smoke-v1/stderr.txt)：`propagate_in_video_iterator()` 拒绝 `show_progress_bar` | 按锁定版本的真实签名调用，移除不存在的关键字；不能从其他版本或示例猜 API |
| 读取不存在的返回字段 | [v2 stderr](../reports/runs/day3-environment/sam2-smoke-v2/stderr.txt)：`Sam2VideoSegmentationOutput` 没有 `object_ids` | 从实际 session 读取对象 ID，并与保存的预期顺序和 mask 形状核对；输出对象并不包含想当然的全部字段 |
| 可变列表别名破坏预期 ID | [v3 stderr](../reports/runs/day3-environment/sam2-smoke-v3/stderr.txt)先触发通用输出检查；[v4 stderr](../reports/runs/day3-environment/sam2-smoke-v4/stderr.txt)细化为 `actual_ids=[1,2]`、`expected_ids=[]` | 实际 mask 形状为 `[2,1,480,640]` 且 logits 有限；问题是调用方的预期列表被清空，不是这次证据证明了模型丢对象或输出 NaN |

第三类问题的已核验根因：处理器把传入的 `obj_ids` 列表直接存入 `inference_session.obj_with_new_inputs`，后续模型前向按对象执行 `remove`。调用方若把自己的预期 `ids` 原对象传进去，模型处理后自己的参照列表也会改变。当前 [后端](../src/embodied_data/sam2_backend.py)传入 `list(ids)`，让待处理列表与调用方预期独立，再核对 `session.obj_ids`、样本序号、对象数量、形状和有限值。不能用删掉校验来掩盖这个问题。

[v1](../reports/runs/day3-environment/sam2-smoke-v1/run.json)、[v2](../reports/runs/day3-environment/sam2-smoke-v2/run.json)、[v3](../reports/runs/day3-environment/sam2-smoke-v3/run.json)、[v4](../reports/runs/day3-environment/sam2-smoke-v4/run.json)失败记录均保留。[v5](../reports/runs/day3-environment/sam2-smoke-v5/run.json)修复后完成 3 帧、6 个 mask，见[实际输出](../reports/runs/day3-environment/sam2-smoke-v5/stdout.txt)。随后完整[开发归档](../reports/runs/20261207T111046136039+0800-day3/run.json)也通过，不能把后来的成功覆盖为“从未失败”。

这类修复证明接口与状态关联按本次契约工作。对象 ID 集合正确仍不能证明视觉语义身份始终正确，程序校验无法替代逐帧观察或独立像素标注。

## Day 3：面积恰为阈值的独立注入保留 FN

来源为 [开发运行 synthetic 汇总](../reports/runs/20261207T111046136039+0800-day3/synthetic.summary.json)。该次 `working_tree_clean=false`，实际源码由基线 `8f3dcc90f6fbe2a6be3cbce1aca67769982b18bb` 加同目录 `source_snapshot` 标识；不能只用旧 HEAD 描述 Day 3 实现。

六个原创 parent 各生成十种二值 mask case，共 60 例、每 split 20 例。`unknown_time` 每 split 两例的真值为未知，不计入混淆矩阵，也不当作正常负例。其余每 split 18 例按 case/告警类型归账，重复帧告警只计一次。

`subthreshold_area_burst` 将中心矩形从 4×4 改为 8×8，前景面积 16→64，独立标签为 `area_change`。相邻面积比为 `max(A1,A2)/min(A1,A2)=4`，而预先固定规则是严格 `ratio > 4`，因此不告警。每 split 两个这样的 case 都作为 FN 保留；不是输入没改，也不是后来删掉真值以提高指标。

实际测试 split 的任意告警 TP=10、FP=0、FN=2、TN=6，Precision=10/10=100%，Recall=10/12=83.33%；`area_change` 类型为 TP=4、FP=0、FN=2、TN=12，Recall=4/6=66.67%。原始 [cases](../reports/runs/20261207T111046136039+0800-day3/synthetic/cases.jsonl)与[predictions](../reports/runs/20261207T111046136039+0800-day3/synthetic/predictions.jsonl)可复算。case 使用重复的原创分析图形，不是 18 个独立真实机器人异常，更不是 SAM 分割准确率。

处理：保留严格阈值与首轮负结果，不用来源 test 或合成最终 test 反调阈值。若后续需要更灵敏的复核规则，应先说明实际复核成本和标签定义，在新的开发/验证协议中选择，再独立评价。

## Day 3：七个相邻 IoU 候选尚未取得错误真值

[完整开发来源汇总](../reports/runs/20261207T111046136039+0800-day3/source.summary.json)实际处理三集各 13 个采样帧，共 39 帧、78 个对象 mask；每集两条轨迹有 24 个有效相邻比较，共 72 个。`low_adjacent_iou` 共 7 条，episode 0/1/2 分别为 4/2/1；empty/small/area-change/high-speed/overlap 五项告警均为 0。六个初始提示点都被对应候选包含，只支持“满足给定正点”，不支持整体边界正确。

七条记录触发的是相邻候选 IoU 严格小于 0.05，**不能写成七个已确认跟踪错误、七次真实异常或物理碰撞**。名义间隔 0.8 秒的稀疏采样下，正常位移、可见区域变化、遮挡与分割漂移都可能造成低 IoU；当前证据不能逐条确定原因。其他规则为零也不意味着这些候选已经通过人工审核。

本地 `data/processed/20261207T111046136039+0800-day3/source/` 保留逐帧质量记录、mask、叠加图及 `review-sheet.png` / `review.template.json`，不进入公开数据副本。`human_review_status=pending`，没有像素 GT，`source_mask_accuracy` 与 `source_anomaly_recall` 为 null。下一步由用户按对象定义逐条复核并记录不确定项；AI 已看提示或摘要不能冒充用户审核。

以上计数先在带快照的开发运行获得，随后已由[全新克隆正式运行](../reports/runs/day3-clean-clone/run.json)确认：代码 A `bebd108853c017f64794257c9fd87ed8c8596964`，123 tests 通过，Day3 的 59 个产物逐字节一致。此前本段“仍在进行”的文字是归档后的陈旧状态，Day4 对照既有正式证据纠正；没有改写原始运行日志。

## Day 4：扩大稀疏采样后的21条复核提示

[开发完整汇总](../reports/runs/20261207T165552221549+0800-day4/source.summary.json)记录50帧100个mask，21条low_adjacent_iou，其余规则0。采样由0.8秒变为名义2.4秒，真实位移、可见区域变化、遮挡和跟踪错误都可能影响相邻IoU；不能把数量增加叫模型退步，也不能把21条直接当真错。100条review/annotation均pending，缺GT的来源像素指标保持null。

人工给synthetic图标注时曾可省略时间；开发运行结束后的审查发现这个契约边界，在代码A中收紧并新增既有测试的子例，保留修复前开发快照与修复后的测试证据。本轮解析synthetic算例不是人工标签，因此对应算例不伪造标注时刻；实际来源也没有虚构人审。
