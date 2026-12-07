# 失败案例

本项目尚无业务模型运行记录；Day 2 已有规则质检的漏报证据。程序执行成功与异常全部检出是两个不同结论。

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
