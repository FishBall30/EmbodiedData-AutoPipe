# 测试与验证边界

## 补全阶段

新增资产传输/篡改、真实数据字段接口、受控编辑、线程无关编排、数值几何/ICP退化、DINO密度组隔离、严格语义JSON、来源采样receipt和Windows进程树所有权测试。`test_interview_algorithms.py`用手算/穷举oracle覆盖原规划基础算法，不只断言程序返回成功。新克隆CPU阶段A1实际执行302项；后续版本以各自原始unittest日志计数，不把不同版本数量合并。

`test_bounded_process.py`会创建自己的短时子进程，验证正常stdout、超时父子孙终止、自己额外创建的无关进程仍存活、嵌套Job以及Assign失败时挂起子进程未执行。它不发送信号给已有用户进程。其余测试中的模型fixture只验证接口/规则，不能被表述为真实Grounding/SAM/Depth/Qwen精度；真实模型调用另外保存在正式阶段证据中。

新增`test_geometry_completion_contract.py`用明确模型桩检验无效→有效的相邻帧双端排除、不桥接，以及深度/mask独立继续；它不是实际模型精度。A5干净恢复实际315项测试通过。独立审计脚本位于 `reports/runs/completion-evidence-audit/audit.py`，读取真实产物、原始源和Git blobs重新计算分母/公式，不调用项目模型、检测器或metric实现，也不重跑昂贵推理；[实际完整审计](../reports/runs/completion-evidence-audit/formal-v1/result.json)15/15通过，包含失败父运行和继承产物核验。

## Day 2 历史测试

已实现字段/时间质检、原创异常基准、来源适配和 CLI 测试。完整原理与复现步骤见 [Day 2 教学](../docs/day2_walkthrough.md)，运行入口见 [scripts/README.md](../scripts/README.md)。

| 测试文件 | 首轮记录的方法数 | 主要验证对象 |
| --- | --- | --- |
| [test_quality.py](test_quality.py) | 34 | 严格 metadata、无效测量、秒/毫秒、阈值边界、相邻比较复位、未知与缺失、来源隔离、输入不变 |
| [test_benchmark.py](test_benchmark.py) | 21 | 实际注入编辑、独立真值、父数据保护、group/split、哈希、弱扰动漏报、case 级混淆计数与零分母 |
| [test_adapter.py](test_adapter.py) | 8 | 来源解析与规范化边界、适配器输入及文件验证 |
| [test_cli.py](test_cli.py) | 6 | 命令行成功/失败、输出保护、来源输出边界、复现相关行为 |

数字是已记录版本中的测试方法数量，不是质量保证等级，也不包括每个方法内部的所有参数子例。后续代码改变后，以对应运行日志的实际数量为准。

## 如何运行

完整测试在项目根目录使用已准备好的环境执行：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py' -v
```

来源适配测试需要已安装的 PyArrow/PyAV；已核验轮子版本与哈希见 [day2.lock.txt](../requirements/day2.lock.txt)。锁定目标为 CPython 3.14 / Windows x86-64，不能无验证地外推到其他 Python/平台。

单独运行质量规则测试可使用：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_quality.py' -v
```

每次检查退出码和标准错误中的 unittest 总结。失败、跳过、超时或缺依赖应分别报告，不能仅以“命令启动了”认定通过。`scripts/check_scaffold.py` 另做文件/模板/链接检查，不计入算法测试。

## 已执行的首轮开发验证

[20261206T120027371750+0800-day2](../reports/runs/20261206T120027371750+0800-day2/run.json) 记录了六个步骤，均退出 0；[测试原始输出](../reports/runs/20261206T120027371750+0800-day2/tests.stderr.txt) 显示 **69 个测试通过**。

该次同时执行了来源与 synthetic 流水线，并各自在新目录独立重建，产物文件哈希一致。来源记录为三个**仿真** episode，每集 500 帧，确实完成 RGB 解码；synthetic 为 78 个 case，其中测试 split 为 26 个。视频解码和实际数据集切片运行是额外集成证据，不能与只检查 Python 单元行为混为一谈。

这次运行的 `working_tree_clean=false`，源码快照已归档；它是开发验证，不能写作已经完成干净源码提交复现。之后的正式运行应保留新的 run_id、源码 SHA 和独立结果，不覆盖本次记录。

## 测试有意保留的限制

- 弱时间扰动在默认阈值下应出现 `TIME_GAP` FN；测试验证这一限制，不要求所有注入异常都被检出。
- 同一 case 的同类型多条告警只记一次；无正例或无预测正例时，相应指标为 `null` 并带原因。
- 长静止和回退恢复动作不自动算作坏轨迹；状态是未完全确定物理单位的向量，未验证物理速度、加速度、jerk 或末端 XYZ。
- 声明存在度量深度、标定或 mask 也不会使尚未实现的模块通过；几何和 mask 检查保持 `not_evaluable`。
- 原创合成标签与来源数据的未知异常真值分开。没有真实异常标签，不报告真实异常 Precision/Recall。
- 没有执行 SAM、VLM、深度推理、6D 位姿或机器人控制验证；三个来源 episode 与受控合成基准不能证明跨场景泛化。

## 干净提交与全新克隆确认

[正式实验](../docs/experiments/20261206T121040690143+0800-day2.md)绑定源码 `240556a4d8bd648ddb24a8ed90ea3219d8df7cd8`：69 项测试、两个模式独立重建与全新克隆重新下载复现均通过。原开发记录仍保留，未覆盖。

## Day 3 新增检查

新增 mask_quality 手算/边界测试、独立mask注入计数与CLI集成测试。覆盖RLE、像素中心/半开bbox、IoU、实际时间速度、空mask、身份不一致、阈值等号、数值非有限/溢出、输入不变、输出禁止覆盖、来源公开边界与错误提示。

常规测试不下载数据/模型，不用Mock成功冒充SAM推理。真实SAM2的加载、完整权重、视频记忆传播、输出维度/有限值与独立重建由正式来源运行单独证明。具体实际测试数以归档日志为准。

## Day 4 复核与评价

新增 [核心契约和指标测试](test_review.py)、[CLI流水线测试](test_review_pipeline.py) 和 [扩展来源测试](test_day4_source.py)。重点为内容哈希绑定、重复/错图/错候选拒绝、人工独立性声明门禁、缺标与遮挡排除、空空分母、手算 IoU/Dice、输出保护及不再次推理的 evaluate 模式。全测试数量以当天原始日志为准；模型真实推理另外由完整实验运行，单元桩不充当模型效果。

## Day 5

`test_depth_backend.py` 覆盖固定模型身份、离线加载、RGB 和原尺寸输出边界；`test_geometry.py` 用手算 oracle 检查尺度/K契约、反投影、投影、无效值、空云与指标；`test_depth_quality.py` 覆盖边缘方向、容差、边界无绕回与零分母；`test_depth_pipeline.py` 覆盖输出拒绝覆盖、配置、候选篡改和原创基准。真实预训练模型运行由记录器单独保存，不把 mock 测试当成真实模型推理。
