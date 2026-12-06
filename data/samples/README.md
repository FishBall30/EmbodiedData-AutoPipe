# 原创合成样例与公开边界

[episodes.json](episodes.json)保存 Day 2 的 6 个原创合成 parent，`source_type=synthetic`、`source_revision=original-synthetic-v1`。development、validation、test 各 2 个原始组；派生 case 保持 parent 的 group/split，不能将同源帧或异常副本随机拆到不同集合。

- 每个 parent 使用 10 fps、秒级时间戳，以及 2 维、`unitless` 的 state/action。这些数值不是机器人末端 XYZ 或物理测量。
- `rgb_valid`、`rgb_timestamp` 是规则构造的接口测试字段，**没有对应的真实 RGB 图像或视频**。它们只验证缺失值、时间对齐与报告逻辑。
- 合成基准每个 parent 生成 13 个 case，共 78 个；包括正常、恢复动作、字段/时间异常和阈值以下扰动，不应称为 13 类真实故障。
- 真值来自保存的注入清单。公开的生成输入、清单、逐 case 预测和结果只支持该受控分布；不存在真实异常召回率结论。

本目录不放 ALOHA 下载数据、源视频帧、源 state/action 向量或源逐帧转换结果。它们分别留在被忽略的 `data/raw/` 与 `data/processed/`；公开仓库只保留固定来源与哈希、必要摘要以及上述原创合成内容。

来源版本、真实仿真切片的边界与重建约定见 [数据说明](../README.md)。首轮开发运行见 [实际记录](../../reports/runs/20261206T120027371750+0800-day2/run.json)，不要把模板、未运行的模型或规划中的标注当作结果。
