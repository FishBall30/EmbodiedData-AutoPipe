# Day 2 质检配置

当前可执行配置为 [day2.json](day2.json)，由 `scripts/run_pipeline.py` 读取；完整推导见 [Day 2 教学](../docs/day2_walkthrough.md)。它是字段/时间规则配置，不是训练超参数或物理控制限值。

```json
{
  "gap_factor": 1.5,
  "alignment_tolerance_s": 0.002
}
```

| 字段 | 默认值与单位 | 校验与作用 |
| --- | --- | --- |
| `gap_factor` | 1.5，无量纲 | 有限数值，范围 `(1, 100]`；时间差大于 `gap_factor / nominal_fps + 1e-9` 秒时告警 |
| `alignment_tolerance_s` | 0.002 秒 | 有限数值，范围 `[0, 10]`；RGB 与表格时间差绝对值大于该值加 `1e-9` 秒时告警 |

配置必须恰好包含这两个字段；缺失、多余字段、布尔值冒充数值及非有限数值均拒绝。时间单位由 episode 的 `timestamp_unit` 声明，秒和毫秒先统一换算再比较；`alignment_tolerance_s` 始终以秒计。

在来源数据名义 50 FPS 下，默认时间间隔阈值约为 0.03 秒；在 synthetic 的 10 FPS 下约为 0.15 秒。参数相同不代表秒数阈值相同。原始时间无效时断开相邻比较，不跨缺失段制造连续性。

## 哪些设置不在这个文件里

- 来源 dataset/revision、文件清单和预期哈希位于 [aloha_source.json](../data/manifests/aloha_source.json)。
- 原创 synthetic parent 位于 [episodes.json](../data/samples/episodes.json)；注入修改与真值由 [benchmark.py](../src/embodied_data/benchmark.py) 明确记录。
- group 切分默认种子为 `20261206`，按哈希桶选择 split；本阶段没有随机抽样或可配置训练模型。
- 模式、输入路径、输出路径和执行超时通过 [脚本参数](../scripts/README.md) 传入。依赖锁定见 [day2.lock.txt](../requirements/day2.lock.txt)。

## 修改与结果留证

新阈值应另存有明确名称的 JSON，通过 `--config` 指定；先记录修改依据、用途与预期行为，再运行并保留配置哈希。不要观察最终测试指标后调整阈值，却仍把同一测试称为独立确认。

例如，`subthreshold_gap` 在 10 FPS 下制造 0.12 秒间隔，低于默认约 0.15 秒阈值，因此保留 `TIME_GAP` 漏报。将 `gap_factor` 改为 1.1 会改变预测，不能改变已有注入数据或真值；测试中的这一对比用于验证标签独立性，不代表应采用更低阈值。

[首轮开发记录](../reports/runs/20261206T120027371750+0800-day2/run.json) 使用了当前默认配置并归档实际输出。它标记为非干净工作区运行；后续正式结果应引用对应源码提交与配置哈希，而不是沿用旧运行成绩。

## Day 3 模型与质检配置

[day3.json](day3.json)固定每段视频的原帧索引0、40、…、480，共13帧；视频传播只覆盖这份稀疏序列，时间采用原始解码PTS。规则阈值预先固定：最小面积4像素；相邻非空面积比max/min严格大于4；相邻IoU严格小于0.05；质心速度严格大于0.5图像对角线/秒；对象间IoU严格大于0.2。恰等于阈值不触发对应严格比较。规则仅提示复核。

[day3_source_prompts.json](day3_source_prompts.json)保存可复现所需的少量初始提示点和观察来源。坐标仅限原始640×480 RGB像素坐标，x向右、y向下。红色/蓝色对象是外观描述，来自AI辅助查看初始帧；人工核验状态为pending，不是人类像素真值，不是VLM输出。固定提示的测试组推理属于带提示任务，不宣称无人提示的对象发现。

## Day 4 复核协议

[day4.json](day4.json) 和 [day4_source_prompts.json](day4_source_prompts.json) 固定连续十集、每集原帧 0/120/240/360/480；首帧提示额外绑定 decoded RGB24 字节哈希。规则仍用于复核提示；采样不同，不将告警数与 Day3 直接比较效果。原 Day2/3 配置保持历史含义。

## Day 5

[day5.json](day5.json) 冻结十集五帧、两个方向边缘阈值 0.08 和 1 像素 Chebyshev 邻域。阈值用于图像复核，不代表真实异常判据；不对测试输出调参。源几何缺条件保持 unavailable。
