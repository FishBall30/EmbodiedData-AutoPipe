# 固定示例渲染器的真实CPU检查

本次绑定代码A `a57f5648489227f6a6d6a8446de784390e50b311`，工作区干净、运行前后源字节不变。只运行8项renderer控制、历史prepare/模型receipt及本地产物校验、旧probe的CPU重绘，以及“probe不可当正式dense”的负控制。没有模型推理，没有重跑342项全套测试，也没有55,000帧结果或正式面板。

- `targeted_tests.stderr.txt`：实际8 tests OK；其中缺少VLM的argparse错误是预期负控制原文。
- `historical_compatibility.json`：原prepare产物完整哈希认证，denseprobe/VLMprobe/formal100的算法源码31项和config各自仍与当前字节一致。旧producer提交保持原身份，不要求等于新HEAD。
- `actual_probe_redraw.*`、`preview_observation.json`：固定episode1/segment1/frame23重绘，原图仍留ignored artifacts；绝不挪为正式全量图。预览内1/100 VLM是历史探针的范围，不否认单独formal100已有4/100严格有效结果。
- `probe_as_formal_negative.*`：实际退出1，错误`completed clean unchanged permitted stage required`，没有创建正式图目录。`run.json`中的passed=true表示符合该负控制预期，不是把模型失败改称模型成功。

`record_integration.py`是执行时的记录器原始源码副本；原执行位置在ignored `artifacts/dense-reporting-work/`，不是从本归档目录直接运行的入口。当前工具入口和未来完整运行命令见[展示与启动交接](../../../docs/dense_reporting_and_launch.md)。历史raw/探针未改，GPU未占用。
