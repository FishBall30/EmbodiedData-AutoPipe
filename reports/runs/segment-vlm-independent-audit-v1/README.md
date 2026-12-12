# 已完成独立审计的原字节归档

本目录是共享`portfolio_delivery/segment_vlm_audit/formal-v1`的原始结果与审计源码副本，不是新执行。原审计绑定证据提交`b353ba960dc4fe4f99e023a7dbaf87f6c9fe1ae8`，实际耗时42.81304750000709秒，无GPU或模型推理；复制时刻与SHA/字节数见[copy_receipt.json](copy_receipt.json)。

[result.json](result.json)独立复算了1,925段→100固定选择→299唯一源图，以及全部100调用的原始token、prompt、源帧映射、严格合同与原生信号一致性。严格有效4/100，96次失败；有效输出8段均not_evaluable。它没有建立语义、动作边界、开闭或接触的独立物理真值。

[audit_segment_vlm.py](audit_segment_vlm.py)与原结果的auditor_sha256一致；它还导入共享交付工具`delivery_evidence`，本归档不是从任意目录直接执行的新入口。原共享代码和工具控制仍保持原身份。此处不运行它、不重新decode视频或加载模型。
