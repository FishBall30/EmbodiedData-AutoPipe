# 完整dense结束后的映射与面板字段

这是待真实55,000帧结果出现后的更新合同，不是结果模板；当前没有填入任何全量模型数字。不得从100帧探针线性放大计数或将raw数组存在当成阶段成功。

| 必须取得的实际字段 | 来源与核验 | 最终用途 |
|---|---|---|
| run身份、code_commit、exit_code、clean/source_unchanged、所有raw SHA | 新`reports/runs/<实际full>/run.json`及已提交Git B | 绑定EMB-01/02新增dense运行，与旧稀疏A5分开 |
| source/config/model身份、50集范围、blocks和source_frames | 实际`dense.summary.json`和execution_identity；独立核每个源帧恰一份 | 目标55,000源帧/1,100块仅为验收范围，不预填为实际值 |
| mask_predicted_nonempty / predicted_empty / missing | 每源帧×3类×2方向记录，核三者总和 | 若完整范围实际通过，总分母应为330,000；非空数与质量必须另报 |
| sam_frame_direction_outputs / sam_video_sessions / detection_calls | 实际summary计数及每块日志 | 帧×方向输出不是神经网络forward次数；无候选会使session/输出不足理论上限，不补假预测 |
| 双向可比分母、low_consistency_candidates及比较类型 | 逐帧同类真实Mask复算，保留null | IoU是两方向一致性，不是像素准确率；空/缺失不当完美匹配 |
| boundary_*关联数、clip对象ID、轨迹fragment与缺失 | 每块block.json、相邻块首末Mask与冻结IoU门限 | 候选类槽、SAM clip ID、跨块track ID分开，断轨不强行永久同ID |
| 新执行/恢复块、进程身份、耗时、显存及清理 | 实际完整run、recovery和postflight | 继承前缀不计为新推理；未知exit保留，不伪造成功或时长 |
| 所选development源帧、RGB/PNG/Mask SHA、实际PTS | 固定prepare-v2与full block原始产物 | 保持episode1/segment1/frame15/23/31，中帧23展示；不得按效果换图 |

重检测只在每个50帧块的首末源图进行，用来确定各方向active候选。类别若仅出现在块中间且两端都漏检，当前算法不能发现；不存在块内每帧重新检测新类别。全帧输出覆盖不解除这个能力边界。

全量B归档后，才用[固定renderer](../scripts/render_dense_bridge.py)同时读取完整dense、prepare-v2及已完成formal100 VLM，生成新正式面板并实际查看。原250帧多层面板、18张条件BOP图、100帧探针及失败示例保持原身份；新图不会补出coffee不存在的metric depth或独立GT。AI图像阅读不签署真人mask验收。

EMB-05现在已有单独的100调用证据：4/100严格有效、96合同失败、8段全not_evaluable；旧3/50仍在原denominators中。后续不把两者合并成7/150，也不再重复这些调用。EMB-02完整覆盖子项必须等full真实结束再改状态；其顶层human_pending保留。全局42项和三页PDF由负责人根据最终提交更新；跨仓固定GitHub链接要等实际公开提交存在再填写，私人原规划不发布。
