# 从稀疏关键帧补到逐帧追踪与信号段语义桥接

这是在 `cf9f571` 已归档的 250 帧视觉、50 次 VLM 和 1,925 个信号候选段之后新增的独立阶段。旧结果与失败原样保留。新增代码通过 CPU 合同测试不代表已跑完 55,000 帧或新的 VLM；真实执行以本阶段记录器的 `run.json`、原始流和模型产物为准。

## 先分清三个索引

每集有 1,100 个源帧，50 集共享同一个 MP4。全局解码索引为 `episode_id * 1100 + frame_id`；相机视频 PTS 与 `video_start_s + episode_timestamp_s` 对齐，容差沿用原来源契约 0.002 秒。新 `dense_source.py` 从头遍历完整视频并检查全部 PTS，不用“第几张采样图”冒充源视频帧号。模型块内部的 `sample_index` 只用于该块输出回映射。

逐帧处理拆成每集 22 个不重叠的连续 50 帧块，共 1,100 块。每个源帧只属于一个块；每块首帧和末帧各运行一次真实 GroundingDINO。没有检测到某个类别时，记录 `missing`，不复制上次框凑 mask。每方向最多保留每类别最高分的一个候选，因此不能声称识别了左右两只夹爪。

## 双向追踪与真实候选 ID

每块使用两个新 SAM2 视频会话：正向由首帧框初始化，反向由末帧框初始化。反向模型输出须映射回原源帧顺序后再算同帧 mask IoU。最多进行 110,000 个 frame-direction 的 SAM 推理；如果一侧所有类别都缺检测，该方向没有 SAM 调用，但每源帧/类别/方向仍写明确的缺失条目。结果须同时报告覆盖帧数、实际模型帧方向数和非空/空/缺失 mask 数。

有三种不同 ID：

- `candidate_class_id` 是本集的类别候选槽，不是跟踪结果。
- `sam_clip_object_id` 和 `clip_track_id` 绑定实际 SAM 会话的提示对象；后者包含块、方向与模型对象编号。
- `track_id` 是跨相邻块的候选轨迹编号。正反向分别维护：前块末帧 mask 与当前块首帧同类 mask 的 IoU 至少 0.1 才沿用编号，否则新建轨迹；缺失则断开关联。保存两侧原 mask、实际 IoU、前编号和新编号，可以独立复算。

0.1 门限沿用既有重新检测告警数值并在运行前冻结，它是工程关联启发式，没有独立身份 GT。块内 SAM 记忆在 50 帧之后重置，块间靠显式 IoU 关联，不能叫完整 22 秒单会话记忆。双向一致也只是两条估计的一致性，不能当独立像素准确率。

新后端继续使用已校验的 SAM2 tiny 权重和 Transformers 4.57.6 接口，CUDA SAM 参数为 BF16，GroundingDINO 为 FP32，eager attention；视频与推理状态存 CPU，vision cache 上限为 1。旧 CPU 后端没有改写。接口参考 [Transformers SAM2 Video 文档](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/sam2_video)，实际安装版本和模型加载信息由运行日志记录。CUDA 支持与峰值显存必须由 development 探针验证，不能由导入成功推断。

## 信号分段真正连接到 VLM

`prepare_segment_keyframes.py` 先核验旧 signal 正式 run 的已提交原始字节与全部输出哈希，再为所有 1,925 个候选段建立来源清单。每段记录起点、中间、终点的原始帧号；很短的段可能让起点和中间相同，实际图片去重，保留角色映射和去重数。内部分段采用 `[start,end)`，所观察的 end 是下一段起点的边界帧，不能把它说成前一段内部已发生的动作。

在模型推理之前，每集按 `SHA256(seed:episode:segment_index:start:end)` 最小的最多两段选取，预计共 100 个调用。选择不读取 VLM 输出、动作标签或效果，test 集不参与阈值/提示修改。全部段都有 bounds/source manifest；只有预选段抽真实起/中/止 RGB 与 PTS 输入模型。未选段明确是“本次未由 VLM 标注”，不能把 100/1,925 写成全段语义完成。

`run_segment_vlm.py` 逐张复核 PNG 文件 SHA、解码 RGB SHA、实际请求 RGB SHA、原始源帧号及时间戳，再使用相同严格 Qwen2.5-VL 输出契约。保存原始文本、token、结束原因、输入图哈希和解析错误；没有去围栏、补字段或按成功率重试。模型输出的 0..2 帧索引再显式映射到真实源视频帧/时间。来源时间正确仍不证明动作、物体关系或开闭语义正确。

## 长任务中断后如何恢复

每个完整 50 帧块、每次完整 VLM 调用都是一个原子完成单元。先保存原始产物，再写 `complete.json` 的文件 SHA 清单；未写完的 `.writing` 或没有完成标记的单元不能当成功。JSON 通过临时文件、flush/fsync、原子替换落盘。

`--resume-from` 使用一个新的输出目录，拒绝原 owner PID 仍活跃、模型/配置/代码身份不同、产物哈希变化、出现非连续完成前缀的情况。它逐字节复制原定顺序的完整前缀，保留源失败目录；仅从下一未完成单元继续，不因模型输出无效而重跑。保存下来的失败 JSON 也属于完整调用结果。Dense 复用时仍重新解码核对源 RGB/PTS，并从最后 mask 和真实 ID 状态恢复边界关联；不从一串固定类别名凭空接轨。

原实验的已完成运行目录不会被覆盖。恢复运行报告区分继承块/调用数、真正新执行数量、原有耗时与本次耗时。进程生命周期使用 Windows Job Object，只终止自己拥有的子进程；长运行应由主调度器以隐藏进程启动，避免对话工具中断破坏已经完成的前缀。

## 执行顺序与命令

以下是接口说明；GPU 由主调度器串行分配，不能和 AgentPostTrain 抢显存。输出路径必须为新的名字。先运行 CPU 检查、提交代码 A，再生成真实帧选择清单，提交准备结果 B；随后使用 committed prepare receipt 跑 GPU 阶段。

```powershell
.venv/Scripts/python.exe -B scripts/record_dense_completion.py --phase controls --output reports/runs/my-dense-controls
.venv/Scripts/python.exe -B scripts/record_dense_completion.py --phase prepare --signal-run reports/runs/20261212T004749544494+0800-completion-signal/run.json --output reports/runs/my-segment-prepare
# 准备结果提交后，GPU 空闲时：
.venv/Scripts/python.exe -B scripts/record_dense_completion.py --phase dense_probe --gpu-python .venv-vlm/Scripts/python.exe --output reports/runs/my-dense-probe
.venv/Scripts/python.exe -B scripts/record_dense_completion.py --phase dense --gpu-python .venv-vlm/Scripts/python.exe --output reports/runs/my-dense-formal
.venv/Scripts/python.exe -B scripts/record_dense_completion.py --phase vlm_probe --gpu-python .venv-vlm/Scripts/python.exe --prepare-run reports/runs/my-segment-prepare/run.json --output reports/runs/my-segment-vlm-probe
.venv/Scripts/python.exe -B scripts/record_dense_completion.py --phase vlm --gpu-python .venv-vlm/Scripts/python.exe --prepare-run reports/runs/my-segment-prepare/run.json --output reports/runs/my-segment-vlm-formal
```

`dense_probe` 固定最小 development 集的前两块；`vlm_probe` 固定最小 development 集已选中的第一段。探针只测资源/接口；正式样本不根据探针输出挑选。若需要因真实运行问题修代码，保留失败、提交新 A、重新绑定身份；不能让不同源码的阶段沿用一个版本声明。

面试常见追问：**55,000 帧都成功分割了吗？** 回答处理覆盖与 mask 质量的两个分母，空/缺失不算非空成功。**为什么固定类别名不是 track ID？** 类别槽固定，轨迹编号取决于实际 SAM 对象与边界关联，不同分支可能断开。**分块会不会丢长期记忆？** 会，所以明确报告每块新会话、关联门限与 fragment 数，没有伪装长期视频记忆。**100 段能证明全部动作正确吗？** 不能，只证明这些预定源帧实际喂入模型；语义正确性仍缺独立标注。**中断后为什么不只重跑失败结果？** 基础设施中断按原定前缀恢复，模型输出失败本身就是结果，不能按效果筛选重试。
