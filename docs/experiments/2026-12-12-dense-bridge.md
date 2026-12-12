# 2026-12-12：逐帧追踪与信号关键帧桥接

这轮补全针对原规划的两个具体子项：每个源视频帧的 Mask/追踪记录，以及信号自动分段后将真实起、中、止图像输入 VLM。此前的 250 帧稀疏模型实验、50 次固定五帧 VLM、BOP 条件几何实验保持各自身份，不改写为本次运行。

## 当前已执行的步骤

代码 A1 为 `7bdb80c71f71326db8cb381eb624b1139730763b`；A2 为 `0fcdbef5e527cbd019f9742123767e494dbdae56`。A2 增加逐有效模型段的原生信号一致性、准确的 2..3 图输入身份、已提交的中断观察锚、恢复篡改负控制，以及 CUDA/GPU 元数据。342 项 CPU 单元测试实际通过：[原始运行记录](../../reports/runs/dense-completion-development-v3/run.json)、[原始 stderr](../../reports/runs/dense-completion-development-v3/tests.stderr.txt)。其中模型接口测试使用明确的假后端，不能证明权重推理已完成。

| 实际 CPU 准备 | 绑定代码 | 结果 | 记录器耗时 |
| --- | --- | --- | --- |
| [prepare v1](../../reports/runs/dense-segment-prepare-v1/run.json) | A1 | 50 集、1,925 段、100 个固定选择、299 张去重图像 | 40.926 秒 |
| [prepare v2](../../reports/runs/dense-segment-prepare-v2/run.json) | A2 | 同样的段选择与源图；新增冻结信号检查配置 | 38.879 秒 |

两次均从完整 55,000 帧视频实际遍历并核验 PTS。299 张图片保存在 ignored 本地输出；公开全部 1,925 段的界限、选择规则、所选源帧/实际时间戳/像素与 PNG 哈希。v2 的 [公开计划](../../reports/runs/dense-segment-prepare-v2/segment_plan.json) 将用于新 VLM 运行。v1、v2 不是两个独立数据集，也不构成模型重复实验。

v2 结束后的[字节审计](../../reports/runs/dense-segment-prepare-v2/source_git_byte_audit.json)发现 README 工作树为 CRLF，而 Git blob 为 LF；全部可执行源码、配置和实际输入均与 A2 一致，运行期间源码未变。随后只将本地 README 规范为 Git 的 LF。观察文件保留了当时拟再运行的计划；后续复核判定文档换行不影响算法结果，**没有启动 prepare v3**，继续使用已完整保留的 v2 输出。未来正式模型运行前核对整个源清单与 Git blob，避免将这种文档差异遗漏为完全逐字节一致。

## 冻结的模型范围与尚未运行部分

全量分割计划为 50 集 × 1,100 帧，每 50 帧独立块，共 1,100 块；每块两端检测、两个独立方向 SAM 会话。最大 110,000 是帧×方向输出数，不是内部神经网络 forward 次数。每个源帧 × 3 个候选类别 × 2 个方向都记录非空预测、空预测或缺失；缺失不会补造 Mask。实际 clip 对象 ID 和跨块候选轨迹关联分别保存，IoU 阈值固定 0.1，低 IoU/缺失会断开轨迹。

VLM 计划按预先固定的哈希规则每集最多取两段，最多 100 次实际调用；它只覆盖 100/1,925 个信号候选段。每段去重后输入 2..3 张真实边界图像，模型输出映射回源视频帧。只有有效 `changing` 候选能与完整原生信号区间的通道 6/13 范围做阈值 0.1 的一致性检查；开闭、接触等物理真值仍不可评。格式失败、没有模型段、信号不足和未知状态保留各自分母。

固定 development episode 1 的前两块已实际运行 [CUDA 探针](../../reports/runs/dense-gpu-probe-v1/run.json)，绑定干净代码 `f87cfa83f335db13263e46a84b90c23fa142ed28`。记录器耗时 81.737 秒，两块模型及后处理分别 19.604/18.322 秒；推理阶段峰值 allocated 2,170,684,928 字节、reserved 4,800,380,928 字节。100 个源帧形成 600 条帧×类别×方向记录，其中 400 个非空预测、200 条缺失、0 个空预测；两个方向可比 100 个候选，50 个低于冻结 0.3 门限。7 个新轨迹片段、1 次相邻块关联和4个缺检测方向类别条目都保留，不把一致性当作准确率。

模型进程及记录器已全部退出，Windows Job 清理成功；[退出后观察](../../reports/runs/dense-gpu-probe-v1/postflight.json)保存进程与显卡归还证据、154个源文件的 Git 字节核验。按两个 development 块的实测均值外推1,100块约5.79小时，只是估计。**55,000帧正式运行仍未执行**；GPU与其他项目串行，全量结果不从探针外推。失败和中断保留，恢复须先提交停止后观察，只继承原定连续完整前缀。

后续[1次VLM探针](../../reports/runs/segment-vlm-probe-v1/run.json)已实际运行，严格合同0/1：原文本是完整可解析JSON，但relation中的table未列入objects，不能简称JSON语法错误。之后使用原冻结选择与提示完成[正式100次VLM](../../reports/runs/segment-vlm-formal-v1/run.json)，源码提交`377dd9ac32b0e31d444c2fa46e219ce74d1e4647`，证据提交`b353ba960dc4fe4f99e023a7dbaf87f6c9fe1ae8`。100次均EOS结束，22,596个生成token，严格合同4/100有效，96次schema/引用/合同失败，没有按效果修复或重试；8个有效模型段均not_evaluable。实际generate合计1,386.741秒，记录器1,468.768秒。后半变慢没有同期遥测解释，不能归因为输出变长或显存变化。

全部100段均输入三张图，共300次图引用；299唯一源图来自跨段共享边界，不是某一调用少一张。新结果覆盖100/1,925个预选段，未选1,825段没有本次VLM标注；旧50次固定五帧实验继续单列。预先固定的episode1/segment1/frame23展示与CPU渲染/门禁见[后处理交接](../dense_reporting_and_launch.md)，正式面板仍等待完整dense结果。

已有[独立CPU复算原始结果](../../reports/runs/segment-vlm-independent-audit-v1/result.json)现按原字节归档，原运行42.813秒，未再次执行。它逐调用复核原始token、prompt、图像/源帧、严格合同及信号计数，没有建立人工语义准确率。[需求映射](../../reports/completion_requirement_evidence.json)的EMB-05已将新桥接子项更新为实际本地替代运行，单列signal_bridge_denominators；旧50调用和其余条目保持原身份。将来完整dense需要的实际字段见[更新合同](../dense_final_update_fields.md)。

实现步骤、命令与面试追问见[逐步教程](../dense_completion_walkthrough.md)。独立像素 GT、真实人工复核、coffee 物理标定仍需要真实输入，本轮不会自动补写为已完成。
