# 2026-12-12：原规划补全的真实交付记录

实际从12月11日晚运行到12月12日；Day8–9是原规划主题，不回填日历。全部新增工程由AI协助完成；本记录不代表用户已亲自掌握、独立人审或完成实机采集。

## 已执行和对应代码

| 代码提交 | 实际阶段 | 原始证据 |
| --- | --- | --- |
| A1 `210fc4b25a7c78c4c34f829538b0f3c2190b4c6e` | 302 tests；全50集准备/感知/跟踪完成，几何读取失败 | [原失败run](../../reports/runs/20261211T234419922058+0800-completion-cpu/run.json) |
| A3 `b466ee0f95ca88ed1a727cfff74524f21165938d` | 304 tests；50次真实CUDA QwenVL，仅3条严格契约通过 | [VLM run](../../reports/runs/20261212T004117479118+0800-completion-vlm_raw/run.json) |
| A4 `2bfe0d7301b99b493289e2cb4e157acc044920f8` | 311 tests；55,000行原生信号生成1,925候选段 | [signal run](../../reports/runs/20261212T004749544494+0800-completion-signal/run.json) |
| A5 `ed0a176a8203aab37ab5eb8e59454c6a3a6be95e` | 315 tests；按A1哈希继承视觉，仅新跑几何 | [恢复run](../../reports/runs/20261212T012628365045+0800-completion-cpu_resume/run.json) |
| 同A5 | 不重复模型的联合分析；250面板/受控编辑/密度覆盖 | [analysis run](../../reports/runs/20261212T012850234309+0800-completion-analysis/run.json) |

各正式阶段均从GitHub新检出固定代码，运行前干净、执行源码不变；显式复用并核验现有锁定环境与缓存，不能称全新环境或重新下载。结果复制后逐文件SHA一致；新reports使执行后目录不再全干净，记录只声明源码未变。

## 真实结果与失败

50集真机来源并非50种场景。55,000帧完整解码，视觉只分析固定250帧，得到1,390张mask；纯传播215个可比帧-类别中26个低一致，缺少coffee独立mask GT，不能把一致性当准确率。

VLM正式各集一次，3/50严格格式通过、47/50失败，未修写或重抽。五维覆盖250行中材质与遮挡全部未知。受控编辑12个case的满召回也不能掩盖FP：原生状态跳变Precision0.5，mask漂移0.2857；自然故障真值仍未知。

原A1在完成昂贵视觉后因BOP旋转GT超门限失败。保持原1e-3门限，A5只恢复几何，7个姿态注释不可评；固定12相邻对中5可评/7排除，ICP收敛0/5。独立BOP的12张留出深度MAE0.3152 m、GT框条件SAM microIoU0.7938不移植为coffee6D成绩。[完整实验表](../experiments/2026-12-12-completion.md)保存具体分母与耗时。

[独立审计](../../reports/runs/completion-evidence-audit/formal-v1/result.json)15/15通过，重新核验Git/原始流/固定资产、源RGB/PTS、mask/BOP像素与固定配对、VLM原始token/结构拒绝、实际编辑、密度和完整状态边界；不重新执行模型。开发失败、下载中断、安装失败及首次VLM围栏失败仍保留。

## 教学、公开和仍需输入

已补齐[原理与运行教程](../completion_walkthrough.md)、[模型笔记](../completion_model_notes.md)、[几何/旋转与数据生态](../geometry_and_data_ecosystem.md)、[夹爪变化和速度极值切分](../signal_segmentation_walkthrough.md)、[基础算法与手算](../day8_day9_algorithms.md)。[EMB-01..11验收表](../../reports/completion_requirement_evidence.json)分别标记已验证实现、独立来源替代、缺输入与人审pending。

仅公开一张预指定development示例的带归属MIT复核面板，其他来源视频/逐帧数组/模型全文/权重均ignored。Coffee的K/米制标定/接触GT、独立语义/mask真值与人工复核仍没有，用户现场算法熟练度也不能由AI实现替代。结果提交将归档这批证据与文档并推送；本文件不写自身提交SHA，最终Git身份由仓库提交及远端记录核验。
