# 从夹爪变化与速度极值生成边界候选

这是对原题库“按夹爪开合状态变化与速度极值自动切分原子动作边界”的独立补充阶段。它使用完整 50 集的 55,000 行原生状态和真实时间戳，**不把五张 VLM 关键帧当成完整运动信号**。实现见 [signal_segmentation.py](../src/embodied_data/signal_segmentation.py)，配置见 [signal_segmentation.json](../configs/signal_segmentation.json)。真实运行结果应以完成的 `completion-signal/run.json` 为准；本文的手算不是实测指标。

源 schema 的 6/13 通道名为左右 gripper，但其物理单位、开闭标定、接触与原子动作真值均未知。因此输出是“夹爪数值开始/停止变化”和“关节速度局部极值”产生的**边界候选**。不能给 0/1 随意贴上闭合/打开标签，也不能声称抓取成功或动作分割准确率。

每个通道分别算 `abs((x[i+1]-x[i])/(t[i+1]-t[i]))`，不把单位未确认的 14 个通道混成 XYZ 速度。只用固定 development 30 组，各通道非零速度的 90% 分位作为 high，low=0.25×high；常量通道阈值不可评，不能凭测试值重新拟合。保存拟合组数、区间数、标准化输入字节 SHA。阈值是预先冻结的统计规则，不是从动作 GT 优化得到的物理阈值。

夹爪用滞回状态：低活动→速度达到 high 时记变化开始，已活动→速度低于 low 时记变化停止。源第一段已经活动时标记左截断，结束仍在活动时标记右截断，不假造此前动作开始或此后动作完成。关节通道使用局部最大/最小速度；最大值需达到 high，最小值需低于 low 且相邻至少一个达到 high。平台选第一个满足严格左侧条件的点，避免同一平台重复记数。

例如时间 `[0,1,3,4,6]`，夹爪值 `[0,0,4,4,4]`，区间速度是 `[0,2,0,0]`。若 high=2、low=0.5，变化开始候选位于 t=1，停止位于 t=3。另一关节 `[0,1,7,8,8]` 的速度是 `[1,3,1,0]`，局部最大区间右端也是 t=3。合并同一时刻的理由后，边界为 `[0,1,3,6]`。注意实际 dt=2 的中间区间没有误当 dt=1；这些分段仍没有 `grasp/move` 等真值标签。

按时间先后合并间隔不足 0.25 秒的候选，保留所有贡献事件索引，始终保留原始起止时刻。各段按 `[start,end)` 解释，末段包含源终点；不能把共享端点重复当两份独立数据。最短间距只是减少抖动的工程规则，仍可能过分割/漏分割，恢复与静止片段都保留，原件不删除。

开发运行与正式运行分开：

```powershell
.venv/Scripts/python.exe -B -m unittest discover -s tests -p test_signal_segmentation.py -v
.venv/Scripts/python.exe -B scripts/run_signal_segmentation.py --output data/processed/my-signal-boundaries
# 先将代码提交并 push；在干净的新克隆中正式运行 signal 阶段：
.venv/Scripts/python.exe -B scripts/verify_completion_clone.py --phase signal --code-commit <完整代码提交SHA> --output reports/runs/my-signal-clone
```

`my-signal-boundaries` 和 `my-signal-clone` 必须尚不存在。原先正在运行的 CPU A1 与 VLM A3 克隆不修改；这个新增阶段独立记录提交、实际命令、测试、原始流、退出码和数据哈希。逐事件候选及源轨迹只放 ignored 本地；公开分组总数、拟合统计、来源和哈希。

面试时应能解释：为何状态量不能当末端位置？为什么高低阈值滞回比单阈值少抖动？为什么开发组常量通道在测试上不能重新拟合？局部最小速度是否等于动作结束？为何边界合并的时间尺度会改变分段数？如果没有独立边界标注，能汇报哪些指标、不能汇报哪些准确率？答案应指向具体规则、手算测试及真实记录，而不是把候选名字当作真实动作标签。
