# 真实机器人数据与视觉模型：从下载到可查证据

先读 [冻结协议](completion_scope.md)，再看本教程。实际结果与失败见[补全实验记录](experiments/2026-12-12-completion.md)；本文解释接口、方法与复现步骤。旧 Day2–5 的仿真证据继续有效，不能通过改名称变成真实机器人结果。模型原理见[五模型笔记](completion_model_notes.md)，K/SE(3)、四元数双覆盖、6DoF与6D旋转表示及数据生态见[几何与数据生态](geometry_and_data_ecosystem.md)。

## 1. 搞清楚这次到底处理什么

coffee 是第三方实际采集的公开 ALOHA 数据，共50集、55,000帧；我们下载高位相机，读取完整14维状态/动作，实际解码视频并核对PTS。视觉部分仅每集5帧，共250帧。采样间隔约5.5秒，无法恢复中间每一个接触或动作边界。官方实际元数据为LeRobot v3.0，解析器不照抄数据卡里的旧v2.0示例。

`coffee_source.py` 的工作是验证来源、事件长度、相机尺寸、时间偏移、帧ID和RGB哈希；不是产生“正确动作标签”。原始episode整体切分30/10/10，注入版继承父episode。先分组后派生，才能避免同一录像的相近帧出现在开发和测试两侧。

几何是另外一个数据来源：BOP TUD-L 3个scene、各6张固定图片，前2张校准、后4张留出。它有K、传感器深度、可见mask和模型到相机位姿。**不能把这个来源的几何成绩写成coffee的6D成绩。** 数据和模型许可分别见 [第三方声明](../THIRD_PARTY_NOTICES.md)。

## 2. 固定资产和环境

`completion_assets.json` 固定仓库revision、文件大小及官方LFS SHA/Git blob。获取器只允许官方主机与可信CA，校验每段Content-Range、最终大小和官方哈希。中断的partial留存，只有已完成且重新核验过的chunk能复用；重试有界，不关闭TLS，不把缓存复用写成新下载。

CPU视觉继续使用Day3精确环境，GPU VLM使用独立 `.venv-vlm`，避免修改旧运行依赖。VLM环境锁保留torch2.11.0+cu128及其完整传递依赖。torchvision0.26.0的实际已安装版本带`+cpu`，图像预处理与本次Qwen路径使用它；不能由此声称torchvision CUDA算子已验证。`pip check`、版本和导入探针均保存，但导入成功不等于模型推理成功。

新的CPU模型wrapper用float32、4个intra-op线程、1个interop线程；这是development输入上的实际资源probe后选定，不修改历史单线程后端。线程数和模型种子写入metadata，不能把多任务竞争下的一次耗时当硬件隔离基准。

常规重建命令，输出目录必须是新的：

```powershell
.venv/Scripts/python.exe -B scripts/fetch_completion_parallel.py --resources coffee tudl grounding dinov2 --workers 4 --deadline-seconds 14400 --output reports/runs/assets-cpu-example
.venv/Scripts/python.exe -B scripts/fetch_completion_parallel.py --resources qwen_vl --workers 8 --deadline-seconds 28800 --output reports/runs/assets-vlm-example
.venv/Scripts/python.exe -B scripts/setup_vlm.py --output reports/runs/vlm-environment-example
```

已有本机官方CUDA wheel可显式传 `--torch-wheel <wheel路径>`，仍必须匹配锁定大小/SHA。环境已存在时默认拒绝；只有提供真实失败receipt的 `--resume-from` 才恢复，不能覆盖旧日志。Qwen2.5-VL-3B为Qwen Research License研究/评价范围；不能把仓库原创代码MIT许可证套用到模型权重。

## 3. 自动检测如何接入真实SAM2

`GroundingDetector.detect` 把RGB和固定文本交给本地GroundingDINO，取模型框/分数/文本标签，裁边并做类别内NMS。阈值在执行前固定，没有看到测试效果后再挑最好阈值。低分缺检是真实结果。

`BoxSam2Tracker.track_boxes` 用真实检测框初始化独立Sam2Video memory session，再传播到该区间后续采样帧。同一方向按0–2、2–4、端点4分段；反向按4–2、2–0、端点0。重检出现的新类别可以加入，重检缺失会记录回退来源。每类最多一个高分实例，无法保证两只夹爪都被覆盖或同类实例始终一致。

双向IoU低于0.30只是复核候选。0/2/4两方向都使用检测框，是提示锚点；1/3才是传播帧。报告分别计数，避免重复提示带来的高一致性掩盖漂移。重检框与旧mask框IoU<0.10也只是漂移候选，没有人工mask时源分割准确率为null。

```powershell
.venv/Scripts/python.exe -B scripts/prepare_coffee.py --output data/processed/my-coffee-samples
.venv/Scripts/python.exe -B scripts/run_coffee_vision.py --stage perception --samples-dir data/processed/my-coffee-samples --output data/processed/my-coffee-perception
.venv/Scripts/python.exe -B scripts/run_coffee_vision.py --stage tracking --samples-dir data/processed/my-coffee-samples --perception-dir data/processed/my-coffee-perception --output data/processed/my-coffee-tracking
```

首次接口学习可加 `--episodes 1`，它属于固定development组。该命令只证明一个真实clip调用，不可报告成全50集；最终正式运行不加该参数。

## 4. 深度、米制几何和独立GT评价

Depth Anything输出相对深度。对TUD-L每个scene只用头两张传感器深度拟合 `1/Z=a*d+b`，其中d是原模型输出。校准像素按固定stride20抽取，后四张**不再拟合**。逆深度非正位置记无效，报告有效GT覆盖率；MAE/RMSE/AbsRel只在双方有效像素上计算，不能只报误差而隐藏覆盖率。

这不是“一个尺度点解决全部歧义”：仿射逆深度包含a和b两个参数；校准关系还可能不能跨场景泛化。不同scene分别校准，在小固定切片上评价，不冒充零样本米制深度。

SAM独立精度实验使用数据集可见bbox作为提示，对比数据集可见mask，统计TP/FP/FN/TN、IoU。它是**给定GT框的条件分割**，和coffee自动检测链不是同一个难度。不能把条件IoU当自动检测端到端准确率。

传感器深度+数据集可见mask反投影成米制点云，再做PCA盒和ICP。GT mask是oracle条件，未使用GT姿态初始化ICP；GT R/t只在估计后计算误差。第一对heldout位姿使用calibration前帧，其余对两端均heldout。保留原始旋转注释hash、小舍入修正幅度、ICP残差/对应数/收敛状态和独立姿态误差。对称性没有校正，不能直接和BOP官方指标比较。

完整实验实际发现7个姿态注释超出原`1e-3`门限，导致第一次几何读取失败。恢复保持同一门限和固定12对；任一端无效即not_evaluable，不跨无效帧配对。最终5对可评、7对排除，5对都未满足本实现收敛停止条件，误差是最终有限估计的描述，不能说“成功恢复5个位姿”。深度和分割仍对12张留出图独立评价，不能因为某帧姿态无效把它们一起择优删除。详细失败与复用契约见[几何恢复说明](completion_geometry_recovery.md)。

```powershell
.venv/Scripts/python.exe -B scripts/run_geometry_completion.py --output data/processed/my-tudl-geometry
```

公式和手算见 [算法教程](day8_day9_algorithms.md)。coffee没有K/米制深度/FK标定，仍不给它输出虚假的米制点云、碰撞或6D标签。

## 5. VLM JSON是什么，不是什么

`QwenVisualAnnotator` 真正加载固定Qwen2.5-VL-3B，五张图各带其实际episode时间文字，经官方processor/chat template输入；这不是伪造原50FPS视频。CUDA BF16、确定性贪心解码、固定token/pixel上限，不调用API、不用预写模板答案。

输出严格包含scene、objects、segments、relations。对象证据帧必须在0..4；动作段有起止采样帧，引用对象必须存在。重复JSON键、越界、非法类别、截断和非JSON均保留为失败，无自动补写。保存原始文本、生成token、输入RGB哈希、时间、显存与解析状态。JSON有效率只能说明格式合规，不说明语义正确或任务成功。

只对VLM声称“夹爪在变化”的时间段，用原生状态第6/13通道的范围作候选一致性检查。未校准绝对开闭单位，不能验证“握紧”“成功拿起”或接触力。人审模板所有格子先为pending。

```powershell
.venv-vlm/Scripts/python.exe -B scripts/run_coffee_vlm.py --samples-dir data/processed/my-coffee-samples --output data/processed/my-coffee-vlm --device cuda
.venv/Scripts/python.exe -B scripts/analyze_coffee.py --samples-dir data/processed/my-coffee-samples --perception-dir data/processed/my-coffee-perception --tracking-dir data/processed/my-coffee-tracking --vlm-dir data/processed/my-coffee-vlm --output data/processed/my-coffee-analysis
```

GPU运行需要先与并行项目协调资源，下载完成不代表GPU自动获准占用。分析生成的250张拼图及HTML在ignored本地：RGB、候选mask、相对深度、语义/复核信息。BOP另有米制深度与PCA轴图。三维不可用处明确写出原因，而不是画一个看似合理的假点云。

## 6. 异常、价值和多样性怎样验收

速度用真实dt，二次/三次差分分别给加速度/jerk。coffee原生状态单位未知，因此这些是描述性原生单位导数，不是末端m/s。长静止可能是等待或恢复动作，原数据始终保留。平面距离只在有米制点/平面时有定义；负侧点不必然代表穿透，二维重叠不证明接触。

DINOv2真实CLS为384维并L2归一化，development 30集×5帧拟合k=5近邻密度。开发参考距离排除同episode所有帧；测试距离只查开发参考。95%开发分位以上标记低密度复核候选。价值分数固定组合新颖度、轨迹方向熵、恢复候选，是人工定义的复核优先级，未训练成成功概率。

47/50次VLM没有通过严格结构契约，因此这些集的恢复证据不可用。实现把恢复分量记0并另设`recovery_candidate_available=false`；0不证明没有恢复动作，分数也没有在不同缺失模式之间校准。完整原生状态另通过[夹爪变化与速度极值教程](signal_segmentation_walkthrough.md)自动生成边界候选，未知单位与语义GT限制仍保留。

固定10个test原集中的2个做五类注入，每种编辑产生独立副本和前后hash。case×type混淆矩阵评价“此次编辑是否识别”，不评价自然物理故障；未编辑控制上的报警可成为编辑识别FP，但原片是否自然异常仍未知。mask缺失时漂移注入不可评，必须报告排除数。异常标签来自实际编辑，不从检测器输出反推。

五维矩阵是阶段、对象/材质、位置、遮挡、光照。来源既可能是模型候选，也可能是像素亮度代理；未知显式计数。50集只有同一个任务和机位，不能说覆盖全部机器人场景。长尾建议是下次采集/复核计划，不是本轮已经补齐的样本。

## 7. 多阶段证据如何串起来

昂贵CPU阶段、GPU原始生成和最终聚合分开运行。GPU阶段可仅消费CPU阶段**已完成prepare**的样本manifest/源hash/冻结配置，不要求CPU视觉全部结束；receipt明确写`completed_prepare_only`和当时父run状态，不能说整个CPU run完成。聚合阶段必须同时验证完整CPU与VLM两份已完成run的全部产物hash，并核对它们使用同一批RGB字节。每阶段都有明确代码提交和干净源码起点；若修复后代码变了，使用新提交、新run，不覆盖旧失败。

```powershell
$codeA = git rev-parse HEAD
.venv/Scripts/python.exe -B scripts/verify_completion_clone.py --phase cpu --code-commit $codeA --output reports/runs/completion-clean-cpu-example
# prepare完成且GPU窗口获准后，用CPU clone里真实run路径；该父run可以仍在perception/tracking。
.venv/Scripts/python.exe -B scripts/verify_completion_clone.py --phase vlm_raw --code-commit $codeA --sample-run artifacts/实际CPU克隆/reports/runs/实际CPU运行目录/run.json --vlm-python .venv-vlm/Scripts/python.exe --output reports/runs/completion-clean-vlm-example
# 两份正式结果都完成并复制回主仓后，聚合不再运行模型。
.venv/Scripts/python.exe -B scripts/verify_completion_clone.py --phase analysis --code-commit $codeA --input-run reports/runs/实际CPU运行目录/run.json --vlm-run reports/runs/实际VLM运行目录/run.json --output reports/runs/completion-clean-analysis-example
```

这里验证的是新GitHub代码克隆，**复用显式记录的环境和已核验数据/模型缓存**，不能写成新环境或重新下载。wrapper记录clone HEAD、干净前态、复制前后hash、命令、解释器、原始stdout/stderr、退出码、实际时间。完成后新reports使工作树不再全干净，这是正常新增证据；“源码未变”必须另行验证。

本次A1感知/跟踪全部完成后几何失败，后来以A5的`cpu_resume`只恢复几何；分析绑定的是A5恢复run，其中前三阶段逐项注明原A1的`inherited_from`。原A1的failed记录不改，新A5也不冒称自己重新跑过50集视觉。具体可执行恢复命令见[恢复说明](completion_geometry_recovery.md)。原生信号分割另有独立A4和run，最终审计将这些不同身份逐一核对。

原始第三方视频、mask数组、深度、点云、特征、模型全文与权重留在ignored目录。公开聚合、配置、来源hash、失败日志和审计；另按来源MIT许可公开一张预指定development episode1/frame0的带归属复核面板，明确候选和human pending，不挑最好测试图。结果提交B记录代码A，不把B自己的hash写进自身文件形成循环。之后push并核对远端SHA。真正错误失败不能删掉再假装一次成功。

## 8. 面试追问：据实回答

1. **为什么50集不是50个场景？** 同任务、机位、采集系统；数量是episode分母，环境多样性仍窄。
2. **250帧能叫全帧跟踪吗？** 不能。五帧稀疏传播只能分析被采样证据，不能确定中间细节。
3. **Grounding与SAM各做什么？** 前者由文本给框/标签，后者由提示分割与传播；标签错误会传递，不因mask精细就变正确。
4. **正反向一致就准确吗？** 不成立，两个方向可共同错；锚点与传播帧分开，独立精度来自另行标注的BOP条件实验。
5. **为什么不直接把relative当米？** 缺尺度与偏移约束，反投影单位无依据；BOP先校准再留出评价。
6. **ICP用了GT吗？** 初始化无GT姿态，但点云用了传感器深度与GT可见mask，必须称条件oracle-mask配准。
7. **ICP收敛是不是位姿正确？** 不是，局部极值和对称仍可错，独立R/t误差必须一起看。
8. **VLM JSON有效率是不是任务成功率？** 不是；没有独立成功标签或人审，语义准确率为null。
9. **为什么低密度不删除？** 它可能是稀有恢复样本，先复核；规则优先级不等同质量真值。
10. **注入召回代表真实故障召回吗？** 不代表，只对固定编辑分布成立，真实自然故障没有真值。
11. **如何避免test污染？** 原episode分组、阈值预冻结、开发密度只用development，test输出不用于调参。
12. **怎么看代码是不是实际跑过？** 指向代码SHA、clean-clone receipt、source manifest、原始流、退出码、模型资产hash与独立复算；同时主动说明仍pending的人工/标定工作。
