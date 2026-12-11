# Day 5：把相对深度、度量几何和证据分清楚

本阶段日期为 2026-12-11，范围见 [Day5 scope](day5_scope.md)。今天把真实冻结模型接到已有 RGB／SAM 候选之后，并用独立合成算例验证几何程序。源数据仍是 ALOHA 仿真；“真实推理”指实际加载权重并执行 forward，不表示真实机器人采集，也不表示预测已经有精度保证。正式结果见 [实验索引](experiments/README.md)，以下协议数量和手算结果不充当运行成绩。

## 1. 先画清两条证据路径

```mermaid
flowchart TD
    A[固定来源 RGB 与真实 PTS] --> B[冻结 Depth Anything V2 Small]
    B --> C[原尺寸相对浮点数组及 hash]
    C --> D[相对统计与边缘复核线索]
    E[历史 Day4 SAM 候选及绑定] --> D
    D --> F[本地 RGB / mask / relative / edge 四面板]
    G[原创米制平面与已知 K] --> H[反投影 / 投影 / 手算误差对照]
    H --> I[合成 PLY 与几何图]
    A --> J[源无 K 和米制深度：物理指标 null]
```

源路径沿用十集，每集原帧 `[0,120,240,360,480]`，共 50 帧与 100 个对象候选。它是名义间隔 2.4 秒的稀疏单帧推理，实际时间取 PTS。没有覆盖全部 5000 帧，也没有新增独立场景。development／validation／test 仍为 6／1／3 个原始组，旧 test 已被查看，不能包装为全新盲测。

`run_depth.py` 校验整套 Day4 source 产物是否与历史正式记录一致，再核对本次解码帧的 RGB hash／PTS；不接受临时改过的 mask 候选。源、模型、配置和候选在运行前后都要保持一致。

## 2. 模型到底输出什么

使用官方 [Small 模型固定数据卡](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/blob/5426e4f0f36572d16453bbda7a8389317b1bef99/README.md)，revision `5426e4f0f36572d16453bbda7a8389317b1bef99`，Apache-2.0。模型是 DINOv2 骨干与 DPT 解码头；本仓使用其冻结推理结果，不重做作者的训练。

[Depth Anything V2 原文 v2](https://arxiv.org/html/2406.09414v2#S5.SS2) §5.2 明确基础模型预测具有仿射不确定性的逆深度，§7.3 的米制模型需另行微调。因此 `relative_depth` 不能直接写成米：输出方向按逆深度理解为较大值对应模型预测的较近处，但每个像素的相对关系也可能预测错误。这里只说明模型输出语义，没有验证源图上的真实远近关系。

一种用于解释歧义的理想化关系是 $d=a/Z+b$：$d$ 为相对输出，$Z$ 为真实米制光轴深度，$a,b$ 未知。这不是本项目拟合出的校准式。直接把 $d$、$1/d$ 或归一化颜色当成米都没有依据；一个尺度锚点也不必然能同时确定两个未知量，更不能消除逐像素预测误差。本轮没有拟合尺度、偏置或跨帧对齐。

[后端](../src/embodied_data/depth_backend.py) 固定 Transformers 4.57.6、torch 2.14.1+cpu、CPU float32、单线程和 eager，严格检查 checkpoint 完整加载。输入为原始 uint8 RGB，processor 与模型只读本地固定资产。模型在 eval、无梯度模式执行，输出用 bicubic、`align_corners=False` 恢复到原 RGB 的 H×W，再保存 float32 数组；没有输出 min/max 归一化或米制转换。

双三次插值可能产生有限负值。相对数组保留这些值并统计 `negative_pixels`／`zero_pixels`，不把它们剪裁成“合法米数”。相对值为零也不表示物体距离相机零米；NaN／Inf 则是推理数值异常，应明确失败。展示采用每帧 min/max，常数图归一化为零图；这个展示零值不能被误读为预测了零距离，不同帧相同颜色也不保证同一距离。

## 3. 怎样才有资格做反投影

假设已经有与图像配准、经过必要去畸变处理的米制光轴深度 $Z>0$，并有匹配分辨率的内参

$$
K=\begin{bmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{bmatrix}.
$$

其中 $f_x,f_y,c_x,c_y$ 的单位是像素。针孔投影给出 $u=f_xX/Z+c_x$、$v=f_yY/Z+c_y$，直接移项得到

$$
X=\frac{u-c_x}{f_x}Z,\qquad Y=\frac{v-c_y}{f_y}Z,\qquad
\begin{bmatrix}X\\Y\\Z\end{bmatrix}=ZK^{-1}\begin{bmatrix}u\\v\\1\end{bmatrix}.
$$

这是对无畸变 pinhole 方程的代数反解，前提不是“已经生成一张深度色图”。投影模型及内参随图像尺寸变化的要求来自 [OpenCV 4.13.0 相机模型说明](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html)。如果裁剪、缩放或改变像素中心约定，必须同步变换 K；本模块不会自动修正这些输入。

[geometry.py](../src/embodied_data/geometry.py) 采用光学相机坐标：X 向右、Y 向下、Z 向前，长度单位米；这与 [ROS REP 103 的 optical 约定](https://raw.githubusercontent.com/ros-infrastructure/rep/master/rep-0103.rst)一致。它显式要求 `integer_center`：数组第 0 行、第 0 列的像素中心为 `(u,v)=(0,0)`。Day3 mask 的图像区域／质心使用 `x+0.5,y+0.5` 约定；若要互相传入坐标，必须转换坐标与内参，不能直接混用。今天没有把旧 mask 质心作为几何坐标输入。

光轴 Z 与沿视线的欧氏距离也不同。若传感器提供的是射线长度 $r$，应先按单位方向计算 $r\mathbf q/\|\mathbf q\|$，其中 $\mathbf q=K^{-1}[u,v,1]^\mathsf T$；本接口不接受把它直接冒充 Z。相机坐标点云本身不需要外参，转换到世界／机器人坐标才需要正确方向的 R、t。源数据连 K 和米制深度都没有，所以本轮源点云不可用，不能靠猜焦距绕过前提。

## 4. 用能手算的几何真值检验程序

原创合成例固定 3×3 图，$f_x=f_y=2$、$c_x=c_y=1$，每个像素 $Z=2$ 米。因此中心 `(1,1)` 是 `(0,0,2)`，右中 `(2,1)` 是 `(1,0,2)`，左上 `(0,0)` 是 `(-1,-1,2)`。九点必须全部落在 $Z=2$ 平面，再投影回原九个像素。预期坐标由手算字面量给出，不用同一反投影函数生成“标准答案”。

`synthetic-plane.ply` 和 `synthetic-geometry.png` 展示的是这个原创九点算例，不是从 ALOHA 估出来的点云。可导出一份 PLY 证明文件格式可用，不能据此证明真实物体的形状或位姿准确。

误差算例另给独立合成真值 `[2,2,4,8]` 米、预测 `[1,4,5,0]` 米。末项零按无效预测排除，因此共同有效像素是 3 个，真值有效像素是 4 个；覆盖率 $3/4$ 必须与误差一起报告。有效绝对误差为 `[1,2,1]`，手算得到

$$
\mathrm{MAE}=\frac43\ \mathrm m,\quad
\mathrm{RMSE}=\sqrt{2}\ \mathrm m,\quad
\mathrm{AbsRel}=\frac{1/2+2/2+1/4}{3}=\frac7{12}.
$$

这些值是检验算法的预期，不是来源数据的深度成绩。误差 API 不自动拟合尺度或对齐真值；`independent` 声明需要真实来源支持，JSON 字段本身不能证明传感器准确。

## 5. 空、无效和未知分别怎样记录

| 情况 | 本轮处理与含义 |
| --- | --- |
| 相对输出中的有限负值／零 | 保留原值与计数；没有米制含义。 |
| 度量深度中的有限负值 | 拒绝输入，包括 mask 外的负值；不能靠 mask 掩盖不合法契约。 |
| 度量深度中的 0、NaN、正负 Inf | 排除并分别统计；`valid_depth_pixels`、`selected_pixels` 和实际 `point_count` 不能互相替代。 |
| 空 mask／没有有效点 | 点数为 0，但质心、边界和平均深度为 null，不制造原点上的物体。相对 mask 统计同样保留 `pixels=0` 与 null 分位数。 |
| 没有独立米制真值 | 误差是 `not_evaluable`／null，不是 0；本轮 source 的 `source_metric_depth_accuracy` 为 null。 |
| 有真值但没有共同有效像素 | 分母为 0，误差为 null，记录排除原因与有效率；不能宣称零误差。 |
| 原图中看不到目标或发生遮挡 | mask 为空只说明候选为空，不能自动判定物体不存在、抓取失败或真值为空。需要独立标注。 |

严格区分这些状态，可以避免“模型什么也没输出却得到完美误差”的假结果。源的物理指标 null 与合成误差已知并不矛盾：它们的输入证据不同。

## 6. 四面板和边缘诊断能说明什么

每张本地 `*.panel.png` 包含原 RGB、两个 SAM 候选叠图、相对深度色图、RGB／深度边缘。标题标明原 episode、frame 和实际 PTS；来源是 simulation，mask 的人审仍 pending。原始浮点值另存 `*.relative.npy`，后续分析不能从彩色图反推。

[depth_quality.py](../src/embodied_data/depth_quality.py) 对 RGB 三通道均值除以 255，对相对深度做每帧 min/max；两者取水平／垂直前向差分，绝对差达到 0.08 形成边缘。差分锚在左／上像素，无环绕边界。固定 1 像素方形邻域容差，分别计算“深度边缘靠近 RGB 边缘的个数／深度边缘个数”和反向比例；二者不是同一分母。汇总先累加像素数再相除，不是每帧比例简单平均。某方向无边缘时，该方向比例为 null。

纹理、阴影、反光会产生 RGB 边缘而没有几何深度跳变；平滑曲面、低纹理或遮挡可能产生另一种不一致。因此它是图像空间复核线索，不能命名为深度 precision／recall，也不能据此删除 episode。mask 内相对中位数、四分位数仍是模型输出统计，没有变成物体真实距离。

源 `report.html` 保存聚合说明；详细 RGB、mask、相对数组和四面板只放 ignored 的 `data/processed`。人审与像素 GT 沿用 [Day4 人工入口](day4_walkthrough.md)，本阶段不自动接受候选、绘制人类真值或宣称 HTML 已由用户操作。

## 7. 按证据链运行

以下命令在仓库根目录使用已锁定的 CPU 环境。输出目录必须不存在；失败记录保留，重跑另选新目录。没有环境时先按 [依赖说明](../requirements/README.md) 建立环境，不在本教程中临时升级版本。

```powershell
cd D:\learning\interview_prep\projects\EmbodiedData-AutoPipe
.venv/Scripts/python.exe scripts/fetch_depth_model.py --ca-bundle "C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt"
.venv/Scripts/python.exe scripts/run_depth.py --mode synthetic --output data/processed/day5-synthetic-manual
.venv/Scripts/python.exe scripts/record_day5.py --mode both --allow-dirty
```

单独运行 source 时，`run_depth.py --mode source --output <新本地目录> --review-dir <已有Day4-source目录>` 中两个尖括号值必须替换成实际路径；source 输出和输入候选都限制在 ignored `data/processed`。`--review-dir` 不能指向修改后的人工复核版或任意相似候选，本轮只接受历史正式产物的精确 hash。完整归档器会重建 Day4 两种模式并核对历史字节，再把验证过的 source 路径传给深度阶段，通常无需手动选择目录。

开发归档保存 dirty snapshot，只说明该快照下的行为。代码 A 冻结并推送后，正式命令为 `.venv/Scripts/python.exe scripts/record_day5.py --mode both`，没有 `--allow-dirty`。新克隆入口为 `scripts/verify_day5_clone.py`，必填参数是 `--code-commit`、`--reference-run`、`--output`、`--ca-bundle`；提交 SHA、成功开发 run 和输出路径必须取实际记录。它在新环境重新获取官方数据与模型、运行正式归档并比较逐产物 hash，不能预填通过。

查看结果时先读 `run.json` 的状态、每步原始退出码、源码前后不变和历史回归，再读两种模式的 summary。新报告本身可能是未跟踪文件，因此“源码保持干净”不能夸大为“生成报告后整个工作树无任何新增文件”。同机、同版本的字节复现也不是跨硬件一致性保证。已完成的正式路径、245 项测试、耗时和深度统计见 [2026-12-11 实验](experiments/2026-12-11-day5.md)，来源精度仍因缺少独立真值不可评估。

## 8. 面试时至少能回答这些追问

1. **既然叫 depth，为什么不能直接生成米制点云？** 本 checkpoint 是相对逆深度，缺尺度／偏置校准；源还缺可信 K。程序有反投影能力不等于来源具备它的输入。
2. **用一个已知桌面距离就能校准吗？** 在仅差一个乘法尺度的特定模型里可能有帮助；本模型的相对逆深度允许仿射歧义，一个锚点通常不够确定两个未知量，也不能消除局部误差。需要先声明映射模型，再用足够校准信息和独立留出真值验证。本轮没有做。
3. **Z 是相机到点的距离吗？** 是沿光轴的分量；视线长度通常更大。混用会使离光轴较远处出现系统误差，接口显式限定 Z。
4. **为什么不能把旧 mask 质心直接代入 K？** 旧图像区域用半像素中心约定，几何模块用整数中心。坐标、K、缩放／裁剪和去畸变必须一致；当前没有隐式转换。
5. **没有外参就完全不能做 3D 吗？** 若有米制 Z 和正确 K，可以做相机坐标点云。外参用于变换坐标系；我们源路径不可用的更早原因是 K 与米制深度本身缺失。
6. **SAM mask 加相对深度能证明分割正确吗？** 两个模型可以一起犯错，彼此一致不是独立真值。可提供复核线索；准确率仍要独立像素或深度标签。
7. **为什么空 mask、零深度和缺真值不能统一填 0？** 它们分别代表候选集合为空、度量测量无效和评价条件缺失。填零会捏造物体位置或零误差，故同时保留计数、null 与原因。
8. **点云质心或包围盒就是 6D 位姿吗？** 不是。可见表面质心受遮挡影响；6D 需要对象坐标定义、旋转／平移、匹配约束、对称性处理与独立评价。本轮既没有源米制点云，也没有实现 ICP／FoundationPose。
9. **你今天到底能拿什么证明完成了工作？** 展示固定资产与配置、真实模型加载记录、原始退出码、源输入／输出 hash、九点手算验证和多面板。只有实际归档完成后才报告运行数量；人审、物理精度和业务收益不借这些工程证据认领。

建议用户亲手推导左上像素、修改一个深度值计算误差、解释一张边缘不一致图，再按真实经历组织三分钟讲解。AI 生成了代码和本教程，不代表用户已经完成这些练习。

## 9. 原文核验范围

本轮于 2026-12-11 核验 [Depth Anything V2 arXiv:2406.09414v2](https://arxiv.org/html/2406.09414v2) 的摘要、§5.1–5.2、§7.2–7.3，重点是教师／学生机制、相对逆深度与另行米制微调的区别；没有逐项复核全篇消融、附录或作者 benchmark。模型身份、许可与调用方式核对 [固定官方数据卡](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/blob/5426e4f0f36572d16453bbda7a8389317b1bef99/README.md)；几何核对 OpenCV 相机模型开头的无畸变投影和内参缩放段，坐标核对 REP 103 的 optical 约定。作者论文成绩不作为本项目成绩，预训练数据来源也没有由本项目独立审计。
