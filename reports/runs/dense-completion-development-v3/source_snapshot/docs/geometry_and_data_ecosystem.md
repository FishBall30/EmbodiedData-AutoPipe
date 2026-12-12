# K、SE(3)、旋转表示与机器人数据生态

本页补原规划和题库的知识材料。外部来源在2026-12-12核查；OXE、DROID、Bridge在这里是资料讲解，**没有把它们写成本仓已下载或已跑实验的数据**。本仓实际新来源仍是固定coffee与独立BOP切片。

## K 和外参分别做什么

在本仓无畸变针孔、整数像素中心、x右/y下/z前约定中，`u=fx*X/Z+cx`、`v=fy*Y/Z+cy`。因此 `K=[[fx,0,cx],[0,fy,cy],[0,0,1]]`描述相机坐标到像素的映射；fx/fy应为正，并与图像尺寸绑定。`Z`是光轴深度而非射线长度。若图片缩放，焦距与主点也要按同一像素变换更新；裁剪后主点还要平移。

外参负责坐标系变化，不由K替代。记 `T_A_B` 为“把B系坐标变到A系”，列向量满足 `p_A=R_A_B*p_B+t_A_B`。齐次矩阵 `T=[[R,t],[0,1]]`，`RᵀR=I,det(R)=1`；`T_A_C=T_A_B*T_B_C`，逆变换为 `[[Rᵀ,-Rᵀt],[0,1]]`。矩阵乘法一般不交换，必须写清方向。[Modern Robotics 3.3.1](https://modernrobotics.northwestern.edu/nu-gm-book-resource/3-3-1-homogeneous-transformation-matrices/)

本仓点云存为N×3行向量，所以代码作用写成 `points @ R.T + t`，与上面的列向量公式等价。毫米到米只改长度量，不改旋转；状态向量14维不能直接当XYZ外参。手算：单位旋转、平移(1,0,0)米把点(0,0,2)变为(1,0,2)，K取fx=fy=2,cx=cy=1，则投影为(2,1)。对应实现与独立平面测试见 [geometry.py](../src/embodied_data/geometry.py) 和 [test_geometry.py](../tests/test_geometry.py)。

## 6DoF位姿与6D旋转表示不是同一个“6”

| 名称 | 描述的对象 | 不包括什么 |
| --- | --- | --- |
| 6DoF rigid pose | 3个平移自由度＋3个旋转自由度，属于SE(3) | 不自动包括尺度、形变或关节状态 |
| 3×3旋转矩阵 | 9个数满足正交/行列式约束，表示SO(3) | 没有平移；9个数不是9个自由度 |
| 单位四元数 | 4个数＋单位范数约束，q与−q等价 | 没有平移；分量顺序必须声明 |
| 神经网络6D旋转表示 | 两个三维向量经正交化构造旋转 | 仍只有旋转，不能单独称完整6DoF位姿 |

作者的6D表示研究是在明确定义的欧氏拓扑/网络学习语境下讨论连续表示，不是“任意六个实数解码永无退化”。本仓 `rotation_from_sixd` 先算 `b1=a1/||a1||`，再去掉a2沿b1的投影并归一化为b2，最后 `b3=b1×b2`。a1为零，或a2与a1共线时分母为零；近共线也会放大误差，应拒绝或明确另行设计回退，不能用一个epsilon偷偷称其唯一正确。[作者项目页与公式位置](https://zhouyisjtu.github.io/project_rotation/rotation.html)

本仓测试覆盖零向量/共线拒绝。PCA的主轴正负与对称物体轴交换也有歧义，所以黄色OBB轴不自动等于对象的语义“前/上”。ICP误差要与独立GT比较，不能用收敛标记替代正确位姿。详见 [pose.py](../src/embodied_data/pose.py)、[算法教程](day8_day9_algorithms.md)。

## 四元数双覆盖为什么影响误差与插值

约定单位四元数 `q=(w,x,y,z)`，轴角形式为 `(cos(θ/2), n*sin(θ/2))`。也有库使用 `(x,y,z,w)`，输入前必须确认，不能只看shape=4。[SciPy四元数接口与双覆盖说明](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.from_quat.html)

q与−q表示同一旋转：将向量写成纯四元数v，`q*v*q⁻¹` 与 `(-q)*v*(-q)⁻¹`中的两个负号抵消。因此q和−q的直接欧氏距离可以为2，却是零旋转误差。符号不变的角误差可用 `2*acos(clip(abs(dot(q1,q2)),0,1))`，前提是两者有效且归一化。做局部相邻插值时常先根据点积调整符号以选择近侧；这不是全局连续且无任何分支的承诺。

把所有q强制w≥0可选一个代表，但w=0附近仍有边界问题。零四元数不能归一化为有效旋转；姿态序列若只看原始四元数分量跳变，可能误把符号翻转当机器人突然转动。这里给出数学解释，**未宣称本仓运行了四元数轨迹模型或新SciPy实验**；实际位姿运算使用已测试的R/t。

## OXE、DROID、Bridge和LeRobot应如何区分

| 生态/来源 | 官方定位 | 进入本仓前仍需核对 |
| --- | --- | --- |
| Open X-Embodiment | 多来源机器人数据统一访问，官方仓库以RLDS episode结构说明数据集。[官方仓库](https://github.com/google-deepmind/open_x_embodiment) | 组成数据集、机器人形态、控制含义、许可证各自追溯；统一容器不代表动作坐标/单位统一 |
| DROID | 分布式真实机器人操作数据；官方提供外部/腕部相机、动作、语言示例，并发布相机标定更新。[官方项目页](https://droid-dataset.github.io/) | 锁定具体发布/校准版本、episode与camera对应关系；不能由“数据集有标定”推成每个所选样本都有齐全有效K/外参 |
| BridgeData V2 | 多任务/环境操作轨迹，官方区分遥操作演示和脚本策略rollout，并说明相机/深度覆盖不齐。[官方项目页](https://rail-berkeley.github.io/bridgedata/) | 来源方式、相机模态缺失、语言标签粒度、控制频率与动作语义分别记录；脚本rollout不冒充人类示范 |
| LeRobot / LeRobotDataset | 工具生态及数据格式；v3支持多个episode共享Parquet/MP4，episode范围由关系元数据解析。[官方v3文档](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) | 实际`codebase_version`、features、episodeoffset、视频PTS与数据卡是否一致；格式不保证一定有depth/K/pose或真实硬件来源 |

本仓早期 `aloha_sim_insertion_human` 实际是仿真，固定元数据v2.1；新coffee是公开真实ALOHA数据副本，固定元数据v3.0。它们同属LeRobot格式也不能改写source_type或沿用同一组字段假设。Coffee通过逐帧时间和RGB哈希绑定视觉证据，但依然没有K/米制尺度；BOP有独立几何注释，也不能补成coffee的真值。

准备接新来源时，先回答六件事：谁采集/发布、许可和固定版本是什么、一个episode如何划分、每个相机与state/action怎样对时、坐标/单位/控制模式是什么、哪些标签是传感器/人工/模型/脚本产生。未知值保留unknown或null；代码仓库的软件许可证不自动覆盖集合中所有数据。此处没有发起新数据下载或新增跨数据集实验。
