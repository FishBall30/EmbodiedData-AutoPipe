# Day8–9 基础算法：从手算到实现

这里的 Day8–9 指原规划阶段，不是伪造日历日期。原创实现位于 [interview_algorithms.py](../src/embodied_data/interview_algorithms.py) 与 [pose.py](../src/embodied_data/pose.py)，测试分别是 `tests/test_interview_algorithms.py`、`tests/test_pose.py`。测试通过只证明当前实现通过这些检查，不代表你已经能脱稿手写。

## 五道基础题怎样练

每题先口述不变量，再在纸上算一个正常输入和一个边界输入，最后关掉答案写代码、运行测试、解释复杂度。建议把自己的练习时间、失败输入和修正 Commit 记录进日报；不要把 AI 生成代码当成个人独立完成记录。

| 原题与函数 | 不变量与手算 | 复杂度与边界 |
| --- | --- | --- |
| LC48，`rotate_square` | 顺时针位置映射 `(r,c)→(c,n-1-r)`。`[[1,2],[3,4]]→[[3,1],[4,2]]` | 当前函数返回新矩阵，时间/额外空间 O(n²)，不是原地 O(1) 版本。非方阵拒绝；面试要求原地时讲转置再逐行反转 |
| LC54，`spiral_order` | 每圈消费 top/right/bottom/left；收缩边界后再判断是否还有行列。2×3 输入按 `1,2,3,6,5,4` | O(mn)，结果空间 O(mn)；一行、一列不能重复访问 |
| LC11，`max_water` | 面积=`min(hL,hR)*(R-L)`，移动短板；保留长板、缩小宽度且短板不变不会改善 | O(n)/O(1)；`[1,8,6,2,5,4,8,3,7]` 为49；负高度拒绝 |
| LC560，`count_subarrays` | 前缀和 `s`，已有 `s-k` 的次数就是当前结尾答案；先查询再计入当前前缀，初始 `count[0]=1` | O(n) 期望时间/O(n)空间；`[1,-1,0],k=0` 为3，负数说明滑动窗口不适用 |
| LC232，`TwoStackQueue` | 入栈接收新元素；出栈为空才把入栈全部倒入。每元素最多被转移一次 | 单次最坏 O(n)，均摊 O(1)；空队列明确报错；要解释均摊与最坏的区别 |

## IoU 和 NMS

框使用 `[x1,y1,x2,y2)` 半开连续坐标，面积 `(x2-x1)*(y2-y1)`，**没有 `+1`**。框 A=`[0,0,2,2]`、B=`[1,1,3,3]`，交集1、并集7，IoU=1/7。都零面积时并集为0，本实现返回 `None`；不能把无定义当完美匹配。

NMS 按分数降序，分数相同按输入顺序稳定处理；保留当前最高框，只在 IoU **严格大于**阈值时抑制后续框。本项目检测按类别分别 NMS，避免 cup 与 gripper 互相消除。NMS 不等于跨帧对象关联；同类多对象身份仍需额外跟踪契约。朴素复杂度 O(n²)。

## 中值滤波、BFS、NumPy Conv2D

`median_filter` 是居中的奇数窗口、边界复制。`[1,100,2]`、窗口3，中心为2；脉冲被抑制，但也可能抹掉真实快速变化。它使用未来邻域，不能宣称在线因果滤波。原始运动异常检测保存未滤波信号，避免先平滑再报告“无异常”。

`bfs_shortest_path` 在无权图上按层扩展，节点首次入队时记录父节点；到目标后沿父链回溯。边权不相同时不能用 BFS 保证最小代价，要换 Dijkstra 等算法。时间 O(V+E)，空间 O(V)。不可达返回明确空结果，`start==goal` 返回单点路径。

`conv2d_numpy` 输入 NCHW，权重 OIHW，实现深度学习常用的**互相关**，不翻转核。输出尺寸 `floor((H+2P-KH)/S)+1`。用单通道 3×3 输入和全1的2×2核、stride1、padding0手算四个窗口和；再测多输入通道相加、输出通道独立、bias、stride和padding。它是教学参考实现，没有 autograd，也不等于高性能卷积库。朴素代价约为 `N*O*Hout*Wout*I*KH*KW`。

## 反投影、Kabsch、ICP、PCA

先复习 [Day5 几何契约](day5_walkthrough.md)：光轴深度 Z 为米，K 已绑定图像尺寸，`X=(u-cx)Z/fx`、`Y=(v-cy)Z/fy`。fx=fy=2、cx=cy=1、3×3平面Z=2，X/Y各为 -1、0、1。相对深度不能直接塞进这个公式然后给单位写“m”。

`rigid_alignment` 的对应点已知：去质心，构造 `H=XᵀY`，SVD=`UΣVᵀ`，求 `R=VDUᵀ`，D校正反射，`t=mean(Y)-R*mean(X)`。代码采用行向量存储时实际作用为 `points @ R.T + t`；口述和实现必须用同一约定。共线/重合点无法可靠约束全部旋转，本实现拒绝；平面点只要二维秩足够不等于必然不可配准。

`icp` 在未知对应下循环：当前变换源云→最近邻→距离门控与截尾→Kabsch增量→复合变换。这里是 point-to-point 局部 ICP，不是全局定位器。初始姿态太差、对称、遮挡、错误对应都可让它收敛到错误解。停止时的增量很小只表示算法停止条件满足，必须同时看残差、有效对应数、迭代次数和独立 GT 误差。测试用已知刚体变换的原创点集检查参数，不只检查“返回成功”。

PCA 对中心化点云求协方差特征向量，沿主轴取 min/max 得 OBB。特征值接近时轴方向不稳定，轴正负也不天然对应对象的“前/上”；所以 PCA box 不能直接等同语义6D位姿。`rotation_from_sixd` 将两个三维向量 Gram–Schmidt 正交化，零向量与平行向量要拒绝；连续表示改善某些参数化问题，不意味着任意输入无奇点。

## 运行和面试自检

在项目根 PowerShell 执行：

```powershell
.venv/Scripts/python.exe -B -m unittest discover -s tests -p test_interview_algorithms.py -v
.venv/Scripts/python.exe -B -m unittest discover -s tests -p test_pose.py -v
.venv/Scripts/python.exe -B -m unittest discover -s tests -p test_geometry.py -v
```

应能脱稿回答：为什么盛水移动短板？为什么前缀和查询必须在更新前？双栈队列一次 O(n) 为什么还能叫均摊 O(1)？IoU 的坐标 convention 改了会发生什么？NMS 能否做身份跟踪？中值滤波是否因果？BFS 何时不适用？卷积和互相关差在哪里？ICP 低残差能否证明正确？PCA 轴为什么可能翻转？

每个答案都给一个具体反例，再指向相应测试。面试官追问未实现的优化时，明确说当前版本的范围，然后推导改法；不要把库内实现、假定输入或未来计划说成已验证功能。
