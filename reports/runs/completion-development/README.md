# 本轮开发、失败与资源探针记录

这些是实际执行记录，不是正式50集结果。`capture.py` 保留原始stdout/stderr、实际起止时刻、退出码及实现/配置快照；`working_tree_clean=false` 的记录不能改称干净正式实验。耗时来自当前机器多任务竞争条件，不是隔离硬件基准。

## 已保留的失败与修正

| 记录 | 发生了什么 | 后续处理 |
| --- | --- | --- |
| `../completion-assets/download-20261211T144025597449Z/wrapper.json` | 原串行资产下载经明确停止，退出1；内部最后checkpoint仍为running | `../completion-assets/serial-to-parallel-transition/run.json`记录了真实停止；已验证块复用，partial不删除，改为有界4/8路Range。旧checkpoint不倒写成成功 |
| `bop-adapter-rejection-v1-20261211T151254059632Z/run.json` | 官方BOP旋转注释约1.6e-5正交缺陷触发严格SO(3)拒绝 | 仅对固定1e-3内、正行列式的注释舍入做最近SO(3)投影，保存原始缺陷/修正范数。`bop-adapter-v2-20261211T151817905982Z`真实通过。几何核心严格旋转校验没有放宽 |
| `../completion-vlm-environment/install-v1/run.json` | 依赖安装退出2；原始流保留网络IncompleteRead。锁内setuptools84.2.1也不满足CUDA torch的`<82`约束，resolver曾尝试其他torch发行物 | v2用已核验官方CUDA wheel、setuptools81.0.0及完整hash锁的`--no-deps`安装，再`pip check`；明确恢复原失败环境，不覆盖v1。CUDA可用性/类导入成功不等于VLM已推理 |
| `unit-before-model-smoke-v2-20261211T152410275702Z/run.json` | 298项中唯一失败是新增测试把16字节写成17 | 修正手算期望，不改复制实现；`unit-v3-20261211T153045616899Z`298项通过 |
| `process-ownership-v1-20261211T153459759850Z/run.json` | 进程退出/隔离断言后，Windows临时cwd删除报文件占用 | fixture改为固定cwd、绝对pid文件；v2两项通过，随后增加嵌套Job和Assign失败挂起子进程清理检查。正式302项测试已包括四项Job合同检查 |
| `../completion-publish-preflight/code-A-preflight.json` | 凭证模式命中测试里的显式假串`https://user:secret@huggingface.co/a` | `fixture-review.json`明确它是拒绝带凭据URL的测试，不是真实账户。首次扫描失败后commit在显式分类前继续，顺序错误如实保留。分类脚本第一次方法名断言错误也保留为`classification-failed-v1.json`，该记录注明是工具输出转录、执行时间未知，不能冒充原始流 |

## 已完成的模型smoke与线程探针

`geometry-models-smoke-v1-20261211T151922530334Z`只用第一张BOP calibration帧，真实Depth Anything与GT框SAM调用完成；不是heldout精度报告。

`coffee-perception-smoke-v1-20261211T152433527861Z`在固定development episode1五帧上实际运行GroundingDINO、DINOv2、Depth Anything，得到11个检测候选。`coffee-tracking-smoke-v1-20261211T153045616614Z`实际运行双向分段SAM，保存28张mask、13个可比较帧-类别，其中5个是纯传播比较；这些是一致性分母，不是独立分割准确率。

线程探针使用同一development episode1前三帧、三个对象，2线程20.905秒、4线程16.368秒；抽查sample1三个传播mask与原单线程结果逐像素相同。只检查这三个mask，不能推成所有浮点输出逐字节相同，也不能推成硬件隔离加速比。2线程原始命令脚本当时未单独快照；后来只扩充CLI允许4线程，原工具调用和原始stdout保留。该局限不能靠事后重建文件伪称执行前快照。正式模型实现、配置与Git提交另有完整身份绑定。

`unit-frozen-A-20261211T154209410041Z`实际302项通过，随后代码A1 `210fc4b25a7c78c4c34f829538b0f3c2190b4c6e` push，并在新克隆启动全50集CPU流程。之后A2 `a6c0365180754529fe1607ef02d90ed174b4d4a2`只扩充独立VLM采样输入/聚合编排，5项相关合同测试通过；已运行的CPU克隆仍是A1，未修改其源码。

资产下载的外层开发wrapper可能记`source_unchanged=false`：下载期间其他实现文件继续开发。内部下载receipt独立绑定下载器、被导入助手与固定资产manifest的执行前快照，并在完成时再次校验。它证明资产来源/传输，不能当作模型正式运行源码不变证据。

新增 `capture_owned.py` 用受控Job处理超时，并同时快照命令显式引用的报告内Python脚本；旧capture及旧记录保持原字节。正式GPU窗口与完整结果以对应正式run/clone receipt为准，不在此预填未完成指标。

## 本机 GPU 与新增信号阶段

`vlm-processor-smoke-20261211T160825472637Z` 仅 CPU 图像/token 预处理，未加载模型、未调用 GPU forward。实际 fast image processor 默认行为和警告保留，不能把它写成 VLM 推理。

`vlm-gpu-smoke-v1-20261211T163405302598Z` 在 development episode1 上实际 CUDA BF16 生成：46.3048 秒、1,584 输入/441 输出 token、EOS；外围 Markdown 围栏导致 JSONDecodeError，格式有效 0/1。CLI 正常保存失败样本所以 exit0；这不等于模型格式通过。峰值 allocated 8,199,464,448 B，wrapper 总计159.97秒。

只增强末尾指令（首字符 `{`、末字符 `}`、无围栏），保留同一解析器/参数与同一开发集，`vlm-gpu-smoke-v2-20261211T163729082339Z` 实际47.7944秒、1,640输入/433输出、EOS、严格schema通过1/1，峰值allocated 8,230,669,312 B。未剥围栏、未修写模型内容；这只是一个开发样本，不能外推50集成功率。随后A3 `b466ee0f95ca88ed1a727cfff74524f21165938d`冻结新指令，正式各集一次，后续测试结果不用于调整提示。

原题库还要求按夹爪变化与速度极值切分。新增独立信号模块，`signal-boundaries-tests-v1-20261211T164517093004Z` 的6项手算/边界检查通过；首次完整状态开发run `signal-source-smoke-v1-20261211T164608454835Z` 实际读取50集。之后补充“源首段已活动为左截断，不假定刚开始”的边界语义，`signal-boundaries-tests-v2-20261211T164640112580Z` 7项通过。A4 `2bfe0d7301b99b493289e2cb4e157acc044920f8`的新克隆正式阶段实际311项测试通过、3.085秒信号分析，完整55,000行生成13,581个候选、1,925段；未知物理开闭、语义原子动作GT与准确率均不补造。它没有修改A1 CPU或A3 VLM运行中的克隆。

`delivery-builder-utf8-diagnostic.json`记录一次报告脚本的语法检查命令忘记指定UTF-8，因Windows默认GBK读取中文而失败；只是工具结果转录，原始独立流未归档，不能冒充完整wrapper证据。改检查命令显式UTF-8后AST通过；未修改实验结果。

## A1 全50视觉完成后的几何失败

原正式 `20261211T234419922058+0800-completion-cpu` 在302项测试、数据准备、50集感知、50集双向跟踪完成后，几何阶段读取GT旋转时退出1。全部原始流及failed身份保留；此前完成的视觉阶段不能因此被说成没运行，也不能把父运行改成成功。`bop-rotation-diagnosis-v1-20261211T171632755658Z`独立读取18个固定旋转，11个符合原门限、7个超限；最大正交缺陷0.0024832111344401664，最大行列式1.003555690936351。逐项原矩阵和来源ID留在ignored本地诊断产物。

A5不放宽原`1e-3`门限：无效姿态变成显式not_evaluable，RGB/深度/mask独立继续；12个相邻配对固定，任一端无效都排除，不能跳到最近有效帧。`bop-availability-tests-v1-20261211T171908614835Z`7项、`geometry-adjacent-contract-v1-20261211T172006416556Z`1项、`cpu-recovery-contracts-v1-20261211T172154530219Z`6项均真实通过。新恢复运行只执行测试和几何，按原A1源码、日志、产物哈希复用已完成的三个阶段；详见[恢复协议](../../../docs/completion_geometry_recovery.md)。

## 最终文档发布检查

`completion-delivery-check-v1-20261211T173603620788Z`发现运营交接文件`reports/active_completion_handoff.json`的磁盘CRLF与Git索引LF不同，检查退出1，原始stderr保留。只把这个非实验运营文件显式写为LF并重新暂存；没有修改任何原始run或标准流。报告目录内的原始流仍由`.gitattributes`的`reports/runs/** -text`保持字节。

`completion-delivery-check-v2-20261211T173631527645Z`实际通过，核验11项验收、173个本地Markdown链接、3,715个当时暂存文件31,184,114字节。随后加入检查自身证据的最终字节检查也通过。完整`git diff --cached --check`发现官方DINO/Grounding/Qwen原始README及LICENSE自带尾随空格，`completion-official-whitespace-v1`实际保留其失败流；没有清洗这些已hash绑定的上游原文，而是在`.gitattributes`仅给`reports/runs/completion-assets/metadata-*/**`及逐字引用这些行的该次原始stdout关闭空白风格检查。项目代码/文档的检查仍启用，源字节不改。
