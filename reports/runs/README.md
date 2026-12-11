# 实际运行产物

本目录只保存真实运行的输出。建议每次运行单独建目录：

```text
<run_id>/
  run.json
  stdout.txt
  stderr.txt
  environment.txt
  predictions.jsonl   # 有逐样本输出时
  metrics.json        # 实际计算后才生成
```

不要复制模板中的待填字段后将状态改成 completed。运行时记录代码提交 A，结果提交 B 引用 A。不要覆盖旧失败记录。

模型、数据与视频大文件放外部或忽略目录；在记录中给出可获取位置与校验值。公开前检查输出是否含密钥、个人信息或受限数据。Git 状态干净不能证明被忽略的数据和权重未变化。

## 已归档记录

- [20261206T105700377504+0800-scaffold](20261206T105700377504+0800-scaffold/run.json)：Day 1 骨架检查。
- [day2-environment](day2-environment/run.json)：本次隔离环境创建和锁定依赖安装的真实输出。
- [day2-source-download](day2-source-download/run.json)：固定 revision 的真实下载、校验与 SHA-256。
- [20261206T120027371750+0800-day2](20261206T120027371750+0800-day2/run.json)：首轮开发运行；69 tests，两个模式独立重建一致；非干净运行保留源码快照。合成逐 case 产物公开，来源逐帧产物本地忽略，只公开摘要与哈希。

- [20261206T121040690143+0800-day2](20261206T121040690143+0800-day2/run.json)：正式干净运行，代码 A `240556a4d8bd648ddb24a8ed90ea3219d8df7cd8`，69 tests 与六个步骤通过；两模式 88 个产物独立重建一致。
- [day2-clean-clone](day2-clean-clone/verification.json)：从 GitHub 重新克隆 A，重建环境并重新下载，69 tests 和 88 个产物哈希比较通过。
- [day2-evidence-audit](day2-evidence-audit/audit_result.json)：17 项独立证据检查通过，直接从现存标签/预测复算混淆计数，不调用检测器。
- [day2-delivery-check](day2-delivery-check/run.json)：初次交付检查因路径范围包含 `scripts/README.md` 返回失败；诊断随目录保留。
- [day2-delivery-check-corrected](day2-delivery-check-corrected/run.json)：精确核对 15 个算法/配置输入文件与 A 的字节哈希一致，113 个文档链接检查通过。

## Day 3 实际记录

- [环境安装](day3-environment/20261207T025541784150Z/run.json)与[固定模型获取](day3-model-download/20261207T025746937802Z/run.json)：保留安装/下载原始输出、29 项 wheel 锁、5 个模型文件校验及原执行代码快照。
- [冒烟 v1](day3-environment/sam2-smoke-v1/run.json)、[v2](day3-environment/sam2-smoke-v2/run.json)、[v3](day3-environment/sam2-smoke-v3/run.json)、[v4](day3-environment/sam2-smoke-v4/run.json)均真实失败；[v5](day3-environment/sam2-smoke-v5/run.json)修复 API 和可变列表别名问题后成功。失败代码和 stderr 未覆盖。
- [开发完整运行](20261207T111046136039+0800-day3/run.json)：123 tests，39 帧/78 mask；非干净，55 文件源码快照完整保留，执行中未变。
- [正式干净运行](20261207T112525845844+0800-day3/run.json)：来源为 [全新克隆验收](day3-clean-clone/run.json)，代码 A `bebd108853c017f64794257c9fd87ed8c8596964`；新环境、新数据、新模型实际完成 123 tests、真实推理和旧功能回归。Day 3 的 59 个产物与开发结果逐字节一致，Day 2 的 88 个产物与历史结果一致。
- [独立审计](day3-evidence-audit/audit_result.json)：8/8 通过；不调用 SAM 或质检模块，独立核验源码、输入、原视频 PTS/RGB、mask 几何、合成统计、公开范围与克隆证据。实际审计脚本和 stdout/stderr 同目录。
- [最终交付检查](day3-delivery-check/run.json)：35 个非文档、非报告的执行/配置输入与 A 字节一致；文档/模板/忽略规则及空白检查通过，未发现 raw/processed/model/environment 等禁止公开路径。

formal run 从 clone 原样拷回的 22 个报告文件已核验字节，ignored source/legacy 副本也已核验。源码在正式开始时干净；日志生成后出现 untracked reports 是预期证据，未宣称运行后整个 clone 仍干净。人工审核保持 pending，所有真值/准确率未知项按原运行保留；后续审核另存记录。

## Day 4

[开发完整运行](20261207T165552221549+0800-day4/run.json)保留源码快照与原始日志；[首次克隆编排](day4-clean-clone/run.json)保留模型网络失败；[同一新克隆恢复编排](day4-clean-clone-resumed/run.json)继续正式执行，绑定代码 A `46fc29bfe1590956b50aa1e9a8900bfb992b9bcb`。[来源下载与失败记录](day4-dataset-download/)、[定向验证](day4-preflight/)、[页面验证边界](day4-ui-check/result.json)均保留。完整分母、正式状态与限制见[Day4实验](../../docs/experiments/2026-12-07-day4.md)。

[正式干净运行](20261207T172216669256+0800-day4/run.json)：180tests，158+6个Day4产物与开发一致，30份正式报告copy一致；初始模型请求网络失败后在同一全新clone有记录地恢复，原失败不改写。

独立审计：保留[v1失败](day4-evidence-audit/audit_result.json)、[v2失败](day4-evidence-audit-v2/audit_result.json)，最终[v3实测10/10通过](day4-evidence-audit-v3/audit_result.json)；修复的是审计日志格式假设，实验输出未改写。

## Day 5

- [深度模型获取](day5-depth-model-download/attempt-v1/run.json)、[首次冒烟失败](day5-depth-assets/inference-smoke-v1/run.json)与[修复后冒烟](day5-depth-assets/inference-smoke-v2/run.json)：固定官方 revision/文件哈希，保留嵌套 DINOv2 attention 配置故障及恢复记录。
- [开发完整运行](20261211T210118081773+0800-day5/run.json)：dirty snapshot，245 tests；后续 HTTPError 资源释放修复由[34 项定向验证](day5-resource-fix/run.json)覆盖。开发产物仅作正式重建的比较参照，不冒充最终代码运行。
- [新克隆编排](day5-clean-clone/run.json)：从 GitHub 获取代码 A `5638c1c841f55a4828d1acf011de7784b6c1f27d`，创建新环境，重新下载来源与两套模型。
- [正式运行](20261211T214541170568+0800-day5/run.json)：245 tests、9 步骤通过；103 个来源深度产物和 6 个原创合成产物与开发对照逐字节一致，250 个历史产物回归一致；30 份正式报告复制一致。
- [正式独立审计](day5-evidence-audit/formal-v1/audit_result.json) 11/11 通过，[原始执行记录](day5-evidence-audit/formal-v1-wrapper/run.json)保存命令、时间、stdout/stderr 和脚本快照。独立核对源码/输入/产物/视频 RGB 与 PTS/统计/原创手算；不调用项目模型、几何或质检实现。
- [交付检查](day5-delivery-check/final-v1/run.json)：60 个执行输入与 A 一致；正式身份、审计、链接/忽略规则及该次 97 个暂存文件的公开范围和字节检查通过。检查输出本身在扫描后生成并追加归档。

完整统计、独立审计、已知限制与面试解释见 [Day5 实验](../../docs/experiments/2026-12-11-day5.md)及[教程](../../docs/day5_walkthrough.md)。源视频、逐帧 RGB/mask/深度数组及复核图保存在 ignored 本地目录，公开聚合报告与哈希；真实人审与独立深度真值仍缺失。
