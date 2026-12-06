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
