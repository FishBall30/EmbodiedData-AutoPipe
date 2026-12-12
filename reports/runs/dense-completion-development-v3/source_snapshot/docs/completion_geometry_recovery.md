# 几何阶段的失败与有界恢复

2026-12-12，原 A1 干净运行 `20261211T234419922058+0800-completion-cpu` 已完成 50 集数据准备、感知和双向跟踪，但在 BOP 几何阶段读取姿态标注时失败。原 `run.json`、退出码和标准流保持原样；这次运行不能称为全部成功。

独立诊断固定的 18 张输入发现，7 个旋转标注超出原有 `1e-3` 正交性或行列式误差门限。这里没有放宽门限：符合门限的小舍入误差仍可记录 SVD 投影幅度；超限的姿态明确为 `not_evaluable`，不投影、不用它计算姿态误差。RGB、传感器深度和可见掩码的独立评价继续执行。

恢复阶段 `cpu_resume` 在新代码检出中执行单元测试和几何推理。它先核验原 A1 提交、源码 Git 字节、六个阶段的原始标准流、三个已完成阶段的产物哈希，再复制这些既有产物。结果中逐项保存 `inherited_from`，不声称重新执行了视觉模型；原失败父运行仍为失败。环境和模型缓存按清单核验复用，不能称为全新安装或重新下载。

姿态配对固定为每场景已选图像顺序中，四个 heldout 帧分别与紧邻的前一个已选帧配对。第一对的前端是最后一张 calibration 帧，其余三对才是 heldout→heldout。任一端姿态不可用便保留该对并标注不可评价，不能越过无效帧寻找更好标注。测试专门覆盖“无效帧后恢复有效”的情况，确保前后两对都排除。最终分母以实际 `pose.json` 的 12 个固定配对及其状态为准。

```powershell
# A5 是本次恢复代码提交的完整 SHA；输出目录必须尚不存在。
.venv/Scripts/python.exe -B scripts/verify_completion_clone.py --phase cpu_resume --code-commit <A5完整SHA> --resume-run reports/runs/20261211T234419922058+0800-completion-cpu/run.json --resume-clone artifacts/completion-cpu-clone-20261211T234404460389 --output reports/runs/completion-clean-cpu-recovery-v1
```

这是独立 BOP RGBD 数据上的条件式几何实验：ICP 使用传感器深度和数据集可见掩码，不代表 coffee 视频已有米制深度、接触真值或自动 6DoF 物体位姿。恢复后的模型输出仍需独立审计，才可纳入最后验收。
