# 固定展示与全量运行交接

`scripts/render_dense_bridge.py`是只读CPU后处理，从已提交receipt、公开summary及本地原始数组读取证据，不加载模型。初次集成保持预声明staging源码字节，SHA为`de46a56bb3712e95bc7d028024460b7e1375d95c0f400d87b9ad93885706acd1`。旧staging清单的“100次尚未运行”保留其当时身份；当前[100次VLM](../reports/runs/segment-vlm-formal-v1/run.json)已实际完成。

选择规则早于正式推理固定为最小development episode、最小预选信号段、middle帧；冻结prepare-v2对应episode 1/segment 1，源帧15、23、31，展示23。不会因结果差而换图。预览中robot gripper候选覆盖咖啡机主体且双向IoU很高：一致不等于类别准确。此观察来自AI图像阅读，真人mask验收仍pending，三个类别槽不等于三个已证实物体。

正式渲染要求已提交、成功、源码未变的dense阶段（55,000帧）和vlm阶段（100调用），再核验冻结plan、所选PNG/RGB/PTS/源帧和Mask字节。probe只能写ignored artifacts，不能升级成全量证据。渲染器验证所展示输入与Mask，不独立复算全部模型统计。

```powershell
# 仅CPU重绘旧探针，输出必须是新目录。
.venv/Scripts/python.exe -B scripts/render_dense_bridge.py --repo-root . --dense-run reports/runs/dense-gpu-probe-v1/run.json --prepare-run reports/runs/dense-segment-prepare-v2/run.json --vlm-run reports/runs/segment-vlm-probe-v1/run.json --output-dir artifacts/dense-render-preview-new --preview
# 全量dense完成并提交B后执行；ACTUAL_DENSE是占位符。
.venv/Scripts/python.exe -B scripts/render_dense_bridge.py --repo-root . --dense-run reports/runs/ACTUAL_DENSE/run.json --prepare-run reports/runs/dense-segment-prepare-v2/run.json --vlm-run reports/runs/segment-vlm-formal-v1/run.json --output-dir reports/figures/dense-bridge-v1
```

新增renderer/tests/docs不改变dense配置、选择规则或算法。`run_dense_coffee.py`恢复身份只含该runner、bounded_process及全部src/embodied_data模块，旧字节保持不变；完整source_manifest会诚实包含新文件并绑定新提交。历史run不要求code_commit等于当前HEAD，而要求原receipt仍与Git blob一致、原运行成功且源码未变，原产物SHA仍一致。新增后处理不使旧推理失效，也不证明全量dense已运行；无需重复GPU探针。

## 全量隐藏启动模板（尚未执行）

只有主调度器明确释放GPU后才执行。源码先提交，工作区须干净；新建launch与报告目录。记录器使用既有Windows Job Object管理模型子进程。

```powershell
$repoPath = (Get-Location).Path
$launchPath = Join-Path $repoPath 'artifacts/dense-full-launch-v1'
if (Test-Path -LiteralPath $launchPath) { throw 'use a new launch directory' }
New-Item -ItemType Directory -Path $launchPath | Out-Null
$denseArgs = @('-B', 'scripts/record_dense_completion.py', '--phase', 'dense', '--gpu-python', '.venv-vlm/Scripts/python.exe', '--timeout-seconds', '172800', '--output', 'reports/runs/dense-full-v1')
$denseJob = Start-Process -FilePath (Join-Path $repoPath '.venv/Scripts/python.exe') -ArgumentList $denseArgs -WorkingDirectory $repoPath -WindowStyle Hidden -RedirectStandardOutput (Join-Path $launchPath 'wrapper.stdout.txt') -RedirectStandardError (Join-Path $launchPath 'wrapper.stderr.txt') -PassThru
$denseJob.Id
```

这不是启动收据；届时另存真实PID/命令/时刻并检查raw progress。约5.79小时是两个dev块外推，实际耗时未知。每50帧一块，共1,100块，每源帧三类×两方向均保存非空/空/missing。

异常退出后先确认记录器、模型owner和owned进程都停止，再执行`observe_dense_recovery.py --original-run <真实旧run.json> --output <新reports/runs观察目录>`。它核对旧代码Git blob、身份及连续完整前缀SHA，保留原日志与unknown exit。**先提交观察**，再给dense命令加`--resume-from <旧raw目录> --recovery-observation <已提交observation.json>`，使用全新输出。模型/配置/恢复源码身份必须一致；不按质量挑选或重跑完成块，不修改ignored complete.json绕过Git锚。详见[恢复教程](dense_completion_walkthrough.md)。

面试可解释：展示选择早于结果，错分仍保留；源帧SHA连接准备输入、实际推理和渲染；重绘不是第二次推理。完整覆盖、候选质量、独立真值和真人验收不能互相替代。
