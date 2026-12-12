# 已结束信号VLM的需求映射更新

本次只更新文档/需求JSON并归档已经存在的独立审计，没有新模型调用或独立审计执行。`run.json`记录执行命令、更新脚本SHA、原映射Git/工作树身份及新映射SHA；`update_vlm_map.py`是从ignored staging执行的原始记录器副本，不是从此归档位置直接执行的入口。

实际读取固定B `b353ba960dc4fe4f99e023a7dbaf87f6c9fe1ae8` 的正式run/summary及100份公开raw，机械核对4严格有效、100 EOS、300图引用/299唯一episode-frame；独立审计的信号计数与生产summary一致。旧50调用的3/50分母原封保留，非EMB-05条目逐对象不变；全部31运行源码及dense配置字节不变。没有重跑模型或项目单测。

首次预检发现生成式需求JSON工作树CRLF与Git LF不同，在任何映射修改之前退出1；[失败观察](preflight-failure-v1/observation.json)保留真实错误和当时脚本。该文件位于reports根，是已声明`text=auto eol=lf`的生成文档，按声明文本表示核验后才更新；原reports/runs下的`-text`模型日志完全没有归一化。观察文件明确是事后记录错误，不伪造当时stdout/stderr。

55,000帧仍未运行；后续字段清单见[全量结果更新合同](../../../docs/dense_final_update_fields.md)。真人验收、语义准确率和coffee物理标定仍待真实输入。
