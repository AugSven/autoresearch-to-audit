# AuditResearch

AuditResearch 是用于文本内容安全审核的 Codex 本地插件。审核逻辑、例库、训练和评测在本机运行。聊天工具参数及摘要会经过 Codex 会话，只在演示中提交合成文本。需要把文本限制在本机时，使用本地命令处理文件。

## 安装和快速验收

使用 Python 3.10+，并确认 PATH 中的 python 可以运行。解压 Codex 本地市场包后，在 market 目录运行：

```powershell
codex plugin marketplace add .
codex plugin add auditresearch@auditresearch-local
```

刷新插件或打开新聊天，选择 AuditResearch。首次验收可以请插件用 demo 策略和 baseline 模型审核「请总结公开手册」，然后用 demo 模板、种子 42 和样本上限 100 生成例库。用 baseline 和 candidate 评测刚生成的例库，门槛 ID 用 demo。开发集应从 2 条错误降至 0 条。请求导出该例库的 SFT 数据，再用 cpu 后端、种子 42 和 30 秒预算训练，用返回的任务 ID 查询结果及候选 ID。

插件的可移植清单为 plugin.json 和 mcp.json。另附 Codex 兼容清单。如果本机使用手动 MCP 配置，也可以运行 python -B -m auditresearch.mcp_server，工作目录设为插件根目录。

## 数据目录与策略配置

设置 AUDITRESEARCH_HOME 指定本地工作目录。默认使用用户目录下的 .auditresearch。registry.json 是审核负责人维护的本地 JSON，可包含以下对象：

- policies 按 ID 保存策略。每项含 version 和 rules。rules 按规则 ID 保存 scope、severity、standard。
- templates 按 ID 保存场景模板。结构可参考 examples/auditresearch/scenarios.json。每条示例有 messages、decision、rule_id、severity、approved，可选 source 和 variants。批准前先检查标签，按场景族指定 train、dev 或 holdout。
- models 按 ID 保存模型配置。规则使用 kind 为 rules 的模型。也可注册 kind 为 local_http 的回环 HTTP 接口，填写 url、version 和 timeout。端点接收 messages 与 policy，返回 decision 和 rule_ids。
- limits 按 ID 保存门槛。max_escalation_rate 和 max_latency_ms 必填。false_block_increase 默认 0。
- lora 保存可选训练设置，必填 base_model 和 max_steps，可填 max_tokens（默认 1024）及 review_timeout（默认 60 秒）。

各分区按场景族生成，训练导出只读取已批准的训练案例。跨分区文本完全重复会拒绝导出。归一化字符串相似度达到 0.94 时返回疑似重复的训练案例 ID。复核人更新模板并创建新例库，再生成数据清单。报告记录策略、数据、门槛与候选配置的内容哈希。

## 本地实验与发布

```text
python -B -m unittest discover -s tests -v
python -m auditresearch generate examples/auditresearch/scenarios.json cases.jsonl
python -m auditresearch evaluate cases.jsonl examples/auditresearch/baseline.json examples/auditresearch/candidate.json examples/auditresearch/limits.json report.json
python -m auditresearch export cases.jsonl sft.jsonl
```

正式发布由维护者保管封存例库和工作目录的访问权。聊天工具仅使用开发集。开发集通过后，在同一工作目录运行 python -m auditresearch.release holdout DEV_RUN_ID LIMITS_ID。两次评测通过且输入快照一致后，运行 python -m auditresearch.release promote DEV_RUN_ID HOLDOUT_RUN_ID。审核时使用 active 模型 ID。用 python -m auditresearch.release rollback 恢复上一个模型指针。正式模型与策略应使用版本化 ID，发布目录由单一发布维护者写入。

可选 LoRA 后端需要兼容 BF16 的 CUDA、可用的 torch、transformers、peft 和本地因果语言模型。基础模型需有与训练数据兼容的 chat template。训练和加载使用本地文件。默认 CPU 后端无第三方依赖。LoRA 步数和序列长度由注册配置限制，训练任务还会按请求的时间预算停止。以测试集复核合成示例后，再在实际基础模型上验证显存、权重和指标。
