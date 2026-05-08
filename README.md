# hermes-tiered-delegation

Hermes Agent 分级模型委托模块 — 让贵模型（Opus）做规划，便宜模型（Haiku/Sonnet）做执行。

## 核心思路

```
主 Agent (贵模型)  →  自动分类任务复杂度  →  选择合适模型执行  →  失败自动升级
    Opus                simple/medium/           Haiku→Sonnet→Opus     级联回退
                        complex/reasoning
```

## 功能

- **混合分类器**：规则（<1ms）+ LLM 兜底，支持 4 级复杂度
- **分级路由**：每 tier 独立配置 model/provider/凭证
- **级联回退**：便宜模型失败 → 自动升级到更强的模型重试
- **成本追踪**：SQLite 持久化 + CSV 导出
- **预算控制**：session / daily / per_task 三种模式 + 预警
- **斜杠命令**：`/tiered` `/budget` `/tiers` `/classify`

## 安装

将以下目录合并到 Hermes Agent 源码树：

```
agent/tiered_delegation/  →  ~/.hermes/hermes-agent/agent/tiered_delegation/
tools/tiered_delegation.py  →  ~/.hermes/hermes-agent/tools/tiered_delegation.py
hermes_cli/commands/tiered_delegation.py  →  ~/.hermes/hermes-agent/hermes_cli/commands/tiered_delegation.py
```

然后在 `hermes_cli/commands.py` 中注册命令：

```python
from hermes_cli.commands.tiered_delegation import register_tiered_commands
register_tiered_commands(COMMAND_REGISTRY)
```

在 `config.yaml` 中启用：

```yaml
tiered_delegation:
  enabled: true
  # ... 其余配置见 plan 文档
```

## 配置示例

```yaml
tiered_delegation:
  enabled: true
  default_tier: auto

  tiers:
    simple:
      model: claude-haiku-4-5
      provider: anthropic
      max_tokens: 4096
    medium:
      model: claude-sonnet-4-6
      provider: anthropic
      max_tokens: 8192
    complex:
      model: claude-opus-4-6
      provider: anthropic
      max_tokens: 16384
    reasoning:
      model: claude-opus-4-6
      provider: anthropic
      max_tokens: 32768
      reasoning_effort: high

  classification:
    method: hybrid
    llm_model: claude-haiku-4-5

  cascade:
    enabled: true
    max_escalations: 2

  budget:
    mode: session
    session_budget_usd: 0.50
```

## 测试

```bash
python -m pytest tests/test_tiered_delegation.py -v
# 48 passed
```

## License

MIT
