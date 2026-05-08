# hermes-tiered-delegation

**Hermes Agent 分级模型委托模块** — 让贵模型做规划，便宜模型做执行。

核心理念来自社区共识：**智力贵，执行便宜**。贵的模型（Opus）只跑规划和路由这 2 步，便宜模型（Haiku/Sonnet）跑剩下所有执行工作。预期降本 60-80%，质量不降。

---

## 设计原则

整个模块基于社区研究和生产案例提炼出 5 条核心原则：

### 1. 智力贵，执行便宜

来自 [AT&T 降本 90% 的生产案例](https://techorange.com/2026/03/02/att-ai-orchestration/) 和 [Anthropic Advisor Tool 降本 85%](https://blockchain.news/PostAMP?id=anthropic-advisor-tool-cuts-ai-agent-costs)：

> 只有规划和路由需要强模型，执行可以用便宜的。

```
贵模型跑 2 步：规划 + 分类
便宜模型跑剩下：查找、编码、验证、报告
```

体现在实现上：

- `classify_task()` — 用 Haiku 分类，不是 Opus（省 50-100×）
- `cascade_invoke()` — 从 simple 起步，不是从 complex 起步
- 分类缓存 300 秒 — 同一任务不重复花钱

### 2. 预测式路由 > 级联重试

来自 [CASTER 论文](https://arxiv.org/abs/2503.07575) 的核心发现：

> 传统做法"先试便宜的，失败换贵的"会产生双重计费惩罚。在调用前就预测该用哪个模型更优。

我们的实现：

- 分类器在 delegation **之前**运行，不是在失败之后
- 规则层覆盖 ~80% 任务（<1ms，零 API 成本）
- LLM 层兜底 ~20% 模糊任务（<200ms，Haiku 成本）
- 级联只在**真正失败**时才触发，不在"分类不准"时触发

### 3. 有拓扑 > 无拓扑

来自 [Google DeepMind 的研究数据](https://www.morphllm.com/multi-agent-orchestration)：

> 没有拓扑结构的多 Agent 系统，错误被放大 17 倍。79% 的多 Agent 失败来自协调问题，不是模型能力问题。

我们的实现：

- 不是让多个子 Agent 互相通信（N² 沟通路径）
- 采用 **星型拓扑**：主 Agent → 子 Agent → 返回结果
- 子 Agent 之间不通信，避免协调失败

### 4. 架构 > 模型大小

来自 [CMU Motus 框架](https://en.theblockbeats.news/flash/341345) 的数据：

> 多模型编排达到 79% SWE-bench，超过单 Opus 4.6（75.8%），成本不到一半。好架构用小模型能超过单一强大模型。

体现在：

- 不是什么都丢给最强模型
- 而是把任务拆成 4 级：simple → medium → complex → reasoning
- 每一级用"刚好够用"的模型

### 5. 零侵入 > 大重构

工程原则：Hermes 已有 delegation toolset、credential pools、profiles，推倒重来不现实。

- 不改 `run_agent.py` 主循环
- 不改现有 `delegate_task` 函数签名
- 只新增一个 `delegate_tiered` 工具 + 一个配置块
- 关闭 `tiered_delegation.enabled` 完全回退到原有行为

---

## 架构全景

```
                       ┌──────────────────────────────────┐
                       │       Hermes Agent 主进程          │
                       │  模型: Claude Opus 4.6 (贵)       │
                       │                                  │
                       │  run_conversation()  ← 不改       │
                       │    │                             │
                       │    │ 遇到需要委派的任务              │
                       │    ▼                             │
                       │  delegate_tiered(task) ← 新工具    │
                       └──────────────┬───────────────────┘
                                      │
        ┌─────────────────────────────┼─────────────────────────────┐
        │          agent/tiered_delegation/ (新增，零侵入)            │
        │                                                          │
        │  ① classifier.classify_task(task)                        │
        │     │                                                     │
        │     ├─ 规则层: 关键词+长度+结构特征 → <1ms, 80% 命中       │
        │     └─ LLM层: Haiku分类 → ~200ms, 20% 兜底                │
        │     │                                                     │
        │     ▼                                                     │
        │  ClassificationResult {tier:"complex", confidence:0.85}    │
        │     │                                                     │
        │  ② router.resolve_tier_model("complex")                   │
        │     │                                                     │
        │     └─ 查 config → Opus + provider + 凭证池 → ModelConfig │
        │     │                                                     │
        │  ③ cascade.cascade_invoke(task, start_tier="complex")     │
        │     │                                                     │
        │     ├─ 执行 → 成功? → 返回结果                             │
        │     ├─ 失败 + timeout? → 升级到 reasoning → 重试           │
        │     └─ 失败 + auth_error? → 不升级，直接报错               │
        │     │                                                     │
        │  ④ cost_tracker.record_usage(tier, tokens, cost)          │
        │     │                                                     │
        │     └─ SQLite 持久化 + 预算检查 (ok/warn/exhausted)        │
        │                                                          │
        │  返回 CascadeResult {success, final_tier, total_cost}     │
        └──────────────────────────────────────────────────────────┘
                                      │
                                      ▼
                         主 Agent 拿到结果，继续工作
```

---

## 关键设计决策对照

| 决策 | 我们的选择 | 社区依据 |
|------|-----------|---------|
| 分类方式 | 规则 + LLM 混合 | [Koda #159](https://github.com/lijunzh/koda/issues/159): 按阶段路由模型；[CASTER](https://arxiv.org/abs/2503.07575): 预测优于级联 |
| 分类模型 | Haiku（便宜模型） | [BudgetMLAgent](https://ui.adsabs.harvard.edu/abs/2024arXiv241107464G): 94.2% 降本 |
| 升级策略 | 线性升级（非并行广播） | Google DeepMind: 并行广播成本 ×N，线性只付需要的 |
| 预算模式 | session / daily / per_task | [AT&T](https://techorange.com/2026/03/02/att-ai-orchestration/): 预算控制是刚需 |
| 可升级错误 | 仅 timeout + rate_limit | [Anthropic Advisor Tool](https://blockchain.news/PostAMP?id=anthropic-advisor-tool-cuts-ai-agent-costs): 只在卡住时求助贵的 |
| 不可升级错误 | auth / bad_request / budget | 社区共识: 这些错误升级也没用 |
| 最小侵入 | 不改主循环，只加工具 | 工程实践: 可先做 Skill 再进核心 |
| 向后兼容 | 关闭 enabled 完全回退 | 社区实践: 新功能不能破坏现有行为 |

---

## 与社区方案的差异

### vs Anthropic Advisor Tool（便宜驱动 + 贵的救场）

```
Anthropic:  Haiku 驱动 → 卡住 → Opus 救场
本项目:     Opus 规划 → 分类 → Haiku/Sonnet 执行 → 失败 → Opus 救场
```

本项目的选择更偏向 **[Koda](https://github.com/lijunzh/koda/issues/159) + [CMU Motus](https://en.theblockbeats.news/flash/341345)** 的思路：

- Hermes 的主 Agent 本身就要做规划和路由（贵的已经在跑了）
- 分类和执行分离后，贵的模型跑 1 次分类，便宜的跑 N 次执行
- 比"便宜的跑 N 次再让贵的救场"更可控 — 贵的在开始就做了全局判断

### vs OpenClaw ClawRouter

```
OpenClaw:  14维特征 + Sigmoid 置信度 + 本地分类 → 选模型
本项目:    规则(<1ms) + LLM 兜底 → 选模型 → 失败级联
```

- OpenClaw 的 ClawRouter 是纯本地分类（100% 无 API 调用）
- 本项目加了 LLM 兜底，处理规则覆盖不到的模糊任务
- 本项目多了级联回退 + 预算控制两层

---

## 文件结构

```
hermes-tiered-delegation/
├── agent/tiered_delegation/         # 核心模块包
│   ├── __init__.py                  # 公开 API
│   ├── schema.py                    # 数据模型 (ClassificationResult, CascadeResult, TierUsage)
│   ├── config.py                    # 配置加载/校验/热重载 (TieredDelegationConfig)
│   ├── classifier.py                # 混合分类器 (规则 + LLM)
│   ├── _llm_utils.py                # 轻量 LLM 调用 (不依赖 agent loop)
│   ├── router.py                    # 按 tier 解析模型/provider/凭证
│   ├── cascade.py                   # 级联回退执行
│   └── cost_tracker.py              # 成本追踪 + 预算控制 (单例模式)
├── tools/
│   └── tiered_delegation.py         # 工具注册 (delegate_tiered + budget_status)
├── hermes_cli/commands/
│   └── tiered_delegation.py         # 斜杠命令 (/tiered /budget /tiers /classify)
└── tests/
    └── test_tiered_delegation.py    # 48 个测试
```

---

## 安装

将对应目录合并到 Hermes Agent 源码树：

```
agent/tiered_delegation/  →  ~/.hermes/hermes-agent/agent/tiered_delegation/
tools/tiered_delegation.py  →  ~/.hermes/hermes-agent/tools/tiered_delegation.py
hermes_cli/commands/tiered_delegation.py  →  ~/.hermes/hermes-agent/hermes_cli/commands/
```

在 `hermes_cli/commands.py` 中注册命令：

```python
from hermes_cli.commands.tiered_delegation import register_tiered_commands
register_tiered_commands(COMMAND_REGISTRY)
```

## 配置

在 `config.yaml` 中添加 `tiered_delegation` 块：

```yaml
tiered_delegation:
  enabled: true
  default_tier: auto                # auto | simple | medium | complex | reasoning

  tiers:
    simple:
      model: claude-haiku-4-5
      provider: anthropic
      max_tokens: 4096
      description: "单步查找、格式化、翻译、基础问答"

    medium:
      model: claude-sonnet-4-6
      provider: anthropic
      max_tokens: 8192
      description: "多步任务、代码编写、摘要、结构化输出"

    complex:
      model: claude-opus-4-6
      provider: anthropic
      max_tokens: 16384
      description: "架构设计、调试、重构、分析"

    reasoning:
      model: claude-opus-4-6
      provider: anthropic
      reasoning_effort: high
      max_tokens: 32768
      description: "数学证明、逻辑推理、研究级分析"

  classification:
    method: hybrid                   # rule | llm | hybrid
    llm_model: claude-haiku-4-5      # 分类用的便宜模型
    llm_provider: anthropic
    max_input_chars: 4000
    cache_ttl_seconds: 300
    heuristic_confidence_threshold: 0.6

  cascade:
    enabled: true
    max_escalations: 2               # 最多升级 2 次
    retry_on_timeout: true
    retry_on_rate_limit: true
    retry_on_bad_output: false

  budget:
    mode: session                    # session | daily | per_task | unlimited
    session_budget_usd: 0.50
    daily_budget_usd: 2.00
    warn_at_pct: 80

  cost_tracking:
    log_to_state: true               # 写入 SQLite
    log_csv: false
```

## 斜杠命令

| 命令 | 功能 | 示例 |
|------|------|------|
| `/tiered` | 显示配置和预算状态 | — |
| `/budget` | 查看花费/剩余预算 | `/budget reset` 重置 |
| `/tiers` | 列出所有 tier 及对应模型 | — |
| `/classify` | 测试分类结果（不执行） | `/classify design a distributed cache` |

## 使用方式

### Agent 自动调用

主 Agent 通过 function calling 调用 `delegate_tiered` 工具：

```
主 Agent 思考: "这个任务可以委派给子 Agent"
→ 调用 delegate_tiered(task="review security.py", tier="auto")
→ 系统自动: 分类 → 选模型 → 执行 → 记账
→ 返回结果给主 Agent
```

### 手动指定 tier

```python
# 强制用便宜模型做简单任务
delegate_tiered(task="translate README to Spanish", tier="simple")

# 强制用贵的做复杂分析
delegate_tiered(task="audit auth module for vulnerabilities", tier="complex")
```

---

## 测试

```bash
cd hermes-tiered-delegation
python -m pytest tests/test_tiered_delegation.py -v
# 48 passed in 0.07s
```

覆盖范围：

| 测试类 | 数量 | 覆盖 |
|--------|------|------|
| TestSchema | 7 | tier ladder, dataclass 默认值 |
| TestConfig | 6 | 加载/校验/向后兼容 |
| TestClassifier | 8 | 空文本/简单/中等/复杂/推理/缓存/混合 |
| TestRouter | 5 | 模型解析/错误处理/状态查询 |
| TestCostTracker | 6 | 单例/记录/预算预警/耗尽/估算/聚合 |
| TestCascade | 4 | 自动tier/显式tier/错误tier/成本字段 |
| TestIntegration | 4 | 端到端pipeline/预算阻塞/工具JSON/状态工具 |
| TestSlashCommands | 7 | 所有 4 个命令 + 边界情况 |

---

## 参考资料

本项目的设计参考了以下社区研究和案例：

- [Anthropic Launches Advisor Tool Cutting AI Agent Costs by 85%](https://blockchain.news/PostAMP?id=anthropic-advisor-tool-cuts-ai-agent-costs) — 2026.04
- [AT&T AI Orchestration: 降本 90%、每日处理 270 亿 Token](https://techorange.com/2026/03/02/att-ai-orchestration/) — 2026.03
- [CMU Motus: Multi-Model Orchestration SWE-bench 79%, 成本降 50%](https://en.theblockbeats.news/flash/341345) — 2026
- [CASTER: Context-Aware Routing, 40-80% 降本](https://arxiv.org/abs/2503.07575) — 2025
- [Uno-Orchestra: Parsimonious Agent Routing via Selective Delegation](https://arxiv.org/html/2605.05007v1) — 2026.05
- [Multi-Agent Orchestration: Patterns That Work (and 3 That Don't)](https://www.morphllm.com/multi-agent-orchestration) — 2026
- [BudgetMLAgent: 94.2% 降本](https://ui.adsabs.harvard.edu/abs/2024arXiv241107464G) — 2024
- [Koda: Model-routed sub-agents #159](https://github.com/lijunzh/koda/issues/159) — GitHub
- [Budget-Aware Model Routing with Hard Cost Caps](https://www.agentic-patterns.com/patterns/budget-aware-model-routing-with-hard-cost-caps/) — OpenAI Codex, 2026

## License

MIT
