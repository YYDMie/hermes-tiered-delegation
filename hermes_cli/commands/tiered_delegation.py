"""Slash command registrations for tiered delegation.

Adds these commands:
    /tiered      — Show tiered delegation config and status
    /budget      — Show or reset delegation budget
    /tiers       — List all configured model tiers
    /classify    — Classify a task without executing it

To integrate into Hermes CLI, add to hermes_cli/commands.py COMMAND_REGISTRY:

    from hermes_cli.commands.tiered_delegation import register_tiered_commands
    register_tiered_commands(COMMAND_REGISTRY)
"""

from typing import Optional

# CommandDef follows Hermes conventions
# If hermes_cli.commands.CommandDef is available, use it; otherwise define a stub


class TieredCommandHandler:
    """Handlers for tiered delegation slash commands."""

    @staticmethod
    def cmd_tiered(args: str) -> str:
        """Show current tiered delegation configuration and budget status."""
        try:
            from agent.tiered_delegation import (
                get_tiered_status,
                get_tracker,
                load_tiered_config,
            )

            config = load_tiered_config()

            if not config.enabled:
                return (
                    "Tiered delegation is disabled.\n"
                    "Set tiered_delegation.enabled=true in config.yaml to enable."
                )

            status = get_tiered_status(config)
            tracker = get_tracker()
            summary = tracker.get_session_summary()
            budget = tracker.check_budget(config)

            lines = [
                "=== Tiered Delegation ===",
                f"Status: {'enabled' if status['enabled'] else 'disabled'}",
                f"Default tier: {status['default_tier']}",
                f"Classification: {status['classification_method']}",
                f"Cascade: {'on' if status['cascade_enabled'] else 'off'} "
                f"(max escalations: {status['max_escalations']})",
                "",
                f"--- Budget ({status['budget_mode']}) ---",
                f"Status: {budget}",
                f"Session cost: ${summary['total_cost_usd']:.6f}",
                f"Session calls: {summary['total_calls']}",
                f"Session tokens: {summary['total_tokens']}",
            ]

            if status['budget_mode'] != 'unlimited':
                cap = status.get('session_budget', 0)
                if cap > 0:
                    remaining = max(0, cap - summary['total_cost_usd'])
                    lines.append(f"Remaining: ${remaining:.6f} / ${cap:.2f}")

            lines.append("")
            lines.append("--- Tiers ---")
            for name, t in status['tiers'].items():
                avail = "✓" if t['available'] else "✗"
                lines.append(
                    f"  {name}: {t['model']} ({t['provider']}) {avail}"
                )
                if t.get('description'):
                    lines.append(f"    {t['description']}")
                if name in summary.get('tiers', {}):
                    u = summary['tiers'][name]
                    lines.append(
                        f"    Calls: {u['calls']}, Tokens: {u['tokens']}, "
                        f"Cost: ${u['cost']:.6f}"
                    )

            return "\n".join(lines)

        except Exception as e:
            return f"Error loading tiered delegation status: {e}"

    @staticmethod
    def cmd_budget(args: str) -> str:
        """Show or reset budget. Usage: /budget [reset]"""
        try:
            from agent.tiered_delegation import (
                get_tracker,
                load_tiered_config,
            )

            config = load_tiered_config()
            tracker = get_tracker()

            if args.strip().lower() == "reset":
                tracker.reset_session()
                return "Session budget reset. All counters back to zero."

            summary = tracker.get_session_summary()
            budget = tracker.check_budget(config)

            lines = [
                f"Budget status: {budget}",
                f"Mode: {config.budget.mode}",
                f"Session total: ${summary['total_cost_usd']:.6f}",
                f"Session calls: {summary['total_calls']}",
                f"Session tokens: {summary['total_tokens']}",
            ]

            if config.budget.mode == "session":
                cap = config.budget.session_budget_usd
                remaining = max(0, cap - summary['total_cost_usd'])
                lines.append(f"Session cap: ${cap:.2f}")
                lines.append(f"Remaining: ${remaining:.6f}")

            elif config.budget.mode == "daily":
                cap = config.budget.daily_budget_usd
                lines.append(f"Daily cap: ${cap:.2f}")

            if summary['tiers']:
                lines.append("")
                lines.append("Per-tier breakdown:")
                for tier_name, u in summary['tiers'].items():
                    lines.append(
                        f"  {tier_name}: {u['calls']} calls, "
                        f"{u['tokens']} tokens, ${u['cost']:.6f}"
                    )

            return "\n".join(lines)

        except Exception as e:
            return f"Error: {e}"

    @staticmethod
    def cmd_tiers(args: str) -> str:
        """List all configured model tiers."""
        try:
            from agent.tiered_delegation import load_tiered_config, is_tier_available

            config = load_tiered_config()
            lines = ["Configured Tiers:"]

            for name in ["simple", "medium", "complex", "reasoning"]:
                tier = config.tiers.get(name)
                if tier is None:
                    continue
                avail = is_tier_available(name, config)
                icon = "✓" if avail else "✗"
                lines.append(f"  {icon} {name}")
                lines.append(f"    Model: {tier.model} ({tier.provider})")
                lines.append(f"    Max tokens: {tier.max_tokens}")
                if tier.reasoning_effort:
                    lines.append(f"    Reasoning: {tier.reasoning_effort}")
                if tier.description:
                    lines.append(f"    {tier.description}")

            if not config.enabled:
                lines.append("\n  (tiered delegation is currently disabled)")

            return "\n".join(lines)

        except Exception as e:
            return f"Error: {e}"

    @staticmethod
    def cmd_classify(args: str) -> str:
        """Classify a task without executing it. Usage: /classify <task description>"""
        if not args.strip():
            return "Usage: /classify <task description>"

        try:
            from agent.tiered_delegation import classify_task, load_tiered_config
            import time

            config = load_tiered_config()
            t0 = time.monotonic()
            result = classify_task(args, config)
            elapsed = (time.monotonic() - t0) * 1000

            lines = [
                f"Classification: {result.tier}",
                f"Confidence: {result.confidence:.1%}",
                f"Method: {result.method}",
                f"Latency: {elapsed:.0f}ms",
            ]

            if result.signals:
                lines.append("Signals:")
                for tier, score in sorted(result.signals.items(), key=lambda x: -x[1]):
                    if score > 0:
                        lines.append(f"  {tier}: {score}")

            if result.tokens_used > 0:
                lines.append(f"Classification cost: {result.tokens_used} tokens")

            return "\n".join(lines)

        except Exception as e:
            return f"Classification error: {e}"


# ---------------------------------------------------------------------------
# Registration function — call from hermes_cli/commands.py
# ---------------------------------------------------------------------------

def register_tiered_commands(command_registry) -> None:
    """Register tiered delegation slash commands.

    Call this from hermes_cli/commands.py during CLI startup.

    Args:
        command_registry: The global CommandRegistry instance.
    """
    try:
        # Try to import the real CommandDef
        from hermes_cli.commands import CommandDef
    except ImportError:
        # Standalone mode — define a minimal CommandDef
        CommandDef = _make_stub_commanddef()

    handlers = TieredCommandHandler()

    commands = [
        {
            "name": "tiered",
            "aliases": ["td"],
            "handler": handlers.cmd_tiered,
            "description": "Show tiered delegation configuration and budget status",
            "usage": "/tiered",
        },
        {
            "name": "budget",
            "aliases": [],
            "handler": handlers.cmd_budget,
            "description": "Show or reset delegation budget. /budget reset to clear.",
            "usage": "/budget [reset]",
        },
        {
            "name": "tiers",
            "aliases": [],
            "handler": handlers.cmd_tiers,
            "description": "List all configured model tiers",
            "usage": "/tiers",
        },
        {
            "name": "classify",
            "aliases": ["cl"],
            "handler": handlers.cmd_classify,
            "description": "Classify a task's complexity tier without executing it",
            "usage": "/classify <task description>",
        },
    ]

    for cmd in commands:
        command_registry.register(CommandDef(
            name=cmd["name"],
            aliases=cmd["aliases"],
            handler=cmd["handler"],
            description=cmd["description"],
            usage=cmd["usage"],
        ))


def _make_stub_commanddef():
    """Stub CommandDef for standalone / testing use."""
    from dataclasses import dataclass, field

    @dataclass
    class CommandDef:
        name: str
        aliases: list = field(default_factory=list)
        handler: object = None
        description: str = ""
        usage: str = ""

    return CommandDef
