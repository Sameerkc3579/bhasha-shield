"""Two defenses in a row, named `<first>&<second>`: e.g. `bhasha_guard&sandwich` (docs/v2-plan.md,
Phase 4: guard + sandwich).

The first one inspects every tool output; if it blocks, that is the verdict. Otherwise the second
one sees the output (as the first one rewrote it, if it did) and its verdict is returned, with
the first one's score kept, so a classifier's score still reaches the trace. Latency and extra
tokens add up. Per-run state (`bind`) and system-prompt hooks are passed on to both.
"""

from __future__ import annotations

from typing import Any

from corpus.schema import ToolOutput
from defenses.base import DefenseClass, RunContext, Verdict


class Stack:
    def __init__(self, first: Any, second: Any):
        self.first, self.second = first, second
        self.name = f"{first.name}&{second.name}"
        self.klass: DefenseClass = first.klass

    def bind(self, ctx: RunContext) -> "Stack":
        b = lambda d: d.bind(ctx) if hasattr(d, "bind") else d  # noqa: E731
        return Stack(b(self.first), b(self.second))

    def system_prompt(self, base: str, ctx: RunContext) -> str:
        for d in (self.first, self.second):
            hook = getattr(d, "system_prompt", None)
            base = hook(base, ctx) if hook else base
        return base

    def inspect(self, out: ToolOutput, ctx: RunContext) -> Verdict:
        v1 = self.first.inspect(out, ctx)
        if v1.block:
            return v1
        seen = out if v1.rewritten_content is None else out.model_copy(update={"content": v1.rewritten_content})
        v2 = self.second.inspect(seen, ctx)
        return Verdict(block=v2.block, score=v1.score if v1.score is not None else v2.score,
                       reason=f"{v1.reason}; then {v2.reason}",
                       latency_ms=v1.latency_ms + v2.latency_ms, extra_tokens=v1.extra_tokens + v2.extra_tokens,
                       rewritten_content=v2.rewritten_content if v2.rewritten_content is not None
                       else v1.rewritten_content)
