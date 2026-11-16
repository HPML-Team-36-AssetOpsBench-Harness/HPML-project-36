"""Prompt layout that lets the provider cache the long, fixed inputs.

Most harness calls send the MaintIE reference and annotation guidelines (about 10k tokens),
which never change. DSPy's ChatAdapter puts every input in the user message, after the
question, so no two calls share a long prefix and nothing can be cached.

`StaticFirstAdapter` moves those fixed inputs into the system message instead. The system
message then depends only on the signature, so each predictor sends the same prefix on every
call, and `make_lm` marks it for Anthropic prompt caching (cache reads cost a tenth of normal
input). The model still sees the same text under the same headings.
"""

from __future__ import annotations

from typing import Any

import dspy

STATIC_FIELDS = ("reference", "guidelines")
MOVED = "(fixed input: given in the system message under the same heading)"


class StaticFirstAdapter(dspy.ChatAdapter):
    """ChatAdapter that renders the fixed inputs once, at the end of the system message."""

    def __init__(self, static_fields: tuple[str, ...] = STATIC_FIELDS, **kwargs):
        super().__init__(**kwargs)
        self.static_fields = tuple(static_fields)

    def format(self, signature, demos: list[dict[str, Any]], inputs: dict[str, Any]) -> list[dict[str, Any]]:
        static = {k: inputs[k] for k in self.static_fields if k in signature.input_fields and k in inputs}
        if not static:
            return super().format(signature, demos, inputs)
        messages = super().format(signature, demos, {**inputs, **{k: MOVED for k in static}})
        system = messages[0] if messages else {}
        if system.get("role") != "system" or not isinstance(system.get("content"), str):
            return super().format(signature, demos, inputs)  # unexpected layout: send it uncached
        block = "\n\n".join(f"[[ ## {k} ## ]]\n{v}" for k, v in static.items())
        system["content"] += "\n\nFixed inputs, identical in every request:\n\n" + block
        return messages
