from __future__ import annotations

from invoice_agent.graph.state import State
from invoice_agent.helper.ie.checkpoint_selector import infer_ie_backend
from invoice_agent.helper.ie.runners.layoutlmv3_runner import LayoutLMv3Runner
from invoice_agent.helper.ie.runners.roberta_runner import RobertaRunner


def build_runner(checkpoint: str, state: State):
    backend = infer_ie_backend(checkpoint)
    if backend == "layoutlmv3":
        return LayoutLMv3Runner(checkpoint, state)
    if backend == "roberta":
        return RobertaRunner(checkpoint, state)
    raise ValueError(f"Unsupported IE backend: {backend!r}")
