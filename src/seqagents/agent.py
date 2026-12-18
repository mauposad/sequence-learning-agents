"""Part 5: a LangChain agent that answers with the trained models as tools.

Two tool sets:

* ``lab`` reproduces the notebook's tools: ``text.lower().split()`` tokenization, and a
  forecast returned as a bare number;
* ``fixed`` (extension) strips punctuation the way the IMDB word index was built (so
  "terrible." is the known word "terrible", not out-of-vocabulary), and returns the
  forecast together with the month it is for, so the agent cannot misdate it.

The model-facing helpers here need only Keras; LangChain is imported lazily so the rest of
the package (and its tests) run without the optional ``[agent]`` extra.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from . import data

SYSTEM_PROMPT = "You are an agent helping me with movie reviews and my utility prices"

#: the notebook's three prompts, verbatim (typos included)
PROMPTS = (
    "Here is a short movie request. Do you think it is positive? This movie was terrible. "
    "Would never watch again",
    "What will my utility output be for next month?",
    "This summer's heat wave was awful. What should utilites expect next month?",
)

#: reviews scored directly through both tokenizers
REVIEWS = (
    "This movie was was outright terrible",
    "This movie was terrible. Would never watch again",
    "This movie was terrible would never watch again",
    "Boring, predictable and far too long.",
    "An absolute delight. Beautifully shot, and the cast is wonderful!",
    "I expected to hate it, but it won me over.",
)


@dataclass
class Forecaster:
    """The trained series LSTM plus what it needs to forecast the month after the data."""

    model: object  # keras.Model
    split: data.SeriesSplit

    @property
    def month(self) -> str:
        return (self.split.series.index[-1] + pd.DateOffset(months=1)).strftime("%Y-%m")

    def next_month(self) -> float:
        lb = self.split.look_back
        window = self.split.scaled[-lb:].reshape(1, lb, 1)
        return float(self.split.inverse(self.model.predict(window, verbose=0))[0])


def review_probability(
    text: str,
    model,
    word_index: dict[str, int],
    vocab_size: int = 5000,
    maxlen: int = 200,
    strip_punctuation: bool = True,
) -> float:
    """P(positive) from the text LSTM for one raw review."""
    row = data.encode_review(text, word_index, vocab_size, maxlen, strip_punctuation)
    return float(model.predict(row, verbose=0).ravel()[0])


def tool_checks(model, word_index: dict[str, int], vocab_size: int, maxlen: int) -> list[dict]:
    """Each review through the lab tokenizer and the fixed one."""
    out = []
    for text in REVIEWS:
        row = {"review": text}
        for name, strip in (("lab", False), ("fixed", True)):
            row[name] = {
                "p_positive": review_probability(
                    text, model, word_index, vocab_size, maxlen, strip
                ),  # fmt: skip
                "oov_share": data.oov_rate(
                    text, word_index, vocab_size, strip_punctuation=strip
                ),  # fmt: skip
            }
        out.append(row)
    return out


def make_tools(
    variant: str,
    text_model,
    word_index: dict[str, int],
    forecaster: Forecaster,
    vocab_size: int = 5000,
    maxlen: int = 200,
) -> list:
    """LangChain tools for the ``lab`` or ``fixed`` variant (needs the [agent] extra)."""
    from langchain.tools import tool

    if variant not in ("lab", "fixed"):
        raise ValueError(f"unknown tool variant {variant!r}")
    strip = variant == "fixed"

    @tool
    def review_sentiment(review: str) -> float:
        """Turns raw text into word indices (lowercase, index + 3, words outside the top 5000 ->
        2, put the start token 1 in front, pad to 200) and returns the probability that the
        review is positive"""
        return review_probability(review, text_model, word_index, vocab_size, maxlen, strip)

    if variant == "lab":

        @tool
        def forecast_next_month() -> float:
            """Reuses the starter's forecast lines (last window, then
            scaler.inverse_transform(model.predict(...))) with Model B2 and returns the next
            month's forecast in index units. The data ends in December 2023 so the forecast is
            for January 2024"""
            return forecaster.next_month()

    else:

        @tool
        def forecast_next_month() -> dict:
            """Forecast US electric and gas utility output (FRED IPG2211A2N, index units) for
            the month after the model's data ends. Returns the month the forecast is for
            (YYYY-MM) and the value. The data is historical: tell the user which month the
            forecast covers, which may not be the current calendar month."""
            return {
                "month": forecaster.month,
                "index": round(forecaster.next_month(), 2),
                "series": "FRED IPG2211A2N",
            }

    return [review_sentiment, forecast_next_month]


def message_text(content) -> str:
    """Final reply text: Gemini returns a list of content blocks, other providers a string."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def run_prompt(agent, prompt: str) -> dict:
    """Invoke the agent once; return the reply and every tool call with its result."""
    response = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
    messages = response["messages"]
    calls = []
    results = {getattr(m, "tool_call_id", None): m.content for m in messages
               if getattr(m, "type", "") == "tool"}  # fmt: skip
    for m in messages:
        for tc in getattr(m, "tool_calls", None) or []:
            calls.append({"name": tc["name"], "args": tc["args"],
                          "result": results.get(tc.get("id"))})  # fmt: skip
    return {"prompt": prompt, "reply": message_text(messages[-1].content), "tool_calls": calls}


def build_agent(llm, tools: list):
    from langchain.agents import create_agent

    return create_agent(model=llm, tools=tools, system_prompt=SYSTEM_PROMPT)


def init_llm(provider: str, model: str, temperature: float):
    from langchain.chat_models import init_chat_model

    return init_chat_model(model, model_provider=provider, temperature=temperature)


def run_transcripts(
    llm_factory: Callable[[], object], tools_by_variant: dict[str, list]
) -> dict[str, list[dict]]:
    """The notebook's prompts against each tool variant (a fresh agent per variant)."""
    return {
        variant: [run_prompt(build_agent(llm_factory(), tools), p) for p in PROMPTS]
        for variant, tools in tools_by_variant.items()
    }


def probability_from_reply(reply: str) -> float | None:
    """The first percentage quoted in a reply, as a probability (for the summary table)."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", reply)
    return float(m.group(1)) / 100 if m else None
