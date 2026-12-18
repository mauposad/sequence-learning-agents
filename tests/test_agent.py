import numpy as np
import pytest

from seqagents import agent, data, models


class ConstantModel:
    """Stands in for a Keras model: predict() returns a fixed value per row."""

    def __init__(self, value):
        self.value = value
        self.seen = []

    def predict(self, x, verbose=0):
        self.seen.append(np.asarray(x))
        return np.full((len(x), 1), self.value)


def test_review_probability_feeds_the_training_encoding(word_index):
    m = ConstantModel(0.25)
    p = agent.review_probability("Terrible movie.", m, word_index, maxlen=5)
    assert p == 0.25
    assert m.seen[0].tolist() == [[0, 0, 1, 303, 20]]


def test_tool_checks_compare_tokenizers(word_index):
    rows = agent.tool_checks(ConstantModel(0.5), word_index, 5000, 200)
    assert len(rows) == len(agent.REVIEWS)
    row = next(r for r in rows if r["review"].endswith("terrible. Would never watch again"))
    assert row["lab"]["oov_share"] > row["fixed"]["oov_share"]


def test_forecaster_uses_the_last_window(series_csv):
    s = data.load_series(series_csv, "2000-01-01", "2009-12-01")
    sp = data.series_split(s)
    m = ConstantModel(0.5)
    f = agent.Forecaster(m, sp)
    assert f.month == "2010-01"
    assert f.next_month() == pytest.approx(sp.inverse([0.5])[0])
    assert np.allclose(m.seen[0].ravel(), sp.scaled[-12:].ravel())


def test_message_text_handles_gemini_blocks():
    blocks = [{"type": "text", "text": "No, "}, {"type": "thinking"}, {"type": "text", "text": "x"}]
    assert agent.message_text(blocks) == "No, x"
    assert agent.message_text("plain") == "plain"
    assert agent.probability_from_reply("about a **42.2% probability**") == pytest.approx(0.422)
    assert agent.probability_from_reply("no number") is None


# ---- LangChain (optional extra) -------------------------------------------------------

langchain = pytest.importorskip("langchain")


def _fake_llm(script):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    class ToolCallingFake(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    return ToolCallingFake(messages=iter(script))


def _tools(variant, series_csv, word_index):
    sp = data.series_split(data.load_series(series_csv, "2000-01-01", "2009-12-01"))
    models.set_seed(0)
    text_model = models.build_text("lstm", maxlen=20)
    return agent.make_tools(variant, text_model, word_index,
                            agent.Forecaster(ConstantModel(0.5), sp), maxlen=20)  # fmt: skip


def test_fixed_forecast_tool_returns_its_month(series_csv, word_index):
    lab = {t.name: t for t in _tools("lab", series_csv, word_index)}
    fixed = {t.name: t for t in _tools("fixed", series_csv, word_index)}
    assert set(lab) == set(fixed) == {"review_sentiment", "forecast_next_month"}
    assert isinstance(lab["forecast_next_month"].invoke({}), float)
    out = fixed["forecast_next_month"].invoke({})
    assert out["month"] == "2010-01" and isinstance(out["index"], float)
    p = fixed["review_sentiment"].invoke({"review": "great movie"})
    assert 0 <= p <= 1
    with pytest.raises(ValueError):
        agent.make_tools("other", None, word_index, None)


def test_agent_records_tool_calls_and_reply(series_csv, word_index):
    from langchain_core.messages import AIMessage

    script = [
        AIMessage(
            content="", tool_calls=[{"name": "forecast_next_month", "args": {}, "id": "c1"}]
        ),  # fmt: skip
        AIMessage(content=[{"type": "text", "text": "About 101 in January 2010."}]),
    ]
    tools = _tools("fixed", series_csv, word_index)
    row = agent.run_prompt(agent.build_agent(_fake_llm(script), tools), agent.PROMPTS[1])
    assert row["reply"] == "About 101 in January 2010."
    assert row["tool_calls"][0]["name"] == "forecast_next_month"
    assert "2010-01" in row["tool_calls"][0]["result"]
