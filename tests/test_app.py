from html.parser import HTMLParser

import pyarrow as pa
from streamlit.testing.v1 import AppTest

from generator import SamplingParams, generate


def click_generate(max_new_tokens: int, prompt: str | None = None) -> AppTest:
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    next(n for n in app.sidebar.number_input if "Seed" in n.label).set_value(7)
    next(s for s in app.sidebar.slider if "Max new tokens" in s.label).set_value(max_new_tokens)
    if prompt is not None:
        app.text_area[0].set_value(prompt)

    return next(b for b in app.button if "Generate" in b.label).click().run()


def shown_output(app: AppTest) -> str:
    """The text a reader sees in the app's HTML output block."""
    chunks: list[str] = []
    parser = HTMLParser()
    parser.handle_data = chunks.append
    parser.feed("".join(element.proto.body for element in app.get("html")))
    parser.close()
    return "".join(chunks)


def test_clicking_generate_shows_the_output():
    app = click_generate(max_new_tokens=10)

    assert not app.exception
    # The app's default settings are the "Balanced" preset on GPT-2 Medium.
    expected = generate(
        "The meaning of life is", SamplingParams(max_new_tokens=10, seed=7), "gpt2-medium"
    )
    assert expected.text  # an empty string would be "found" in any output
    assert shown_output(app) == "The meaning of life is" + expected.text
    assert any("22 prompt + 10 generated = 32" in c.value for c in app.caption)


def test_output_is_plain_text_exactly_as_typed_and_generated(model_says):
    # Markdown characters, indentation and blank lines must all survive.
    prompt = "    # *Life* <b>is</b> &amp;\n\n    "
    continuation = " **not** `this`:\n  \n- [a](b) <i>\n\n"
    model_says(continuation)

    # The script repeats once it is used up, so only the start of the output is compared.
    app = click_generate(max_new_tokens=50, prompt=prompt)

    assert not app.exception
    assert shown_output(app).startswith(prompt + continuation)
    assert not any("**not**" in m.value for m in app.markdown)


def test_chart_makes_whitespace_inside_tokens_visible(model_says):
    model_says(" ü\tb\n\r\u00a0 c.")

    app = click_generate(max_new_tokens=10)

    assert not app.exception
    chart = app.get("vega_lite_chart")[0]  # the confidence chart comes first
    table = pa.ipc.open_stream(chart.proto.datasets[0].data.data).read_all()
    assert table["token"].to_pylist()[:6] == ["␣", "ü", "⇥", "b", "↵", "␍"]
