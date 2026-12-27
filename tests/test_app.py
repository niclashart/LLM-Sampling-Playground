from streamlit.testing.v1 import AppTest

from generator import SamplingParams, generate


def test_clicking_generate_shows_the_output():
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    next(n for n in app.sidebar.number_input if "Seed" in n.label).set_value(7)
    next(s for s in app.sidebar.slider if "Max new tokens" in s.label).set_value(10)

    next(b for b in app.button if "Generate" in b.label).click().run()

    assert not app.exception
    # The app's default settings are the "Balanced" preset on GPT-2 Medium.
    expected = generate(
        "The meaning of life is", SamplingParams(max_new_tokens=10, seed=7), "gpt2-medium"
    )
    assert expected.text  # an empty string would be "found" in any output
    assert any(expected.text in m.value for m in app.markdown)
    assert any("22 prompt + 10 generated = 32" in c.value for c in app.caption)
