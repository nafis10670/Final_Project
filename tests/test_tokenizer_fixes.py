"""Per-family tokenizer fixes (docs/decisions_paper.md P28, P29): fixed chat-template date and pad token.

The first tests use a small stand-in tokenizer and run anywhere. The last test loads the real Llama 3.2 tokenizer
and is skipped unless the pinned revision is in the local Hugging Face cache (on GAIVI, after the download).
"""

from pathlib import Path

import jinja2
import pytest

from loradiv.utils import apply_tokenizer_fixes, load_config, resolve_config

REPO = Path(__file__).resolve().parents[1]
LLAMA_BASE = REPO / "configs" / "paper" / "l1b_base.yaml"

# The date logic of the Llama 3.2 template, shortened: today's date unless date_string is defined.
DATE_TEMPLATE = ('{%- if not date_string is defined %}{%- set date_string = strftime_now("%d %b %Y") %}{%- endif %}'
                 "Today Date: {{ date_string }}|{{ messages[0]['content'] }}")


class StandIn:
    """The three tokenizer attributes that apply_tokenizer_fixes reads or writes."""

    def __init__(self, template, pad=None, vocab=("<pad>", "<eos>")):
        self.chat_template, self.pad_token, self._vocab = template, pad, {t: i for i, t in enumerate(vocab)}

    def get_vocab(self):
        return self._vocab


def render(template):
    env = jinja2.Environment()
    env.globals["strftime_now"] = lambda fmt: "01 Jan 2099"   # the "today" that must not reach the prompt
    return env.from_string(template).render(messages=[{"role": "user", "content": "hi"}])


def test_date_is_fixed_and_the_fix_is_idempotent():
    assert render(DATE_TEMPLATE) == "Today Date: 01 Jan 2099|hi"   # unfixed: the date of the day
    model_cfg = {"chat_template_date": "26 Jul 2024", "pad_token": "<pad>"}
    tok = apply_tokenizer_fixes(StandIn(DATE_TEMPLATE), model_cfg)
    assert render(tok.chat_template) == "Today Date: 26 Jul 2024|hi"
    once = tok.chat_template
    assert apply_tokenizer_fixes(tok, model_cfg).chat_template == once   # a saved tokenizer is not prefixed twice


def test_date_fix_needs_a_template_with_date_string():
    with pytest.raises(ValueError, match="date_string"):
        apply_tokenizer_fixes(StandIn("{{ messages[0]['content'] }}", pad="<pad>"), {"chat_template_date": "26 Jul 2024"})


def test_pad_token_is_set_and_checked():
    assert apply_tokenizer_fixes(StandIn("t"), {"pad_token": "<pad>"}).pad_token == "<pad>"
    with pytest.raises(ValueError, match="not in the vocabulary"):
        apply_tokenizer_fixes(StandIn("t"), {"pad_token": "<missing>"})
    with pytest.raises(ValueError, match="no pad token"):
        apply_tokenizer_fixes(StandIn("t"), {})


def test_qwen_configs_change_nothing():
    # Semester and 1.5B configs set neither key: the template and the pad token stay as loaded.
    tok = apply_tokenizer_fixes(StandIn(DATE_TEMPLATE, pad="<eos>"), {"name": "Qwen/x", "revision": None})
    assert tok.chat_template == DATE_TEMPLATE and tok.pad_token == "<eos>"


def test_real_llama_tokenizer():
    from loradiv.data import prompt_token_ids
    from loradiv.utils import load_tokenizer
    model_cfg = resolve_config(load_config(LLAMA_BASE))["model"]
    try:
        tok = load_tokenizer(model_cfg)
    except Exception as err:   # gated model not downloaded here
        pytest.skip(f"Llama 3.2 tokenizer not available: {type(err).__name__}")
    ids = prompt_token_ids(tok, "Write a poem.")
    text = tok.decode(ids)
    assert "Today Date: 26 Jul 2024" in text
    assert ids.count(tok.bos_token_id) == 1   # the template adds BOS; nothing adds a second one
    assert text.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
    assert tok.pad_token_id == 128004
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    assert tok.pad_token_id != eot and tok.pad_token_id != tok.eos_token_id   # P29: never EOS
