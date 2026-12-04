import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_cases import (CASES, LLM, KnowledgeBase, build_prompt, evaluate, load_data,  # noqa: E402
                       load_prompt, parse_json, render, run_case, split_prompt)

ROOT = Path(__file__).resolve().parents[1]
MOCK = LLM(backend="mock")


def test_split_prompt():
    s, u = split_prompt("[system]\nrol\n[user]\nhola")
    assert (s, u) == ("rol", "hola")


@pytest.mark.parametrize("key", CASES)
def test_labels_in_prompt(key):
    """Las etiquetas válidas del código tienen que estar escritas en el prompt."""
    text = load_prompt(CASES[key].prompt)
    for values in CASES[key].labels.values():
        assert all(v in text for v in values)


def test_parse_json():
    assert parse_json('bla ```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json("sin json") is None


@pytest.mark.parametrize("key", CASES)
def test_run_case_mock(key):
    case = CASES[key]
    df = load_data("sample", key).head(5)
    kb = KnowledgeBase(ROOT / "data" / "knowledge_base", embedder=None) if case.kind == "rag" else None
    res = run_case(case, df, MOCK, kb)
    assert len(res) == 5
    for field, valid in case.labels.items():
        assert res[field].isin(valid).all()
    assert isinstance(evaluate(case, run_case(case, load_data("sample", key), MOCK, kb)), dict)


def test_retrieval_tfidf():
    kb = KnowledgeBase(ROOT / "data" / "knowledge_base", embedder=None)
    assert kb.search("baja de tarjeta adicional")[0]["fuente"] == "01-baja-de-productos.md"


def test_build_prompt_renders():
    p = build_prompt("analista", "Clasificás X.", {"y": ["a", "b"]}, ["texto"])
    s, u = render(p, texto="hola")
    assert "a, b" in s and u == "Texto: hola"
