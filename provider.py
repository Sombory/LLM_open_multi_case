"""Provider de promptfoo que usa el MISMO cliente LLM que la notebook (https://www.promptfoo.dev/docs/providers/python/).
promptfoo mantiene el worker vivo, así que el modelo se carga una sola vez."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_cases import CASES, LLM, KnowledgeBase, LLMConfig, predict_row, split_prompt  # noqa: E402

_LLM, _KB = None, None


def call_api(prompt, options, context):
    global _LLM, _KB
    cfg = options.get("config", {})
    if _LLM is None:
        _LLM = LLM(LLMConfig(**{k: v for k, v in cfg.items() if k in LLMConfig.__dataclass_fields__}))
    mode = cfg.get("mode", "chat")
    if mode == "score":                      # caso binario: devuelve la probabilidad
        return {"output": f"{_LLM.score_binary(*split_prompt(prompt)):.4f}"}
    if mode == "rag":                        # caso RAG: recupera contexto y responde
        if _KB is None:
            _KB = KnowledgeBase(Path(__file__).resolve().parents[1] / "data" / "knowledge_base")
        import json
        out = predict_row(CASES["rag_kb"], {"pregunta": context["vars"]["pregunta"]}, _LLM, _KB)
        return {"output": json.dumps(out, ensure_ascii=False)}
    return {"output": _LLM.chat(*split_prompt(prompt))}
