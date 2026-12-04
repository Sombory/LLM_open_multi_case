"""Catálogo de casos de negocio ("cajas"). Agregar un caso = 1 prompt en /prompts + 1 entrada en CASES."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd
from jinja2 import Template

from .llm import LLM

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


# ----------------------------------------------------------------- prompts
def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")


def split_prompt(text: str) -> tuple[str, str]:
    """Formato de prompt: bloque [system] + bloque [user] (el último [user] manda)."""
    if "[user]" not in text:
        return "", text.strip()
    head, user = text.rsplit("[user]", 1)
    return head.replace("[system]", "", 1).strip(), user.strip()


def render(template: str, **variables) -> tuple[str, str]:
    return split_prompt(Template(template).render(**variables))


# ------------------------------------------------------------------- casos
CHURN_FEATURES = {  # columna -> descripción que ve el LLM (igual que el diccionario de la ABT)
    "antiguedad_meses": "Antigüedad (meses)",
    "consumos_mes_actual": "Consumos del mes ($)",
    "var_consumos_3m_pct": "Variación de consumos vs. 3 meses previos (%)",
    "dias_mora": "Días de mora",
    "reclamos_6m": "Reclamos últimos 6 meses",
    "productos_activos": "Productos activos",
    "usa_app": "Usa la app (1=sí)",
}


def perfil_texto(row: pd.Series, features: dict = CHURN_FEATURES) -> str:
    return "\n".join(f"- {desc}: {row[col]}" for col, desc in features.items() if col in row)


@dataclass
class Case:
    key: str
    title: str
    kind: str                                   # binary | extract | rag
    prompt: str                                 # archivo en /prompts (sin .txt)
    build_vars: Callable[[pd.Series], dict]
    target: str | None = None                   # columna con la etiqueta real (si existe)
    labels: dict[str, list[str]] = field(default_factory=dict)  # campo -> valores válidos
    pred_col: str | None = None                 # campo de la salida a comparar con target


CASES: dict[str, Case] = {
    "binario_churn": Case(
        "binario_churn", "Modelo binario con LLM: propensión a baja", "binary", "binario_churn",
        lambda r: {"perfil": perfil_texto(r), "business_date": r.get("business_date", "")},
        target="target_baja"),
    "rag_kb": Case(
        "rag_kb", "Agente RAG sobre base de conocimiento (texto no estructurado)", "rag", "rag_kb",
        lambda r: {"pregunta": r["pregunta"]},
        labels={"accion": ["responder", "derivar"]}),
    "reclamos": Case(
        "reclamos", "Clasificación de reclamos (motivo, sentimiento, urgencia)", "extract", "reclamos",
        lambda r: {"texto": r["texto"], "canal": r.get("canal", "app")},
        target="motivo_real", pred_col="motivo",
        labels={"motivo": ["desconocimiento_consumo", "cobro_indebido", "baja_producto",
                           "demora_reintegro", "problema_app", "atencion", "otro"],
                "sentimiento": ["negativo", "positivo", "neutro"],
                "urgencia": ["alta", "baja", "media"]}),
    "consumos": Case(
        "consumos", "Categorización de consumos por descriptor de comercio", "extract", "consumos",
        lambda r: {"descriptor": r["descriptor"], "monto": r.get("monto", "")},
        target="rubro_real", pred_col="rubro",
        labels={"rubro": ["supermercado", "combustible", "gastronomia", "delivery", "transporte",
                          "suscripciones_digitales", "salud_farmacia", "indumentaria",
                          "servicios_hogar", "electro_tecnologia", "viajes", "otros"]}),
}


# --------------------------------------------------------------- ejecución
def clean_labels(out: dict, labels: dict) -> dict:
    """Fuerza las etiquetas a la lista cerrada (el modelo chico a veces inventa)."""
    for k, valid in labels.items():
        v = str(out.get(k, "")).strip().lower()
        out[k] = v if v in valid else valid[-1]   # el último valor es el default
    return out


def predict_row(case: Case, row: pd.Series, llm: LLM, kb=None, template: str | None = None) -> dict:
    variables = case.build_vars(row)
    tpl = template or load_prompt(case.prompt)
    if case.kind == "rag":
        hits = kb.search(variables["pregunta"])
        variables["contexto"] = "\n\n".join(f"[{h['fuente']}]\n{h['texto']}" for h in hits)
    system, user = render(tpl, **variables)
    if case.kind == "binary":
        return {"score": llm.score_binary(system, user)}
    out = llm.chat_json(system, user)
    if case.kind == "rag":
        out["fuentes_recuperadas"] = [h["fuente"] for h in hits]
    return clean_labels(out, case.labels)


def run_case(case: Case, df: pd.DataFrame, llm: LLM, kb=None, template: str | None = None) -> pd.DataFrame:
    preds = [predict_row(case, row, llm, kb, template) for _, row in df.iterrows()]
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(preds)], axis=1)


def evaluate(case: Case, res: pd.DataFrame) -> dict:
    from sklearn import metrics as m
    if case.kind == "binary" and case.target in res:
        y, s = res[case.target], res["score"]
        fpr, tpr, thr = m.roc_curve(y, s)
        f1 = [(m.f1_score(y, s >= t), t) for t in sorted(set(s.round(3)))]
        best_f1, best_t = max(f1)
        return {"auc": m.roc_auc_score(y, s), "ks": float(max(tpr - fpr)),
                "umbral_f1": float(best_t), "f1": best_f1}
    if case.kind == "extract" and case.target in res:
        y, p = res[case.target], res[case.pred_col]
        return {"accuracy": m.accuracy_score(y, p), "f1_macro": m.f1_score(y, p, average="macro")}
    if case.kind == "rag":
        out = {"pct_derivadas": float((res["accion"] == "derivar").mean())}
        if "fuente_esperada" in res:
            out["hit_rate_retrieval"] = float(res.apply(
                lambda r: r["fuente_esperada"] in r["fuentes_recuperadas"], axis=1).mean())
        return out
    return {}


# ----------------------------------------------------------- generar prompt
def build_prompt(rol: str, tarea: str, labels: dict[str, list[str]], variables: list[str],
                 ejemplo: str = "") -> str:
    """Arma un prompt nuevo con el formato del repo, sin depender del LLM."""
    claves = "\n".join(f'- "{k}": uno de [{", ".join(v)}]' for k, v in labels.items())
    entrada = "\n".join(f"{v.capitalize()}: {{{{ {v} }}}}" for v in variables)
    return (f"[system]\nSos {rol}. {tarea}\nDevolvé SOLO un JSON con estas claves:\n{claves}\n"
            f"{('Ejemplo:' + chr(10) + ejemplo) if ejemplo else ''}\n[user]\n{entrada}\n")


def draft_prompt_with_llm(llm: LLM, necesidad: str, variables: list[str]) -> str:
    """Pide al LLM un borrador de prompt. Con 0.5B el resultado es básico:
    para esta caja conviene un modelo más grande (p. ej. Qwen2.5-7B o Bedrock)."""
    system, user = render(load_prompt("_meta_prompt"), necesidad=necesidad, variables=", ".join(variables))
    return llm.chat(system, user)
