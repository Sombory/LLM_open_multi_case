"""Entrypoint para correr un caso en un ProcessingStep de SageMaker (o local).

python -m llm_cases.batch --case reclamos --input /opt/ml/processing/input --output /opt/ml/processing/output
"""
import argparse
from pathlib import Path

import pandas as pd

from . import CASES, LLM, KnowledgeBase, LLMConfig, run_case

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=list(CASES))
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=LLMConfig.model)
    ap.add_argument("--backend", default="hf")
    ap.add_argument("--kb_dir", default=None)
    a = ap.parse_args()

    files = [f for f in Path(a.input).rglob("*") if f.suffix in (".parquet", ".csv")]
    df = pd.concat(pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f) for f in files)
    kb = KnowledgeBase(a.kb_dir) if a.kb_dir else None
    res = run_case(CASES[a.case], df, LLM(LLMConfig(model=a.model, backend=a.backend)), kb)
    Path(a.output).mkdir(parents=True, exist_ok=True)
    res.astype({c: str for c in res.columns if res[c].dtype == object}).to_parquet(
        Path(a.output) / f"{a.case}.parquet", index=False)
