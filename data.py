"""Carga de datos con la convención de paths de los repos de DS (ver 01-create-dataset)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = ROOT / "resources" / "based-config.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def s3_path(cfg: dict, layer: str, pipeline_type: str, processing_date: str, stage: str = "raw") -> str:
    """s3://<bucket_data>/<repository>/<build_id>/data/<stage>/<pipeline_type>/<processing_date>
    layer: 'data' o 'code' (bucket)."""
    p = cfg["project"]
    bucket = cfg["buckets"][layer]
    return "/".join(["s3:/", bucket, p["repository_name"], p["build_id"], "data", stage,
                     pipeline_type, processing_date])


def load_data(source: str, case_key: str, cfg: dict | None = None, **kw) -> pd.DataFrame:
    """source:
    - "sample"   : CSV sintético de /data/sample (sin datos reales)
    - "file"     : kw path=<.csv|.parquet local>
    - "s3"       : parquet generado por el pipeline create-dataset (kw processing_date, pipeline_type)
    - "snowflake": corre /queries/experiments/<case_key>.sql (kw business_date) con el secreto de Secrets Manager
    """
    if source == "sample":
        return pd.read_csv(ROOT / "data" / "sample" / f"{case_key}.csv")
    if source == "file":
        path = kw["path"]
        return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    if source == "s3":  # requiere s3fs y rol con acceso al bucket
        return pd.read_parquet(s3_path(cfg, "data", kw.get("pipeline_type", "create-dataset"),
                                       kw["processing_date"]))
    if source == "snowflake":
        return _from_snowflake(cfg, case_key, kw["business_date"])
    raise ValueError(f"source no soportado: {source}")


def _from_snowflake(cfg: dict, case_key: str, business_date: str) -> pd.DataFrame:
    """Para exploración. En el pipeline productivo esto lo hace la imagen get-data-sf."""
    import json

    import boto3
    import snowflake.connector
    secret = json.loads(boto3.client("secretsmanager", region_name=cfg["region"])
                        .get_secret_value(SecretId=cfg["snowflake_secret_name"])["SecretString"])
    sql = (ROOT / "queries" / "experiments" / f"{case_key}.sql").read_text()
    with snowflake.connector.connect(**secret) as con:   # el secreto trae user/account/warehouse/etc.
        return con.cursor().execute(sql, {"business_date": business_date}).fetch_pandas_all()
