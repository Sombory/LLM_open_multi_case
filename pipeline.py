"""Esqueleto de pipeline batch: get-data-sf (query) -> llm-inference (caso elegido).

Sigue el patrón de los repos de DS (PipelineUtils, Processor, ProcessingStep). Validar con MLOps:
nombres de imágenes, SDK (sagemaker.core v3) y convención de nombres de steps.
"""
from nx_ml_platform.sdk import PipelineUtils  # SDK interno
from sagemaker.core.processing import Processor
from sagemaker.core.shapes import ProcessingInput, ProcessingOutput, ProcessingS3Input, ProcessingS3Output
from sagemaker.mlops.workflow.steps import ProcessingStep

from llm_cases.data import s3_path


def build_steps(passed_args, cfg, role, network_config, pipeline_session, params_query,
                cache_config, retry_policies, processing_date: str, case: str = "reclamos"):
    pu = PipelineUtils(config=passed_args)
    name = cfg["project"]["project_name"]
    raw_path = f"{s3_path(cfg, 'data', 'batch-inference', processing_date, stage='raw')}/{case}"
    out_path = f"{s3_path(cfg, 'data', 'batch-inference', processing_date, stage='inference')}/{case}"

    get_data = ProcessingStep(
        name=f"{name[:10]}-{case}-query",
        step_args=Processor(
            role=role, image_uri=pu.resolve_image(cfg["images"]["get_data"]), instance_count=1,
            instance_type=cfg["instance_types"]["query"], network_config=network_config,
            sagemaker_session=pipeline_session, env={"PARAMS_QUERY": params_query},
        ).run(
            arguments=["--bucket", cfg["buckets"]["code"], "--key", pu.build_query_s3_key(f"inference/{case}"),
                       "--secret_name", cfg["snowflake_secret_name"], "--region_name", cfg["region"],
                       "--output_format", "parquet"],
            outputs=[ProcessingOutput(output_name="data", s3_output=ProcessingS3Output(
                s3_uri=raw_path, local_path="/opt/ml/processing/output/data", s3_upload_mode="EndOfJob"))]),
        cache_config=cache_config, retry_policies=retry_policies)

    llm_step = ProcessingStep(
        name=f"{name[:10]}-{case}-llm",
        step_args=Processor(
            role=role, image_uri=pu.resolve_image(cfg["images"]["llm_inference"]), instance_count=1,
            instance_type=cfg["instance_types"]["llm_cpu"], network_config=network_config,
            sagemaker_session=pipeline_session,
            entrypoint=[  # validar el parámetro en la versión del SDK
               "python", "-m", "llm_cases.batch", "--case", case, "--model", cfg["llm"]["model"],
                        "--input", "/opt/ml/processing/input", "--output", "/opt/ml/processing/output"],
        ).run(
            inputs=[ProcessingInput(input_name="data", s3_input=ProcessingS3Input(
                s3_uri=raw_path, local_path="/opt/ml/processing/input", s3_data_type="S3Prefix",
                s3_input_mode="File"))],
            outputs=[ProcessingOutput(output_name="preds", s3_output=ProcessingS3Output(
                s3_uri=out_path, local_path="/opt/ml/processing/output", s3_upload_mode="EndOfJob"))]),
        retry_policies=retry_policies, depends_on=[get_data])
    return [get_data, llm_step]
