"""
2_train_model.py — launch a SageMaker training job using built-in XGBoost.

This pulls AWS's managed XGBoost container, points it at the train/validation
data uploaded in step 1, and runs a training job on a managed instance. When it
finishes, the trained model artifact lands in S3 and the job name is saved
locally so the next script can deploy it.

Run after step 1:  python3 2_train_model.py

COST WARNING: this starts a billable training instance (INSTANCE_TYPE_TRAIN).
It shuts down automatically when training completes.
"""

import boto3
import sagemaker
from sagemaker.estimator import Estimator
from sagemaker.inputs import TrainingInput
from sagemaker.image_uris import retrieve

from config import (
    AWS_REGION,
    INSTANCE_TYPE_TRAIN,
    PREFIX,
    ROLE_ARN,
    S3_BUCKET,
)

JOB_NAME_FILE = "training_job_name.txt"


def main() -> None:
    print("==> Setting up SageMaker session...")
    boto_session = boto3.Session(region_name=AWS_REGION)
    session = sagemaker.Session(boto_session=boto_session)

    # The managed XGBoost container image for this region.
    container = retrieve("xgboost", region=AWS_REGION, version="1.7-1")
    print(f"    XGBoost container: {container}")

    output_path = f"s3://{S3_BUCKET}/{PREFIX}/output"
    print(f"    Model output path: {output_path}")
    print("    COST WARNING: a billable training instance is about to start.")

    xgb = Estimator(
        image_uri=container,
        role=ROLE_ARN,
        instance_count=1,
        instance_type=INSTANCE_TYPE_TRAIN,
        output_path=output_path,
        sagemaker_session=session,
    )

    xgb.set_hyperparameters(
        objective="binary:logistic",
        num_round=100,
        max_depth=5,
        eta=0.2,
        eval_metric="auc",
    )

    # Data channels: SageMaker XGBoost reads CSV with the label in column 0.
    train_input = TrainingInput(
        f"s3://{S3_BUCKET}/{PREFIX}/train/train.csv", content_type="text/csv"
    )
    validation_input = TrainingInput(
        f"s3://{S3_BUCKET}/{PREFIX}/validation/validation.csv", content_type="text/csv"
    )

    print("==> Starting training job (this can take a few minutes)...")
    xgb.fit({"train": train_input, "validation": validation_input})

    job_name = xgb.latest_training_job.name
    print("\n==> Training complete.")
    print(f"    Training job name: {job_name}")
    print(f"    Model artifact:    {xgb.model_data}")

    with open(JOB_NAME_FILE, "w", encoding="utf-8") as fh:
        fh.write(job_name)
    print(f"    Saved job name to {JOB_NAME_FILE}")
    print("    Next: python3 3_deploy_endpoint.py")


if __name__ == "__main__":
    main()
