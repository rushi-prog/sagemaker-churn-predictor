"""
3_deploy_endpoint.py — deploy the trained model as a live SageMaker endpoint.

Reads the training job name saved in step 2, re-attaches to that finished job,
and deploys its model artifact behind a real-time REST endpoint you can query.

Run after step 2:  python3 3_deploy_endpoint.py

COST WARNING: an endpoint runs 24/7 and bills per hour until you delete it.
Always run 5_cleanup.py when you are done.
"""

import boto3
import sagemaker
from sagemaker.estimator import Estimator

from config import AWS_REGION, ENDPOINT_NAME, INSTANCE_TYPE_DEPLOY

JOB_NAME_FILE = "training_job_name.txt"
ENDPOINT_NAME_FILE = "endpoint_name.txt"


def main() -> None:
    try:
        with open(JOB_NAME_FILE, encoding="utf-8") as fh:
            job_name = fh.read().strip()
    except FileNotFoundError:
        raise SystemExit(
            f"'{JOB_NAME_FILE}' not found. Run 2_train_model.py first."
        )

    print(f"==> Re-attaching to training job: {job_name}")
    boto_session = boto3.Session(region_name=AWS_REGION)
    session = sagemaker.Session(boto_session=boto_session)
    xgb = Estimator.attach(job_name, sagemaker_session=session)

    print(f"==> Deploying endpoint '{ENDPOINT_NAME}' on {INSTANCE_TYPE_DEPLOY}...")
    print("    COST WARNING: this endpoint bills per hour until deleted.")
    print("    Deployment can take several minutes...")

    xgb.deploy(
        initial_instance_count=1,
        instance_type=INSTANCE_TYPE_DEPLOY,
        endpoint_name=ENDPOINT_NAME,
    )

    print("\n==> Endpoint is live.")
    print(f"    Endpoint name: {ENDPOINT_NAME}")
    print("    REMEMBER: run 5_cleanup.py to stop charges when finished.")

    with open(ENDPOINT_NAME_FILE, "w", encoding="utf-8") as fh:
        fh.write(ENDPOINT_NAME)
    print(f"    Saved endpoint name to {ENDPOINT_NAME_FILE}")
    print("    Next: python3 4_predict.py")


if __name__ == "__main__":
    main()
