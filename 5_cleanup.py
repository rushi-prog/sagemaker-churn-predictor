"""
5_cleanup.py — delete every AWS resource this project created.

Run this when you are finished to avoid ongoing charges. Deletes in cost order:
the (per-hour) endpoint first, then its endpoint-config and model, then the S3
objects under the project prefix.

Run:  python3 5_cleanup.py
"""

import boto3

from config import AWS_REGION, ENDPOINT_NAME, PREFIX, S3_BUCKET


def _safe(action_desc: str, fn) -> None:
    """Run a delete step, reporting success or a non-fatal error."""
    try:
        fn()
        print(f"    deleted: {action_desc}")
    except Exception as exc:  # noqa: BLE001 — keep cleaning up even if one step fails
        print(f"    skipped: {action_desc} ({exc})")


def main() -> None:
    sm = boto3.client("sagemaker", region_name=AWS_REGION)
    s3 = boto3.client("s3", region_name=AWS_REGION)

    print("==> Cleaning up SageMaker resources...")

    # 1. Endpoint — the most expensive resource, delete first.
    _safe(
        f"endpoint '{ENDPOINT_NAME}'",
        lambda: sm.delete_endpoint(EndpointName=ENDPOINT_NAME),
    )

    # 2. Endpoint config (shares the endpoint name by default).
    _safe(
        f"endpoint-config '{ENDPOINT_NAME}'",
        lambda: sm.delete_endpoint_config(EndpointConfigName=ENDPOINT_NAME),
    )

    # 3. Model(s) — the deploy step auto-names the model; find and remove any
    #    that belong to this project so cleanup stays hands-off.
    def _delete_models():
        models = sm.list_models(NameContains="churn").get("Models", [])
        if not models:
            raise RuntimeError("no matching models found")
        for m in models:
            sm.delete_model(ModelName=m["ModelName"])

    _safe("SageMaker model(s) matching 'churn'", _delete_models)

    # 4. S3 objects under the project prefix.
    print("==> Cleaning up S3 objects...")

    def _delete_s3_objects():
        paginator = s3.get_paginator("list_objects_v2")
        to_delete = []
        for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=f"{PREFIX}/"):
            to_delete.extend({"Key": obj["Key"]} for obj in page.get("Contents", []))
        if not to_delete:
            raise RuntimeError("no objects found under prefix")
        # delete_objects handles up to 1000 keys per call.
        for i in range(0, len(to_delete), 1000):
            s3.delete_objects(
                Bucket=S3_BUCKET, Delete={"Objects": to_delete[i : i + 1000]}
            )

    _safe(f"S3 objects under s3://{S3_BUCKET}/{PREFIX}/", _delete_s3_objects)

    print("\nAll resources deleted. No further charges.")


if __name__ == "__main__":
    main()
