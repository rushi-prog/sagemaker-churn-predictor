"""
4_predict.py — query the live endpoint with sample customers.

Sends three hand-picked customers (one clearly at-risk, one clearly loyal, one
borderline) to the deployed endpoint and prints the churn probability plus a
human-readable verdict.

Run after step 3:  python3 4_predict.py
"""

import boto3

from config import AWS_REGION, FEATURE_COLUMNS

ENDPOINT_NAME_FILE = "endpoint_name.txt"

# Three test customers, keyed by the SAME feature order the model trained on.
# (tenure, monthly_charges, total_charges, num_products, support_calls, last_login_days)
TEST_CUSTOMERS = [
    {
        "label": "At-risk (new, many calls, inactive)",
        "tenure": 2,
        "monthly_charges": 95.0,
        "total_charges": 190.0,
        "num_products": 1,
        "support_calls": 8,
        "last_login_days": 90,
    },
    {
        "label": "Loyal (long tenure, multi-product, active)",
        "tenure": 60,
        "monthly_charges": 65.0,
        "total_charges": 3900.0,
        "num_products": 4,
        "support_calls": 0,
        "last_login_days": 3,
    },
    {
        "label": "Borderline (mid tenure, average usage)",
        "tenure": 14,
        "monthly_charges": 70.0,
        "total_charges": 980.0,
        "num_products": 2,
        "support_calls": 4,
        "last_login_days": 45,
    },
]


def to_csv_row(customer: dict) -> str:
    """Render a customer as a CSV line in the exact training feature order."""
    return ",".join(str(customer[col]) for col in FEATURE_COLUMNS)


def main() -> None:
    try:
        with open(ENDPOINT_NAME_FILE, encoding="utf-8") as fh:
            endpoint_name = fh.read().strip()
    except FileNotFoundError:
        raise SystemExit(
            f"'{ENDPOINT_NAME_FILE}' not found. Run 3_deploy_endpoint.py first."
        )

    print(f"==> Querying endpoint: {endpoint_name}\n")
    runtime = boto3.client("sagemaker-runtime", region_name=AWS_REGION)

    for customer in TEST_CUSTOMERS:
        csv_row = to_csv_row(customer)
        response = runtime.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType="text/csv",
            Body=csv_row,
        )
        score = float(response["Body"].read().decode())
        verdict = "⚠️  LIKELY TO CHURN" if score >= 0.5 else "✅  LIKELY TO STAY"

        print(f"Customer: {customer['label']}")
        print(f"    features ({', '.join(FEATURE_COLUMNS)}) = {csv_row}")
        print(f"    churn probability = {score:.4f}")
        print(f"    verdict = {verdict}\n")

    print("==> Done. Run 5_cleanup.py when finished to stop endpoint charges.")


if __name__ == "__main__":
    main()
