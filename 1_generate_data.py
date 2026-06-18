"""
1_generate_data.py — generate a realistic synthetic churn dataset and upload to S3.

Customer-churn prediction is a classic business ML problem: given how a
customer uses a service, predict whether they will leave. Here we synthesise a
believable dataset (the churn label depends on the features in sensible ways,
not at random), split it, and upload it to S3 in the format SageMaker's
built-in XGBoost expects: NO header row, and the target column FIRST.

Run this first:  python3 1_generate_data.py
"""

import io

import boto3
import numpy as np
import pandas as pd

from config import (
    AWS_REGION,
    N_SAMPLES,
    PREFIX,
    RANDOM_SEED,
    S3_BUCKET,
    TARGET_COLUMN,
)


def generate_dataframe() -> pd.DataFrame:
    """Build a DataFrame of synthetic customers with a realistic churn label."""
    rng = np.random.default_rng(RANDOM_SEED)

    # --- Raw features -----------------------------------------------------
    tenure = rng.integers(1, 73, size=N_SAMPLES)               # 1..72 months
    monthly_charges = rng.uniform(20, 120, size=N_SAMPLES)     # USD/month
    num_products = rng.integers(1, 6, size=N_SAMPLES)          # 1..5 products
    support_calls = rng.integers(0, 11, size=N_SAMPLES)        # 0..10 calls
    last_login_days = rng.integers(1, 181, size=N_SAMPLES)     # 1..180 days

    # total_charges ~ tenure * monthly_charges, plus a little noise.
    noise = rng.normal(0, 30, size=N_SAMPLES)
    total_charges = np.maximum(tenure * monthly_charges + noise, 0.0)

    # --- Churn probability: a hand-built logit so churn is *explained* ----
    # Start from a baseline, then push the probability up or down based on
    # the behavioural signals described in the spec.
    logit = np.full(N_SAMPLES, -1.1)                           # baseline (~25%)
    logit += np.where(support_calls > 5, 1.2, 0.0)            # many calls -> churn
    logit += np.where(last_login_days > 60, 1.1, 0.0)        # inactive -> churn
    logit += np.where(tenure < 6, 1.0, 0.0)                  # new & shaky -> churn
    logit -= np.where(num_products >= 3, 0.9, 0.0)          # stickier -> stay
    logit -= np.where(tenure > 24, 0.8, 0.0)               # loyal -> stay

    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.uniform(0, 1, size=N_SAMPLES) < prob).astype(int)

    df = pd.DataFrame(
        {
            "tenure": tenure,
            "monthly_charges": monthly_charges.round(2),
            "total_charges": total_charges.round(2),
            "num_products": num_products,
            "support_calls": support_calls,
            "last_login_days": last_login_days,
            TARGET_COLUMN: churn,
        }
    )
    return df


def to_xgboost_csv(df: pd.DataFrame) -> str:
    """
    Return CSV text in SageMaker XGBoost format: target column FIRST, no header.
    """
    ordered = df[[TARGET_COLUMN] + [c for c in df.columns if c != TARGET_COLUMN]]
    return ordered.to_csv(index=False, header=False)


def upload(s3, csv_text: str, key: str) -> str:
    """Upload CSV text to s3://BUCKET/key and return the S3 URI."""
    s3.put_object(Bucket=S3_BUCKET, Key=key, Body=csv_text.encode("utf-8"))
    uri = f"s3://{S3_BUCKET}/{key}"
    print(f"    uploaded {uri}")
    return uri


def main() -> None:
    print("==> Generating synthetic churn dataset...")
    df = generate_dataframe()
    churn_rate = df[TARGET_COLUMN].mean()
    print(f"    {len(df)} rows generated | churn rate: {churn_rate:.1%}")

    # 80/20 split (shuffled, reproducible).
    shuffled = df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    split = int(len(shuffled) * 0.8)
    train_df = shuffled.iloc[:split]
    val_df = shuffled.iloc[split:]
    print(f"    train rows: {len(train_df)} | validation rows: {len(val_df)}")

    print("==> Uploading to S3...")
    s3 = boto3.client("s3", region_name=AWS_REGION)
    train_uri = upload(s3, to_xgboost_csv(train_df), f"{PREFIX}/train/train.csv")
    val_uri = upload(s3, to_xgboost_csv(val_df), f"{PREFIX}/validation/validation.csv")

    print("\n==> Done.")
    print(f"    Train data:      {train_uri}")
    print(f"    Validation data: {val_uri}")
    print("    Next: python3 2_train_model.py")


if __name__ == "__main__":
    main()
