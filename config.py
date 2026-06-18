# config.py — edit these values before running any script.
#
# Every script in this project imports its settings from here, so there is
# exactly ONE place to configure resource names. Do not hardcode bucket
# names, ARNs, or regions anywhere else.

AWS_REGION = "us-east-1"                # change to your region
S3_BUCKET = "YOUR_S3_BUCKET"            # your SageMaker data bucket (must already exist)
PREFIX = "churn-predictor"              # S3 "folder" prefix for all project objects
ROLE_ARN = "YOUR_SAGEMAKER_ROLE_ARN"    # SageMaker execution role ARN

# Training config
INSTANCE_TYPE_TRAIN = "ml.m5.large"     # free-tier eligible for training
INSTANCE_TYPE_DEPLOY = "ml.t2.medium"   # cheapest deploy instance
MODEL_NAME = "churn-xgboost"
ENDPOINT_NAME = "churn-predictor-endpoint"

# Data config
N_SAMPLES = 1000                        # number of customer records to generate
RANDOM_SEED = 42

# Feature column order — the single source of truth for the schema.
# XGBoost is trained with `churn` as the FIRST column; these are the
# FEATURE columns (everything except the target) in the exact order the
# model expects at inference time.
FEATURE_COLUMNS = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "num_products",
    "support_calls",
    "last_login_days",
]
TARGET_COLUMN = "churn"
