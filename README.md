# Customer Churn Prediction on AWS SageMaker

An end-to-end machine-learning pipeline that **trains and deploys a real churn
model on AWS SageMaker**. It generates a realistic customer dataset, trains an
XGBoost classifier on a managed instance, deploys the model as a **live REST
endpoint**, queries it for predictions, and tears everything down to avoid
charges.

---

## What this does

**Churn** is when a customer stops using a service. Predicting it is one of the
most valuable ML use cases in business: keeping an existing customer is far
cheaper than acquiring a new one, so if you can flag who is *about to leave*,
you can intervene (a discount, a call, a better plan) before they go.

This project predicts churn from six behavioural signals — how long someone has
been a customer, what they pay, how many products they hold, how often they
call support, and how recently they logged in. It uses SageMaker's built-in
**XGBoost** algorithm (a gradient-boosted decision-tree model that consistently
wins on tabular data) and exposes the trained model as a real-time endpoint that
returns a churn probability for any customer you send it.

---

## Architecture

```
Local Machine
      |
      v
Generate dataset (CSV)            1_generate_data.py
      |
      v
Upload to S3 (training bucket)
      |
      v
SageMaker Training Job            2_train_model.py
  (built-in XGBoost)
      |
      v
SageMaker Model
  (trained artifact in S3)
      |
      v
SageMaker Endpoint                3_deploy_endpoint.py
  (live REST API)
      |
      v
Query endpoint                    4_predict.py
  (customer data -> churn score)
      |
      v
Cleanup all resources             5_cleanup.py
```

---

## Prerequisites

- An **AWS account** with permission to use SageMaker, S3, IAM, and CloudWatch.
- The **AWS CLI** installed and configured (`aws configure`).
- **Python 3.11** locally.
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

---

## AWS resources to create manually

These are intentionally **not** automated — set them up once:

| # | Resource | Where / Details |
|---|----------|-----------------|
| 1 | **S3 bucket** for SageMaker data | AWS Console → S3. Any globally-unique name. |
| 2 | **SageMaker IAM execution role** | AWS Console → IAM → Roles → *SageMaker* use case. |
| 3 | **Attach `iam_policy.json`** to that role | AWS Console → IAM. Replace `YOUR_ACCOUNT_ID`, `YOUR_REGION`, `YOUR_S3_BUCKET` first. |
| 4 | **Fill in `config.py`** | Set `AWS_REGION`, `S3_BUCKET`, `ROLE_ARN`. |

---

## Run order

Run the scripts **in order**. Steps 1→4 build the pipeline; step 5 tears it down.

```bash
python3 1_generate_data.py     # generate data + upload to S3
python3 2_train_model.py       # train XGBoost on SageMaker
python3 3_deploy_endpoint.py   # deploy the live endpoint
python3 4_predict.py           # query the endpoint
python3 5_cleanup.py           # delete everything when done
```

---

## Expected output

- **Step 1** — prints the row count and churn rate (~30%), then the two S3 URIs
  for `train.csv` and `validation.csv`.
- **Step 2** — streams the training job log; on success prints the training job
  name and the model-artifact S3 path. Validation AUC appears in the log
  (typically **> 0.85** on this dataset).
- **Step 3** — prints the live endpoint name once deployment finishes (a few
  minutes) and writes `endpoint_name.txt`.
- **Step 4** — prints each test customer's features, churn probability, and a
  verdict (`⚠️  LIKELY TO CHURN` / `✅  LIKELY TO STAY`).
- **Step 5** — prints a deletion line per resource, ending with
  `All resources deleted. No further charges.`

---

## Cost warning

A deployed endpoint runs continuously and bills **~$0.05/hour** on
`ml.t2.medium` (training instances bill only while the job runs). **Always run
`python3 5_cleanup.py` when you are done** — it deletes the endpoint, model, and
S3 objects so charges stop.

---

## What to explore next

- **Hyperparameter tuning** — use SageMaker Automatic Model Tuning to search
  `max_depth`, `eta`, and `num_round` for a better AUC.
- **SageMaker Pipelines** — wire steps 1→3 into a single reproducible,
  versioned pipeline.
- **Model Monitor** — track data drift on the live endpoint and alert when
  incoming traffic stops looking like the training data.

---

## Resume bullet

> "Built and deployed an end-to-end ML churn prediction pipeline on AWS
> SageMaker — trained an XGBoost model on synthetic customer data, deployed a
> live inference endpoint, and automated resource cleanup; achieved >85% AUC on
> validation set."
