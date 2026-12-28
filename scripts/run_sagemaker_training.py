
import argparse
import boto3

from sagemaker.core.helper.session_helper import Session
from sagemaker.core.training.configs import (
    SourceCode,
    Compute,
    InputData
)
from sagemaker.core.shapes import (
    OutputDataConfig,
    StoppingCondition
)
from sagemaker.train import ModelTrainer


# --------------------------------------------------
# 1. AWS CONFIGURATION
# --------------------------------------------------

REGION = "us-east-1"

ACCOUNT_ID = "213527446472"

BUCKET_NAME = "adult-income-mlops-213527446472"

ROLE_ARN = (
    "arn:aws:iam::213527446472:role/service-role/"
    "AmazonSageMaker-ExecutionRole-20261211T230144"
)

TRAINING_IMAGE = (
    "683313688378.dkr.ecr.us-east-1.amazonaws.com/"
    "sagemaker-scikit-learn:1.4-2-cpu-py3"
)

TRAIN_S3_URI = (
    f"s3://{BUCKET_NAME}/data/processed/train/"
)

TEST_S3_URI = (
    f"s3://{BUCKET_NAME}/data/processed/test/"
)

OUTPUT_S3_URI = (
    f"s3://{BUCKET_NAME}/sagemaker-output/"
)


# --------------------------------------------------
# 2. VERIFY AWS ACCOUNT AND S3 INPUT FILES
# --------------------------------------------------

def verify_aws_resources(boto_session):

    print("\nChecking AWS configuration...")

    sts = boto_session.client("sts")

    identity = sts.get_caller_identity()

    actual_account = identity["Account"]

    print("AWS account:", actual_account)
    print("AWS region:", REGION)

    if actual_account != ACCOUNT_ID:
        raise RuntimeError(
            "AWS account does not match the configured account."
        )

    s3 = boto_session.client("s3")

    required_files = [
        "data/processed/train/train.csv",
        "data/processed/test/test.csv"
    ]

    for key in required_files:

        s3.head_object(
            Bucket=BUCKET_NAME,
            Key=key
        )

        print("S3 file verified:", key)

    print("AWS account and S3 input files verified.")


# --------------------------------------------------
# 3. CREATE SAGEMAKER TRAINING CONFIGURATION
# --------------------------------------------------

def create_trainer():

    print("\nCreating SageMaker training configuration...")

    boto_session = boto3.Session(
        region_name=REGION
    )

    verify_aws_resources(boto_session)

    sm_session = Session(
        boto_session=boto_session
    )

    # Source code to be uploaded to SageMaker
    source_code = SourceCode(
        source_dir="src",
        command="python sagemaker_train.py",
        ignore_patterns=[
            ".git",
            "__pycache__",
            "*.pyc"
        ]
    )

    # Training compute
    compute = Compute(
        instance_type="ml.m5.large",
        instance_count=1,
        volume_size_in_gb=30
    )

    # Maximum training runtime: 30 minutes
    stopping_condition = StoppingCondition(
        max_runtime_in_seconds=1800
    )

    # S3 output destination
    output_config = OutputDataConfig(
        s3_output_path=OUTPUT_S3_URI
    )

    # Create ModelTrainer
    trainer = ModelTrainer(

        training_image=TRAINING_IMAGE,

        role=ROLE_ARN,

        sagemaker_session=sm_session,

        base_job_name="adult-income-training",

        source_code=source_code,

        compute=compute,

        stopping_condition=stopping_condition,

        output_data_config=output_config
    )

    # Define training and testing input channels
    input_data = [

        InputData(
            channel_name="train",
            data_source=TRAIN_S3_URI,
            content_type="text/csv"
        ),

        InputData(
            channel_name="test",
            data_source=TEST_S3_URI,
            content_type="text/csv"
        )
    ]

    print("Training image:", TRAINING_IMAGE)
    print("Training data:", TRAIN_S3_URI)
    print("Testing data:", TEST_S3_URI)
    print("Output location:", OUTPUT_S3_URI)
    print("Instance type: ml.m5.large")

    return trainer, input_data


# --------------------------------------------------
# 4. DRY RUN OR ACTUAL TRAINING
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Adult Income SageMaker training launcher"
    )

    parser.add_argument(
        "--submit",
        action="store_true",
        help="Submit the actual AWS SageMaker training job"
    )

    args = parser.parse_args()

    trainer, input_data = create_trainer()

    if not args.submit:

        print("\nRunning SageMaker DRY RUN...")

        trainer.train(
            input_data_config=input_data,
            dry_run=True,
            wait=False,
            logs=False
        )

        print("\nDRY RUN VALIDATION PASSED.")
        print("No SageMaker training job was submitted.")

    else:

        print("\nSubmitting AWS SageMaker training job...")

        print("This operation can incur AWS charges.")

        training_job = trainer.train(
            input_data_config=input_data,
            wait=True,
            logs=True
        )

        print("\nSageMaker training execution finished.")
        print("Training job result:", training_job)


if __name__ == "__main__":

    main()
