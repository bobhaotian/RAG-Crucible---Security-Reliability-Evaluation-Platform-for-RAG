"""A target that builds an AWS Bedrock client (never called here)."""

import boto3
from answering import template_build

bedrock = boto3.client("bedrock-runtime")
build = template_build
