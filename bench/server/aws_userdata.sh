#!/bin/bash
# EC2 user-data for the fast-GPU server A/B (bench/server/aws-plan.md). Placeholders in braces are filled at launch
# with presigned S3 URLs, so the instance has no credentials. The 3 h shutdown comes first; the instance is launched
# with InstanceInitiatedShutdownBehavior=terminate, so any shutdown terminates it.
shutdown -h +180
exec > /var/log/serverab.log 2>&1
set -x
upload_log() { curl -sS --max-time 60 -X PUT --upload-file /var/log/serverab.log '{LOG_PUT_URL}' || true; }
trap 'upload_log; shutdown -h now' EXIT
export DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1
command -v pip3 || { apt-get update -y && apt-get install -y python3-pip python3-venv; }
mkdir -p /opt/serverab/out && cd /opt/serverab
curl -fsS --max-time 120 -o serverab_aws.py '{SCRIPT_GET_URL}'
echo '{SCRIPT_SHA256}  serverab_aws.py' | sha256sum -c - || exit 1
nvidia-smi
SERVERAB_PUT_URL='{RESULT_PUT_URL}' SERVERAB_PUT_URL_PARTIAL='{PARTIAL_PUT_URL}' timeout 10200 python3 serverab_aws.py
