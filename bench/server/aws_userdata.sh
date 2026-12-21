#!/bin/bash
# EC2 user-data for the fast-GPU server A/B (bench/server/aws-plan.md). {BUCKET} and {SCRIPT_SHA256} are filled at
# launch. The instance profile may only read serverab_aws.py and write out/* in that bucket. The 3 h shutdown comes
# first; the instance is launched with InstanceInitiatedShutdownBehavior=terminate, so any shutdown terminates it.
shutdown -h +180
exec > /var/log/serverab.log 2>&1
set -x
export DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1
upload_log() { aws s3 cp --only-show-errors /var/log/serverab.log s3://{BUCKET}/out/serverab.log || true; }
trap 'upload_log; shutdown -h now' EXIT
command -v pip3 || { apt-get update -y && apt-get install -y python3-pip python3-venv; }
if ! command -v aws; then
  pip3 install --quiet --target /opt/serverab/awscli awscli
  printf '#!/bin/sh\nPYTHONPATH=/opt/serverab/awscli exec python3 -m awscli "$@"\n' > /usr/local/bin/aws
  chmod +x /usr/local/bin/aws
fi
aws --version
mkdir -p /opt/serverab/out && cd /opt/serverab
aws s3 cp --only-show-errors s3://{BUCKET}/serverab_aws.py serverab_aws.py
echo '{SCRIPT_SHA256}  serverab_aws.py' | sha256sum -c - || exit 1
nvidia-smi
upload_log
SERVERAB_S3=s3://{BUCKET}/out/ timeout 10200 python3 serverab_aws.py
