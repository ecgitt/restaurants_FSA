#!/bin/bash
# Helper script to create/update the Cloud Run Job for Weekly Fetch.
# Usage: ./scripts/create_cloud_run_job.sh [IMAGE_URL]
set -euo pipefail

PROJECT_ID="${GOOGLE_CLOUD_PROJECT:-filipegracio-ai-learning}"
IMAGE_URL="${1:-europe-west2-docker.pkg.dev/${PROJECT_ID}/cloud-run-source-deploy/restaurants-fsa:latest}"
REGION="europe-west2"
JOB_NAME="fetch-weekly"
SERVICE_ACCOUNT="fsa-fetch-weekly-sa@${PROJECT_ID}.iam.gserviceaccount.com"

echo "Creating/Updating Cloud Run Job: ${JOB_NAME} using image: ${IMAGE_URL}"

if gcloud run jobs describe "${JOB_NAME}" --region "${REGION}" --project "${PROJECT_ID}" >/dev/null 2>&1; then
    gcloud run jobs update "${JOB_NAME}" \
        --project "${PROJECT_ID}" \
        --image "${IMAGE_URL}" \
        --command "python" \
        --args="-m","app.cron.fetch_weekly" \
        --region "${REGION}" \
        --memory 1Gi \
        --task-timeout 3600s \
        --service-account "${SERVICE_ACCOUNT}" \
        --set-env-vars "GOOGLE_CLOUD_PROJECT=${PROJECT_ID}"
else
    gcloud run jobs create "${JOB_NAME}" \
        --project "${PROJECT_ID}" \
        --image "${IMAGE_URL}" \
        --command "python" \
        --args="-m","app.cron.fetch_weekly" \
        --region "${REGION}" \
        --memory 1Gi \
        --task-timeout 3600s \
        --service-account "${SERVICE_ACCOUNT}" \
        --set-env-vars "GOOGLE_CLOUD_PROJECT=${PROJECT_ID}"
fi
