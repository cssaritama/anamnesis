# Deploying ANAMNESIS to Google Cloud Run (Optional Alternative to Render)

Render (`render.yaml`) is the primary €0 deployment blueprint. If you prefer serverless deployment on **Google Cloud Run** (stays within the Always Free monthly allowance at low portfolio traffic):

```bash
export PROJECT_ID="your-gcp-project-id"
export REGION="europe-west1"

gcloud builds submit --tag "gcr.io/${PROJECT_ID}/anamnesis:v1"

gcloud run deploy anamnesis \
  --image "gcr.io/${PROJECT_ID}/anamnesis:v1" \
  --platform managed \
  --region "${REGION}" \
  --allow-unauthenticated \
  --port 9696 \
  --memory 1Gi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 2
```

Verify the deployed URL:

```bash
curl -fsS "https://<your-cloud-run-url>/health"
python test_service.py --url "https://<your-cloud-run-url>"
```

## Notes
- The container respects the `$PORT` environment variable automatically.
- No secrets, databases, or persistent volumes are required — inference is fully stateless.
