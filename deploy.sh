#!/usr/bin/env bash
# Deploy di nordlys-forecast sul servizio Cloud Run forecast-test, letto dal frontend di test
# (../nordlys-frontend, servizio frontend-test: VITE_FORECAST_URL e la CSP di nginx.conf puntano qui).
# Idempotente: crea cio' che manca (secret della chiave, service account), poi build e deploy.
#
# Build remota: `gcloud run deploy --source .` manda la cartella a Cloud Build (Dockerfile qui accanto,
# .gcloudignore decide cosa parte: mai .env ne' .venv). Docker in locale non serve.
#
# Una sola istanza, sempre attiva (--min-instances 1 --max-instances 1): la cache delle previsioni e'
# in memoria, e ogni istanza nuova riscarica 5 anni di storico (~183 richieste dei 7.500 al mese del piano
# Free di Metal Sentinel). Vedi README.md, "Deploy su Cloud Run".
set -euo pipefail
cd "$(dirname "$0")"

PROJECT="nordlys-464009"
REGION="europe-west1"
SERVICE="forecast-test"
SA="forecast-web@$PROJECT.iam.gserviceaccount.com"
SECRET="metal-sentinel-api-key"
# Cloud Run da' a ogni servizio due URL: il frontend di test puo' chiamare da entrambi.
# Piu' il frontend in sviluppo (vite, porta 5173): in locale si legge questo servizio invece di
# avviare il forecast, che a ogni riavvio riscaricherebbe lo storico consumando la quota.
ORIGINS="https://frontend-test-521567958093.europe-west1.run.app,https://frontend-test-ddy6f6oypa-ew.a.run.app,http://localhost:5173,http://127.0.0.1:5173"
G=(--project "$PROJECT" --quiet)

echo "==> Secret: $SECRET"
# Creato una volta dalla chiave in .env (la stessa dello sviluppo locale), senza stamparla.
if ! gcloud secrets describe "$SECRET" "${G[@]}" >/dev/null 2>&1; then
  KEY=$(grep -E '^METAL_SENTINEL_API_KEY=' .env 2>/dev/null | tail -1 | cut -d= -f2- | tr -d "\"'" || true)
  [[ -n "$KEY" ]] || { echo "Secret $SECRET assente e nessuna METAL_SENTINEL_API_KEY in .env" >&2; exit 1; }
  printf %s "$KEY" | gcloud secrets create "$SECRET" --data-file=- --replication-policy=automatic "${G[@]}"
  unset KEY
fi

echo "==> Service account: $SA"
# Un account suo e non quello di default del progetto (roles/editor): legge la chiave e nient'altro.
# Il servizio non chiama altre API Google: i pesi del modello sono nell'immagine.
gcloud iam service-accounts describe "$SA" "${G[@]}" >/dev/null 2>&1 \
  || gcloud iam service-accounts create forecast-web --display-name "nordlys-forecast (forecast-test)" "${G[@]}"
gcloud secrets add-iam-policy-binding "$SECRET" --member "serviceAccount:$SA" \
  --role roles/secretmanager.secretAccessor "${G[@]}" >/dev/null

echo "==> Build e deploy: $SERVICE"
# ^@^: separatore di --set-env-vars, perche' ALLOWED_ORIGINS contiene virgole.
gcloud run deploy "$SERVICE" --source . --region "$REGION" \
  --memory 1Gi --cpu 1 --min-instances 1 --max-instances 1 \
  --service-account "$SA" \
  --set-secrets "METAL_SENTINEL_API_KEY=$SECRET:latest" \
  --set-env-vars "^@^ALLOWED_ORIGINS=$ORIGINS" \
  --allow-unauthenticated "${G[@]}"

URL=$(gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)' "${G[@]}")
echo "==> Online: $URL/forecast"
