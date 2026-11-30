# nordlys-forecast

HTTP backend che prevede i prezzi dei metalli con Timestral-28M (Mistral), eseguito in locale su CPU.
I prezzi giornalieri arrivano da [Metal Sentinel](https://metal-sentinel.com) via RapidAPI (fonte: quotazioni spot Kitco).
Le previsioni si rigenerano automaticamente ogni giorno (UTC).

## API

Un solo endpoint: `GET /forecast`. Restituisce prezzi storici e previsione Timestral di tutti i metalli.

| Parametro | Default | |
|---|---|---|
| `horizon` | `30` | `30` o `60` giorni lavorativi (i metalli non quotano nel weekend) |
| `history_days` | `120` | giorni lavorativi di storico inclusi (0–600) |
| `metals` | tutti | filtro opzionale, es. `metals=gold,rhodium` |

Metalli: `gold`, `platinum`, `rhodium` (USD/troy oz).

```json
{
  "model": "timestral-28m",
  "horizon": 30,
  "metals": [
    {
      "metal": "gold", "name": "Gold", "unit": "USD/troy oz",
      "generated_at": "2026-11-27T09:00:00+00:00",
      "last_observation": {"date": "2026-11-26", "price": 3571.7},
      "history":  [{"date": "2026-06-10", "price": 3402.5}, ...],
      "forecast": [{"date": "2026-11-27", "p10": 3480.1, "p25": 3530.4, "p50": 3585.8, "p75": 3640.3, "p90": 3690.9}, ...]
    }
  ],
  "errors": {}
}
```

Il prezzo giornaliero è la media tra `ask` e `bid` di Metal Sentinel (i campi `close`/`mid` dello storico sono vuoti),
fino a ieri: il giorno in corso è escluso. Le quotazioni palesemente errate (oltre il 20% dalla mediana dei giorni vicini,
tipiche del rodio nei giorni festivi) vengono scartate e sostituite dal prezzo precedente.

Se un metallo fallisce compare in `errors` e gli altri arrivano comunque (HTTP 200).
Per 15 minuti quel metallo non viene richiesto di nuovo all'API. `422` per parametri non validi; `502` solo se falliscono tutti i metalli richiesti.

La prima chiamata del giorno scarica i prezzi e calcola le previsioni (~25 s). Le successive arrivano dalla cache in memoria.

## Modello

Le bande (P10–P90) sono quelle di Timestral-28M su 5 anni di storico. Alla traiettoria si aggiungono due componenti
stimate dai dati e applicate a tutti i quantili:

- **trend**: pendenza degli ultimi 120 giorni lavorativi, smorzata (φ = 0,95) così da non proseguire all'infinito;
- **stagionalità**: rendimento medio di ogni mese dell'anno negli anni di storico, al 50% (il profilo è rumoroso).

Scelte con un backtest su oro, platino e rodio (circa 140 previsioni per orizzonte, ultimi 2 anni): rispetto a
Timestral da solo l'errore è +0,8% a 30 giorni e −1,1% a 60, con circa il doppio di movimento della curva.
Trend pieno o stagionalità al 100% peggioravano l'errore dal 6% al 30%. Le componenti si regolano in `src/forecast.py`.

## Metal Sentinel

- `/metal-history` restituisce al massimo 30 giorni per chiamata: 5 anni di storico sono ~61 chiamate per metallo,
  ~183 per i 3 metalli, eseguite in parallelo.
- Piano Free: 7.500 richieste/mese. Lo storico arriva ad almeno 5 anni fa.
- Su RapidAPI i percorsi non hanno il prefisso `/api` della documentazione ufficiale (`/metal-history`, non `/api/metal-history`).
- Nichel, alluminio, piombo, zinco e rame sono esclusi: al 27/11/2026 il loro storico restituisce un errore del fornitore
  (`relation "cagg_hades_base_metal_1d" does not exist`). Stagno non disponibile.

## Configurazione (variabili d'ambiente)

| Variabile | Default | |
|---|---|---|
| `METAL_SENTINEL_API_KEY` | — | obbligatoria (chiave RapidAPI) |
| `METAL_SENTINEL_HISTORY_DAYS` | `1826` | giorni di calendario di storico (ogni 30 giorni = 1 chiamata per metallo); sotto ~2 anni la stagionalità viene disattivata |
| `ALLOWED_ORIGINS` | vuoto (CORS disattivato) | origini del frontend separate da virgola |
| `METAL_SENTINEL_BASE_URL` | `https://metal-sentinel.p.rapidapi.com` | |
| `MODEL_PATH` | `mistralai/Timestral-28M` | nell'immagine Docker punta ai pesi già inclusi |

## Sviluppo locale

```bash
uv sync
uv run --env-file .env src/api.py    # http://localhost:8080/docs
```

`.env` (escluso da git e dall'immagine Docker) contiene `METAL_SENTINEL_API_KEY`.

## Deploy su Cloud Run

`./deploy.sh` fa tutto: secret della chiave (da `.env`, se manca), service account dedicato, build remota e deploy sul
servizio `forecast-test`, aperto in CORS al frontend di test (`frontend-test`) e al frontend in sviluppo (`localhost:5173`). I passi a mano, per un altro servizio:

```bash
printf '%s' "LA_TUA_CHIAVE" | gcloud secrets create metal-sentinel-api-key --data-file=-
gcloud run deploy nordlys-forecast --source . --region europe-west1 \
  --memory 1Gi --cpu 1 --min-instances 1 --max-instances 1 \
  --set-secrets METAL_SENTINEL_API_KEY=metal-sentinel-api-key:latest \
  --set-env-vars ALLOWED_ORIGINS=https://la-tua-webapp.com \
  --allow-unauthenticated
```

La cache è in memoria: ogni istanza nuova (cold start, o la prima richiesta del giorno) riscarica lo storico,
cioè ~183 richieste. Con 7.500 richieste/mese sono circa 40 aggiornamenti al mese: un aggiornamento al giorno ne usa ~30.
Per questo il comando usa `--min-instances 1` (istanza sempre attiva, niente cold start che riscaricano lo storico) e
`--max-instances 1`. Senza `--min-instances 1` ogni cold start consuma altre ~183 richieste.
