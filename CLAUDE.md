# LocalTrainer — LLaMA 3 8B Fine-tuning Platform

## Cel projektu
Zbuduj kompletną platformę do lokalnego fine-tuningu LLaMA 3 8B na VPS (Debian, 4GB RAM, 100GB dysk, brak GPU). Platforma przyjmuje dane przez webhook API, upload plików (CSV/JSON/TXT), UI paste i scraping URL. LLM lokalnie generuje syntetyczne dane treningowe. Trening odbywa się przez QLoRA 4-bit (CPU-only).

## Stack technologiczny
- **Python 3.11** — wszystkie komponenty backendowe
- **FastAPI** — API endpoints (webhook, upload, scraping trigger)
- **Celery + Redis** — kolejka jobów (preprocessing, synthetic gen, trening)
- **Unsloth + BitsAndBytes + HuggingFace Transformers** — QLoRA fine-tuning
- **Ollama** — lokalny LLM do generowania syntetycznych danych
- **SQLite + SQLAlchemy** — metadane, statusy jobów, wersje modeli
- **Streamlit** — interfejs użytkownika (MVP)
- **llama.cpp / Ollama** — inference po treningu
- **Docker + Docker Compose** — całość w kontenerach
- **Traefik** — reverse proxy (już działa na VPS, tylko dodaj labels)

## Struktura katalogów (już utworzona)
```
localtrainer/
├── CLAUDE.md               ← ten plik
├── docker-compose.yml
├── .env.example
├── api/
│   ├── Dockerfile
│   ├── main.py             ← FastAPI app
│   ├── routes/
│   │   ├── ingest.py       ← webhook, upload, paste, scraper
│   │   └── jobs.py         ← status jobów, historia
│   ├── models/
│   │   └── schemas.py      ← Pydantic modele
│   └── requirements.txt
├── workers/
│   ├── Dockerfile
│   ├── tasks.py            ← Celery tasks
│   ├── preprocessing.py    ← deduplikacja, clean, tokenizacja
│   ├── synthetic.py        ← generowanie danych przez Ollama API
│   ├── training.py         ← QLoRA fine-tuning pipeline
│   └── requirements.txt
├── ui/
│   ├── Dockerfile
│   ├── app.py              ← Streamlit UI
│   └── requirements.txt
├── scripts/
│   ├── setup.sh            ← instalacja zależności, pobieranie modelu bazowego
│   └── download_model.py   ← pobieranie LLaMA 3 8B przez HuggingFace Hub
└── data/ models/           ← montowane jako Docker volumes
```

## Kluczowe wymagania implementacyjne

### API (api/main.py + api/routes/ingest.py)
- POST /ingest/webhook — przyjmuje JSON payload z polami `text`, `label` (opcjonalne), `source`
- POST /ingest/upload — multipart file upload (CSV musi mieć kolumny `input`/`output` lub `text`/`label`)
- POST /ingest/paste — przyjmuje surowy tekst, automatycznie segmentuje na przykłady
- POST /ingest/scrape — przyjmuje `url`, uruchamia Playwright scraper, ekstrakt tekstu
- GET /jobs/{job_id} — status i logi joba
- GET /jobs/ — lista wszystkich jobów z paginacją
- GET /models/ — lista dostępnych wytrenowanych modeli
- Po każdym ingest endpoint: zapis do SQLite + push Celery job + zwrot job_id natychmiast

### Workers (workers/tasks.py)
Trzy typy Celery tasków:
1. `preprocess_task(job_id)` — czyści dane, deduplikuje, zapisuje JSONL w /data/processed/
2. `synthetic_task(job_id, multiplier=5)` — używa Ollama API (http://ollama:11434) do generowania wariantów; prompt: parafrazuj, zadawaj pytania, generuj negatywne przykłady dla klasyfikacji
3. `train_task(job_id, dataset_path, task_type)` — uruchamia QLoRA training przez unsloth

Każdy task zapisuje logi i status do SQLite. Concurrency workera = 1 (4GB RAM limit).

### Training pipeline (workers/training.py)
```python
# Wzorzec implementacji — nie kopiuj dosłownie, dostosuj
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="/models/base/llama3-8b",
    max_seq_length=2048,
    load_in_4bit=True,  # KRYTYCZNE dla 4GB RAM
    dtype=None,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,  # LoRA rank
    target_modules=["q_proj", "v_proj"],
    lora_alpha=16,
    lora_dropout=0,
)
```
Po treningu: zapisz adapter do /models/adapters/{job_id}/, opcjonalnie merguj do /models/merged/.

### Format danych treningowych
Alpaca format (JSONL):
```json
{"instruction": "Sklasyfikuj tekst", "input": "Przykładowy tekst", "output": "Kategoria A"}
```
Dla klasyfikatora: instruction = zadanie klasyfikacji, output = etykieta.
Dla chatbota: instruction = pytanie, output = odpowiedź.
Dla taggera: instruction = "Otaguj encje w tekście", output = JSON z tagami.

### Synthetic data generator (workers/synthetic.py)
Wywołuje Ollama API lokalnie:
```python
import httpx
response = httpx.post("http://ollama:11434/api/generate", json={
    "model": "llama3",  # lub mistral jako teacher
    "prompt": f"Wygeneruj 5 parafraz następującego przykładu treningowego:\n{example}\nZwróć JSONL, jeden przykład per linia.",
    "stream": False
})
```
Parsuj odpowiedź, waliduj format, zapisz do /data/synthetic/.

### Streamlit UI (ui/app.py)
Strony:
1. **Dashboard** — statystyki: liczba przykładów, aktywne joby, dostępne modele
2. **Dodaj dane** — tabs: Upload pliku | Wklej tekst | Podaj URL | Webhook info
3. **Joby** — lista z live statusem (polling co 3s przez st.rerun())
4. **Modele** — lista wytrenowanych modeli, możliwość pobrania adaptera
5. **Test modelu** — prosty chat z wybranym wytrenowanym modelem przez Ollama API

### Docker Compose
```yaml
version: "3.9"
services:
  api:
    build: ./api
    ports: ["8000:8000"]
    volumes: ["./data:/data", "./models:/models", "./localtrainer.db:/app/localtrainer.db"]
    environment:
      - REDIS_URL=redis://redis:6379/0
      - DATABASE_URL=sqlite:////app/localtrainer.db
      - OLLAMA_URL=http://ollama:11434
    labels:
      - "traefik.enable=true"
      - "traefik.http.routers.localtrainer-api.rule=Host(`api.localtrainer.TWOJA_DOMENA`)"
    depends_on: [redis, ollama]

  worker:
    build: ./workers
    command: celery -A tasks worker --loglevel=info --concurrency=1 --max-memory-per-child=2000000
    volumes: ["./data:/data", "./models:/models", "./localtrainer.db:/app/localtrainer.db"]
    environment:
      - REDIS_URL=redis://redis:6379/0
      - DATABASE_URL=sqlite:////app/localtrainer.db
      - OLLAMA_URL=http://ollama:11434
    depends_on: [redis]

  ui:
    build: ./ui
    ports: ["8501:8501"]
    labels:
      - "traefik.enable=true"
      - "traefik.http.routers.localtrainer-ui.rule=Host(`localtrainer.TWOJA_DOMENA`)"

  redis:
    image: redis:7-alpine

  ollama:
    image: ollama/ollama
    ports: ["11434:11434"]
    volumes: ["./models/ollama:/root/.ollama"]
    deploy:
      resources:
        limits:
          memory: 3G

  flower:
    image: mher/flower
    command: celery flower --broker=redis://redis:6379/0
    ports: ["5555:5555"]
    depends_on: [redis]
```

## Zmienne środowiskowe (.env)
```
ANTHROPIC_API_KEY=       # opcjonalne, tylko jeśli chcesz Claude jako teacher zamiast Ollama
HF_TOKEN=                # HuggingFace token do pobrania LLaMA 3 8B
REDIS_URL=redis://redis:6379/0
DATABASE_URL=sqlite:////app/localtrainer.db
OLLAMA_URL=http://ollama:11434
SECRET_KEY=              # losowy string do podpisywania requestów webhook
```

## Ograniczenia sprzętowe — przestrzegaj rygorystycznie
- RAM 4GB: nigdy nie ładuj modelu bazowego i workera treningu w tym samym czasie co Ollama
- Celery concurrency MUSI być = 1
- max_seq_length w treningu: max 2048 tokenów
- batch_size w treningu: 1 lub 2 maksymalnie, gradient_accumulation_steps=4
- Przed startem treningu: sprawdź dostępny RAM, jeśli < 2.5GB wolnego — odrzuć job z komunikatem

## Kolejność implementacji
1. docker-compose.yml + .env.example
2. api/main.py + schemas.py + database.py (SQLite setup)
3. api/routes/ingest.py (wszystkie 4 endpointy)
4. api/routes/jobs.py
5. workers/tasks.py (Celery setup + 3 taski jako stub)
6. workers/preprocessing.py (pełna implementacja)
7. workers/synthetic.py (Ollama integration)
8. workers/training.py (QLoRA pipeline)
9. ui/app.py (Streamlit, wszystkie 5 stron)
10. scripts/setup.sh + download_model.py
11. README.md z instrukcją uruchomienia

## Definition of Done
- `docker-compose up -d` na świeżym Debianie uruchamia wszystko
- Upload pliku CSV → job w kolejce → preprocessing → synthetic gen → widoczne w UI
- Training job uruchamia się bez OOM na 4GB RAM
- Wytrenowany adapter pojawia się w /models/adapters/
- UI pokazuje status live
- Traefik labels gotowe do podłączenia pod istniejący reverse proxy

## Nie rób
- Nie używaj PyTorch distributed training — single process only
- Nie instaluj CUDA — CPU only
- Nie używaj Postgres — SQLite wystarczy
- Nie dodawaj autentykacji (MVP) — zabezpieczysz przez Traefik middleware później
- Nie merguj modelu automatycznie po treningu — zostaw jako osobny krok
