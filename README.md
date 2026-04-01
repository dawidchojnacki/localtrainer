# LocalTrainer

Fine-tuning LLaMA 3 8B lokalnie na VPS (Debian, 4GB RAM, CPU-only).

## Uruchomienie na VPS

```bash
# 1. Sklonuj repo
git clone https://github.com/TWOJ_USERNAME/localtrainer.git
cd localtrainer

# 2. Skopiuj .env
cp .env.example .env
# Uzupełnij HF_TOKEN i SECRET_KEY

# 3. Pobierz model bazowy
python3 scripts/download_model.py

# 4. Uruchom
docker-compose up -d

# 5. Sprawdź UI
# http://localtrainer.TWOJA_DOMENA lub http://VPS_IP:8501
```

## Claude Code — jak zbudować projekt

```bash
# Na VPS po sklonowaniu repo:
claude  # w katalogu localtrainer/
# Claude Code czyta CLAUDE.md automatycznie i wie co budować
```
