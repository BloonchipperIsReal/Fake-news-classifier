

1. **Проверить Python** — нужен **3.10–3.11**:
   ```bash
   python --version
   ```
   На Linux для GUI: `sudo apt install python3-tk`.

2. **Положить артефакты** в `artifacts/` — ровно три файла:
   ```
   artifacts/FakeNewsModel.keras
   artifacts/tfidf_vectorizer.joblib
   artifacts/label_encoder.joblib
   ```
   Без них API отдаст `503`. Взять из исходной сессии ноутбука (см. README).

3. **Создать venv и поставить зависимости**:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```

4. **Создать `.env`** из шаблона и заменить токен:
   ```bash
   cp .env.example .env
   ```
   В `.env` обязательно поменять `API_TOKEN` на свой. `API_USER`/`API_TOKEN`/`API_URL` должны совпадать у сервера и клиента.

5. **Запустить API** (терминал 1):
   ```bash
   uvicorn api:app --host 127.0.0.1 --port 8000
   ```
   Проверка: `curl http://127.0.0.1:8000/info` → должно быть `"model_loaded": true`.

6. **Запустить клиент** (терминал 2):
   ```bash
   python app.py
   ```

Всё. Если `/info` вернул `503` — почти всегда проблема в артефактах (нет файла или TF-IDF не тот, что при обучении).