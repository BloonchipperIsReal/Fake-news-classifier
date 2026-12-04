import os
import hmac
import logging
from pathlib import Path

import joblib
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.exceptions import RequestValidationError
from starlette.responses import JSONResponse
from pydantic import BaseModel, Field
from tensorflow import keras

from preprocessing import preprocess_text

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fake-news-api")

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/FakeNewsModel.keras"))
VECTORIZER_PATH = Path(os.getenv("VECTORIZER_PATH", "artifacts/tfidf_vectorizer.joblib"))
ENCODER_PATH = Path(os.getenv("ENCODER_PATH", "artifacts/label_encoder.joblib"))
API_USER = os.getenv("API_USER", "admin")
API_TOKEN = os.getenv("API_TOKEN", "23483489")
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "20000"))
MAX_BODY_BYTES = int(os.getenv("MAX_BODY_BYTES", "100000"))
PORT = int(os.getenv("PORT", "8000"))

app = FastAPI(
    title="Fake News Classifier API",
    description="API для классификации текста новости обученной нейросетью.",
    version="1.0.0",
)
security = HTTPBasic(auto_error=False)

# Все артефакты загружаются один раз при старте приложения.
model = None
vectorizer = None
encoder = None
load_error = None


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)


def authenticate(credentials: HTTPBasicCredentials = Depends(security)):
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Требуется Basic Auth",
            headers={"WWW-Authenticate": "Basic"},
        )
    user_ok = hmac.compare_digest(credentials.username, API_USER)
    token_ok = hmac.compare_digest(credentials.password, API_TOKEN)
    if not (user_ok and token_ok):
        raise HTTPException(
            status_code=401,
            detail="Неверные учетные данные",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


@app.on_event("startup")
def load_artifacts():
    global model, vectorizer, encoder, load_error
    try:
        missing = [
            str(path) for path in (MODEL_PATH, VECTORIZER_PATH, ENCODER_PATH)
            if not path.is_file()
        ]
        if missing:
            load_error = "Не найдены файлы модели/предобработки: " + ", ".join(missing)
            logger.error(load_error)
            return

        model = keras.models.load_model(MODEL_PATH, compile=False)
        vectorizer = joblib.load(VECTORIZER_PATH)
        encoder = joblib.load(ENCODER_PATH)

        expected_features = int(model.input_shape[-1])
        actual_features = len(vectorizer.get_feature_names_out())
        if expected_features != actual_features:
            raise ValueError(
                f"Размерность модели ({expected_features}) не совпадает "
                f"с TF-IDF ({actual_features})"
            )
        load_error = None
        logger.info("Предобученная модель и TF-IDF загружены")
    except Exception as exc:
        model = vectorizer = encoder = None
        load_error = str(exc)
        logger.exception("Не удалось загрузить артефакты")


@app.middleware("http")
async def request_size_limit(request: Request, call_next):
    length = request.headers.get("content-length")
    if length:
        try:
            if int(length) > MAX_BODY_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={"error": {"code": 413, "message": "Размер запроса превышает лимит"}},
                )
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"error": {"code": 400, "message": "Некорректный Content-Length"}},
            )
    return await call_next(request)


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.status_code, "message": str(exc.detail)}},
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    malformed_json = any(error.get("type") == "json_invalid" for error in exc.errors())
    code = 400 if malformed_json else 422
    message = "Некорректный JSON" if malformed_json else "Некорректные параметры запроса"
    return JSONResponse(status_code=code, content={"error": {"code": code, "message": message}})


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    logger.exception("Внутренняя ошибка")
    return JSONResponse(
        status_code=500,
        content={"error": {"code": 500, "message": "Внутренняя ошибка сервера"}},
    )


def ensure_model_ready():
    if model is None or vectorizer is None or encoder is None:
        raise HTTPException(status_code=503, detail="Модель не готова. Проверьте файлы в artifacts/")


@app.get("/info")
def info():
    ensure_model_ready()
    return {
        "classes": encoder.classes_.tolist(),
        "input_size": int(model.input_shape[-1]),
        "input_format": {"text": "string"},
        "max_text_chars": MAX_TEXT_CHARS,
        "model_loaded": True,
    }


@app.post("/predict")
def predict(payload: PredictionRequest, _: str = Depends(authenticate)):
    ensure_model_ready()
    try:
        cleaned_text = preprocess_text(payload.text)
        if not cleaned_text.strip():
            raise HTTPException(status_code=400, detail="После предобработки текст пуст")

        # Преобразование точно тем же сохранённым TF-IDF, который использовался при обучении.
        features = vectorizer.transform([cleaned_text]).toarray().astype("float32")
        probabilities = np.asarray(model.predict(features, verbose=0))[0]

        if len(probabilities) != len(encoder.classes_):
            raise ValueError("Количество выходов модели не совпадает с количеством классов")

        sorted_indices = np.argsort(probabilities)[::-1]
        best_index = int(sorted_indices[0])
        return {
            "prediction": str(encoder.classes_[best_index]),
            "confidence": float(probabilities[best_index]),
            "top_k": [
                {
                    "class": str(encoder.classes_[int(index)]),
                    "probability": float(probabilities[int(index)]),
                }
                for index in sorted_indices[:len(encoder.classes_)]
            ],
        }
    except HTTPException:
        raise
    except Exception:
        logger.exception("Ошибка предсказания")
        raise HTTPException(status_code=500, detail="Не удалось выполнить предсказание")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=PORT)
