"""API FastAPI para predicciones orientativas de salud de la piel.
Aviso: no reemplaza diagnóstico médico profesional."""
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from predict.service import predict

app = FastAPI(title="Analisis de piel orientativo", version="1.0")


@app.post("/predict")
async def predict_skin(file: UploadFile = File(...)):
    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(status_code=400, detail="Formato no soportado. Usa .jpg o .png")

    image_bytes = await file.read()
    weights_path = Path("artifacts/skin_cnn.pt")
    if not weights_path.exists():
        raise HTTPException(
            status_code=500,
            detail="Pesos del modelo no encontrados. Entrena el modelo y coloca el archivo en artifacts/skin_cnn.pt",
        )

    result = predict(image_bytes=image_bytes, weights_path=str(weights_path), device_str="cpu")
    return {
        "resultado": result["resultado"],
        "confianza": round(result["confianza"], 4),
        "aviso": "Modelo orientativo, no es diagnóstico médico. Consulte a un profesional ante cualquier duda.",
    }


@app.get("/")
def root():
    return {
        "mensaje": "API de análisis orientativo de piel. No es herramienta diagnóstica.",
        "endpoint_predict": "/predict",
    }
