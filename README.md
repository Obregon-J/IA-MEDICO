# IA orientativa para análisis visual de piel

> Advertencia importante: este proyecto **no** ofrece diagnósticos médicos ni sustituye la consulta con personal de salud. El modelo solo identifica patrones visuales generales (irritación, acné, manchas, resequedad, piel saludable) y puede fallar. Ante cualquier duda, acude a un profesional.

## Estructura del proyecto
- `model/`: definición del modelo CNN (`SimpleSkinCNN`).
- `utils/`: utilidades para carga de datos y entrenamiento.
- `predict/`: servicio de inferencia y preprocesamiento.
- `api/`: API FastAPI para recibir imágenes y devolver la predicción.
- `train.py`: script CLI para entrenar y guardar los pesos.
- `requirements.txt`: dependencias del entorno.

## Dependencias e instalación
Requiere Python 3.10+ y (opcional) GPU con CUDA para acelerar el entrenamiento.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset
Usa un dataset tipo [HAM10000](https://www.kaggle.com/kmader/skin-cancer-mnist-ham10000) u otro dataset público con imágenes de piel. Organiza las carpetas siguiendo el formato de `ImageFolder`:
```
DATASET_ROOT/
  train/
    piel_saludable/
    posible_irritacion/
    posible_acne/
    posible_manchas/
    resequedad_severa/
  val/
    ... (mismas clases)
  test/
    ... (mismas clases)
```

Las etiquetas son orientativas y genéricas para evitar términos clínicos.

## Cómo entrenar
```
python train.py --data_dir DATASET_ROOT --epochs 10 --batch_size 32 --device cuda --checkpoint artifacts/skin_cnn.pt
```
El script imprimirá métricas de validación y test y guardará los pesos y metadatos en `artifacts/skin_cnn.pt`.

## Cómo evaluar
Si quieres evaluar manualmente, reutiliza `utils.training.evaluate` cargando el DataLoader de test. El checkpoint guarda `class_names` y `val_report`.

## Cómo iniciar la API
Asegúrate de tener el archivo de pesos en `artifacts/skin_cnn.pt` (generado tras entrenar). Luego ejecuta:
```
uvicorn api.app:app --reload --host 0.0.0.0 --port 8000
```

## Ejemplo de petición
```
POST http://localhost:8000/predict
Content-Type: multipart/form-data
file=@foto_piel.jpg
```
Respuesta esperada:
```json
{
  "resultado": "posible irritacion",
  "confianza": 0.87,
  "aviso": "Modelo orientativo, no es diagnóstico médico. Consulte a un profesional ante cualquier duda."
}
```

## Consideraciones éticas y de seguridad
- No uses el modelo como herramienta diagnóstica ni de triaje médico.
- Revisa sesgos en el dataset y asegúrate de que incluya diversidad de tonos de piel.
- Informa siempre a las personas usuarias de que el resultado es meramente orientativo y puede ser incorrecto.
