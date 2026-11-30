# Modelos supervisados

Esta carpeta se entrega sin un `.joblib` preentrenado para evitar distribuir un modelo serializado con una versión distinta de scikit-learn.

La dependencia del proyecto está fijada en `scikit-learn==1.9.1`.

Después de instalar las dependencias, entrene el modelo con un histórico etiquetado:

```powershell
.venv\Scripts\activate
python entrenar_modelo.py "ruta\al\historico.xlsx"
```

El entrenamiento generará:

- `modelo_abandono_estudiantil.joblib`
- `metadata_modelo_abandono.json`

El metadata registra la versión de scikit-learn usada para entrenar y el sistema verificará esa versión antes de cargar el modelo.
