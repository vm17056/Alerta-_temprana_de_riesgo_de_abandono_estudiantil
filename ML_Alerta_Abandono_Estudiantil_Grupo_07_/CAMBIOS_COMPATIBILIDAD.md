# Corrección de compatibilidad de modelos

## Problema corregido

Los modelos `.joblib` incluidos en una versión anterior fueron serializados con scikit-learn 1.8.0 y se estaban cargando en entornos con scikit-learn 1.9.1, generando `InconsistentVersionWarning`.

## Cambios

- `requirements.txt` fija `scikit-learn==1.9.1`.
- El entrenamiento guarda `sklearn_version` en `models/metadata_modelo_abandono.json`.
- El cargador verifica la versión antes de ejecutar `joblib.load`.
- Si la versión no coincide, el modelo no se deserializa y se solicita reentrenamiento.
- Los modelos sin metadata de versión también se rechazan para evitar cargar artefactos incompatibles.
- La interfaz Streamlit muestra un mensaje claro cuando requiere reentrenamiento.
- `entrenar_modelo.py` muestra la versión de scikit-learn utilizada.

## Qué hacer después de instalar

1. Crear/activar el entorno virtual.
2. Instalar `requirements.txt`.
3. Ejecutar el entrenamiento supervisado con un histórico etiquetado.
4. El entrenamiento generará nuevamente el `.joblib` con scikit-learn 1.9.1 y actualizará el metadata.
5. Ejecutar Streamlit y analizar el salón.

El modelo incluido en el paquete está marcado como proveniente de 1.8.0 para que sea rechazado de forma segura hasta que se reentrene con la versión fijada.
