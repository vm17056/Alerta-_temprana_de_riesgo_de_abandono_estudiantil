# Guía de ejecución y operación

## 1. Instalar dependencias

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Ejecutar la interfaz web

```powershell
streamlit run app\streamlit_app.py
```

La interfaz está enfocada exclusivamente en el análisis masivo del salón.

## 3. Cargar el salón

El Excel puede:

- subirse desde Streamlit;
- colocarse en `data/entrada/`;
- colocarse en la raíz del proyecto.

Se admiten `.xlsx`, `.xls` y `.csv`.

## 4. Columnas académicas

```text
porcentaje_asistencia
promedio_notas
```

Ambas son necesarias para producir un nivel de riesgo. Si alguna está vacía, el estudiante queda en `INFORMACION_INSUFICIENTE`.

Las notas pueden venir en escala 0-10 o 0-100; la aplicación normaliza 0-100 a 0-10.

Para probar el manejo de campos vacíos utiliza `data/templates/plantilla_salon_informacion_insuficiente.xlsx`.

## 5. Checklist

```text
trabajo_infantil
migracion
embarazo_adolescente
pobreza
bullying
repitencia_escolar
dificultades_aprendizaje
antecedentes_abandono_escolar
violencia_intrafamiliar
falta_transporte_accesible
distancia_vivienda_centro_educativo
limitaciones_conectividad_recursos_tecnologicos
```

### Regla de datos y normalización

- `SI` / `SÍ` / `1` / `TRUE` = factor presente;
- `NO` / `0` / `FALSE` = factor no presente;
- vacío / `N/A` / `NULL` / `NO INFORMADO` = `INFORMACION_INSUFICIENTE`.

El sistema normaliza internamente las respuestas del checklist a `1/0` para el modelo supervisado y no convierte un vacío en `NO`.

## 6. Ponderación

- Peso 1: 20%.
- Peso 2: 50%.
- Peso 3: 30%.

## 7. Medidas preventivas

Después del análisis, seleccione un estudiante de riesgo medio o alto.

La aplicación mostrará de una sola vez todos los documentos asociados a sus factores detectados y permitirá:

- visualizar cada documento;
- descargar cada documento;
- descargar todas las medidas del estudiante en un solo DOCX.

Los documentos fuente se pueden modificar directamente en `medidas_preventivas/`.

## 8. Completar información faltante

La sección de edición permite cambiar `NO INFORMADO` a `SI` o `NO` cuando exista información verificada.

Después de actualizar el checklist, presione:

```text
Actualizar diagnóstico con checklist
```

El sistema vuelve a calcular el diagnóstico.

## 9. Entrenamiento supervisado

El histórico debe contener:

- `porcentaje_asistencia`;
- `promedio_notas`;
- los 12 criterios del checklist;
- `abandono` como etiqueta histórica 1/0.

Los criterios del checklist pueden venir como `SI/NO` o `1/0`; el sistema los normaliza a `1/0`.

```powershell
python entrenar_modelo.py historico.xlsx
```

El flujo realiza optimización de hiperparámetros, validación cruzada, ensemble, calibración, prueba final y cálculo de importancia predictiva de las variables.

La plantilla incluida:

```text
data/templates/plantilla_historico_entrenamiento.csv
```

es sintética y sirve para comprobar técnicamente el flujo.

Para una prueba específica del patrón de baja asistencia + bajas notas + bullying se incluyen:

```text
data/templates/historico_demo_asistencia_notas_bullying.xlsx
data/templates/salon_demo_supervisado_si_no.xlsx
```

Después de entrenar, el modelo guardado aprende las relaciones presentes en el histórico. Para el demo sintético, los casos con baja asistencia, bajas notas y `bullying = SI` deben recibir una probabilidad supervisada mayor que los casos académicamente favorables.

## 10. Fairness

Cuando exista una variable sensible autorizada:

```powershell
python evaluar_fairness.py historico.xlsx genero
```

No se recomienda usar datos sensibles como predictores del modelo. Se utilizan para auditoría de resultados por grupo.

## 11. Pruebas

```powershell
python -m pytest -q
```

## 12. Despliegue web

Para instrucciones de despliegue con Docker consulte `WEB_DEPLOYMENT.md`.

En producción deben existir controles de autenticación, autorización, HTTPS, respaldo y protección de datos.

## Compatibilidad del modelo supervisado

El proyecto fija `scikit-learn==1.9.1` para mantener alineadas la versión de entrenamiento y la versión utilizada para cargar los modelos `.joblib`. El sistema verifica `sklearn_version` en `models/metadata_modelo_abandono.json` antes de ejecutar `joblib.load`. Si la versión no coincide, el modelo no se carga y se solicita reentrenarlo; esto evita `InconsistentVersionWarning` y evita ejecutar modelos serializados con otra versión.

Si el proyecto trae un modelo anterior incompatible, vuelva a entrenarlo con el histórico actual:

```powershell
.venv\Scripts\activate
python entrenar_modelo.py "ruta\al\historico.xlsx"
```

Después ejecute la aplicación:

```powershell
streamlit run app\streamlit_app.py
```

El entrenamiento sobrescribe `models/modelo_abandono_estudiantil.joblib` y `models/metadata_modelo_abandono.json` con la versión de scikit-learn instalada en ese entorno.

