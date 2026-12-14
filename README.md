# Sistema Inteligente de Identificación y Cobro de Alimentos mediante Visión Artificial

## Descripción del proyecto

Este proyecto consiste en el desarrollo de un sistema inteligente basado en técnicas de visión artificial clásica, orientado a optimizar el proceso de identificación y cobro de alimentos en la cafetería de la Universidad Tecnológica de Panamá (UTP).

El sistema procesa imágenes de platos de comida correspondientes al servicio de almuerzo y cena, identifica los alimentos presentes y calcula automáticamente el importe correspondiente mediante un catálogo de productos y precios.

La solución incorpora técnicas de procesamiento digital de imágenes, segmentación, extracción de características de color y textura, y clasificación mediante máquinas de soporte vectorial (SVM). Además, cuenta con una interfaz gráfica que permite al cajero revisar, corregir y confirmar los resultados obtenidos antes de registrar la transacción.

El proyecto se desarrolla como parte de la asignatura de Ingeniería de Sistemas Inteligentes (ISI).

## Objetivos

### Objetivo general

Desarrollar un sistema inteligente de visión artificial que permita identificar alimentos y automatizar el cálculo de su costo, contribuyendo a mejorar la eficiencia del proceso de cobro en la cafetería de la UTP.

### Objetivos específicos

- Implementar técnicas de preprocesamiento y segmentación de imágenes.
- Extraer características representativas de color y textura de los alimentos.
- Clasificar los alimentos mediante un modelo SVM.
- Calcular el costo de los alimentos identificados utilizando un catálogo de precios.
- Proporcionar una interfaz gráfica para la supervisión y validación humana.
- Incorporar mecanismos de trazabilidad y explicación de los resultados.
- Evaluar el funcionamiento del sistema mediante pruebas automatizadas y métricas de desempeño.

## Tecnologías utilizadas

| Tecnología | Propósito |
|---|---|
| Python | Lenguaje principal de desarrollo |
| OpenCV | Procesamiento digital de imágenes |
| NumPy | Operaciones numéricas y matriciales |
| Scikit-image | Segmentación y extracción de características |
| Scikit-learn | Entrenamiento y clasificación mediante SVM |
| SciPy | Procesamiento y cálculo científico |
| Pandas | Gestión y análisis de datos |
| SQLite | Almacenamiento del catálogo de alimentos |
| CustomTkinter | Interfaz gráfica de usuario |
| LabelMe | Etiquetado de imágenes del dataset |
| Joblib | Persistencia del modelo entrenado |
| Matplotlib | Visualización de resultados |
| PyYAML | Gestión de parámetros de configuración |
| Pytest | Ejecución de pruebas automatizadas |

## Arquitectura del sistema

El sistema se encuentra organizado mediante una arquitectura modular que permite separar las responsabilidades de adquisición, procesamiento, clasificación, lógica de negocio, explicación y presentación.

El flujo general de procesamiento es el siguiente:

```mermaid
flowchart TD
    A[Adquisición de imagen] --> B[Preprocesamiento]
    B --> C[Detección del plato]
    C --> D[Segmentación de regiones]
    D --> E[Extracción de características]
    E --> F[Clasificación mediante SVM]
    F --> G[Consolidación de resultados]
    G --> H[Cálculo del costo]
    I[Catálogo de alimentos SQLite] --> H
    H --> J[Interfaz gráfica del cajero]
    J --> K[Revisión y confirmación]
    K --> L[Registro de la transacción]
    F --> M[Subsistema explicativo]
    M --> J
```

## Estructura del repositorio

```text
cobro-vision/
│
├── src/
│   └── cobro_vision/
│       ├── adquisicion/
│       ├── preprocesamiento/
│       ├── segmentacion/
│       ├── caracteristicas/
│       ├── clasificacion/
│       ├── negocio/
│       ├── explicacion/
│       ├── controlador/
│       ├── dominio/
│       ├── vista/
│       ├── evaluacion/
│       ├── configuracion.py
│       ├── cli.py
│       └── __main__.py
│
├── data/
│   ├── raw/
│   ├── catalogo.db
│   ├── catalogo_seed.csv
│   ├── clases.txt
│   └── manifest.csv
│
├── models/
├── tests/
├── docs/
├── experimentos/
├── notebooks/
├── salidas/
├── config.yaml
├── pyproject.toml
├── requirements.txt
├── README.md
└── .gitignore
```

### Descripción de las carpetas

| Carpeta | Descripción |
|---|---|
| `src/` | Código fuente y módulos funcionales del sistema. |
| `data/` | Imágenes, anotaciones JSON, catálogo y manifiesto del dataset. |
| `models/` | Modelos de clasificación SVM entrenados. |
| `tests/` | Pruebas unitarias, pruebas de integración y recursos de prueba. |
| `docs/` | Documentación técnica del proyecto. |
| `experimentos/` | Experimentos realizados durante el desarrollo. |
| `notebooks/` | Cuadernos de trabajo y experimentación. |
| `salidas/` | Resultados de evaluación, depuración y transacciones. |

## Requisitos del sistema

- Python 3.10 o superior.
- Administrador de paquetes pip.
- Sistema operativo compatible con Python y Tkinter.
- Cámara USB para la adquisición directa de imágenes (opcional si se utilizan imágenes almacenadas).
- Modelo SVM compatible con la configuración del sistema.

## Instalación

### 1. Obtener el repositorio

Descargar el repositorio mediante la opción Code > Download ZIP de GitHub o clonarlo utilizando Git.

Abrir una terminal en la carpeta raíz del proyecto.

### 2. Crear un entorno virtual

```bash
python -m venv .venv
```

### 3. Activar el entorno virtual

En Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

En Linux o macOS:

```bash
source .venv/bin/activate
```

### 4. Instalar las dependencias

```bash
python -m pip install -r requirements.txt
```

Instalar el paquete del proyecto en modo editable:

```bash
python -m pip install -e .
```

Como alternativa, se pueden instalar el proyecto y las herramientas de desarrollo directamente mediante:

```bash
python -m pip install -e ".[dev]"
```

Para instalar las herramientas opcionales de etiquetado:

```bash
python -m pip install -e ".[etiquetado]"
```

En Linux, la interfaz gráfica puede requerir la instalación adicional del paquete python3-tk.

## Configuración del sistema

El archivo `config.yaml` centraliza los parámetros de funcionamiento del sistema, incluyendo:

- Rutas del dataset y del modelo entrenado.
- Configuración de la cámara.
- Parámetros de preprocesamiento.
- Métodos de segmentación.
- Extractores de características.
- Parámetros del clasificador SVM.
- Umbral de confianza.
- Política de cálculo del costo.
- Configuración de la interfaz gráfica.

La configuración actual utiliza el clasificador SVM:

```yaml
clasificador:
  tipo: svm
```

Para ejecutar el sistema, se requiere que el modelo compatible se encuentre en:

```text
models/modelo_actual.joblib
```

En caso de no disponer de dicho archivo, será necesario entrenar el clasificador utilizando el dataset correspondiente.

## Ejecución del sistema

Todos los comandos deben ejecutarse desde la carpeta raíz del repositorio y con el entorno virtual activado.

### 1. Consultar los comandos disponibles

```bash
python -m cobro_vision --help
```

### 2. Inicializar el catálogo de alimentos

Si el catálogo SQLite todavía no existe, puede generarse mediante:

```bash
python -m cobro_vision inicializar-catalogo
```

Este comando utiliza el archivo `data/catalogo_seed.csv` para generar o actualizar el catálogo de alimentos y sus precios.

Se debe tener en cuenta que volver a ejecutar este comando puede actualizar los precios del catálogo existente con los valores de la semilla.

### 3. Ejecutar la interfaz gráfica

```bash
python -m cobro_vision app
```

Para utilizar una cámara USB, configurar los siguientes parámetros en `config.yaml`:

```yaml
camara:
  clase: CamaraUSB
  carpeta: data/raw
  indice: 0
```

Para trabajar con imágenes almacenadas y sin necesidad de una cámara:

```yaml
camara:
  clase: CamaraArchivo
  carpeta: data/raw
  indice: 0
```

La interfaz gráfica permite:

- Adquirir o seleccionar una imagen del plato.
- Visualizar las regiones identificadas.
- Consultar los alimentos clasificados.
- Revisar las detecciones de baja confianza.
- Corregir, agregar o eliminar alimentos.
- Consultar la explicación de los resultados.
- Visualizar el costo total.
- Confirmar y registrar una transacción.

### 4. Ejecutar una demostración desde la terminal

El sistema también permite procesar una imagen sin utilizar la interfaz gráfica.

```bash
python -m cobro_vision demo --imagen data/raw/S1/P001_a.jpg --debug
```

Para realizar esta demostración sin una cámara USB, se recomienda configurar `CamaraArchivo`.

El parámetro `--debug` permite almacenar información complementaria del procesamiento, incluyendo imágenes intermedias, recibos y trazas de ejecución.

Los resultados se almacenan en la carpeta:

```text
salidas/debug/
```

## Dataset y preparación de datos

El dataset está conformado por imágenes de platos de comida y sus respectivas anotaciones en formato JSON, realizadas mediante la herramienta LabelMe.

Los archivos JSON contienen información sobre las regiones correspondientes a los alimentos, sus etiquetas y las coordenadas de los polígonos utilizados durante el proceso de anotación.

Las imágenes y sus anotaciones se organizan en:

```text
data/raw/
```

El manifiesto del dataset se almacena en:

```text
data/manifest.csv
```

Para validar las anotaciones:

```bash
python -m cobro_vision validar-etiquetas
```

Para construir o actualizar el manifiesto:

```bash
python -m cobro_vision construir-manifiesto
```

Para consultar la distribución de las clases:

```bash
python -m cobro_vision resumen-dataset
```

Para realizar la división del dataset en entrenamiento y prueba:

```bash
python -m cobro_vision dividir --prueba 0.2
```

La división se realiza por identificador de plato para evitar que imágenes correspondientes a un mismo plato aparezcan simultáneamente en los conjuntos de entrenamiento y prueba.

## Entrenamiento del clasificador

El sistema utiliza máquinas de soporte vectorial (SVM) para realizar la clasificación de los alimentos a partir de características de color y textura.

Para entrenar el modelo utilizando la configuración establecida:

```bash
python -m cobro_vision entrenar
```

También se encuentran disponibles los siguientes modos de entrenamiento:

```bash
python -m cobro_vision entrenar --modo poligonos
python -m cobro_vision entrenar --modo segmentacion
python -m cobro_vision entrenar --modo ambos
```

El entrenamiento incorpora mecanismos de normalización de características y validación cruzada agrupada por plato.

El modelo generado se almacena en la carpeta `models/`, y el archivo `modelo_actual.joblib` corresponde al modelo utilizado durante la ejecución del sistema.

No es necesario volver a entrenar el modelo para cada ejecución si ya se dispone de un modelo compatible.

## Evaluación del sistema

El proyecto incorpora mecanismos de evaluación del clasificador, de la segmentación y del funcionamiento integral del sistema.

### Evaluación del clasificador

```bash
python -m cobro_vision evaluar clasificador
```

### Evaluación de la segmentación

```bash
python -m cobro_vision evaluar segmentacion
```

### Evaluación del sistema completo

```bash
python -m cobro_vision evaluar sistema
```

Las evaluaciones permiten analizar el comportamiento del sistema utilizando los datos correspondientes al conjunto de prueba.

Los resultados generados se almacenan en:

```text
salidas/evaluacion/
```

## Pruebas automatizadas

El repositorio incluye pruebas automatizadas desarrolladas mediante pytest, orientadas a verificar el comportamiento de los diferentes módulos del sistema.

Las pruebas abarcan, entre otros componentes:

- Adquisición de imágenes.
- Preprocesamiento.
- Detección del plato.
- Segmentación de alimentos.
- Extracción de características.
- Clasificación mediante SVM.
- Gestión del dataset.
- Validación de archivos JSON.
- Gestión del catálogo de alimentos.
- Cálculo del costo.
- Controlador de transacciones.
- Trazabilidad y explicación.
- Interfaz gráfica.
- Evaluación del sistema.

Para ejecutar todas las pruebas:

```bash
python -m pytest -v
```

Para obtener un resumen de los resultados:

```bash
python -m pytest -q
```

Para generar un informe de cobertura:

```bash
python -m pytest --cov=cobro_vision --cov-report=term-missing
```

Para verificar la calidad y el estilo del código:

```bash
ruff check src tests
```

Algunas pruebas de la interfaz gráfica pueden requerir un entorno con pantalla disponible.

## Trazabilidad y explicabilidad

El sistema incorpora mecanismos que permiten consultar información relacionada con las decisiones tomadas durante el procesamiento de las imágenes.

Entre los elementos disponibles se encuentran las regiones identificadas, las clases asignadas, los niveles de confianza, las decisiones de consolidación y los tiempos de procesamiento.

Estos mecanismos permiten facilitar la supervisión humana, la identificación de posibles errores y el análisis del comportamiento del sistema.

## Registro de transacciones

Una vez revisados y confirmados los alimentos identificados, el sistema registra la transacción en:

```text
salidas/transacciones.csv
```

El registro incluye información como:

- Identificador de la transacción.
- Fecha y hora.
- Alimentos incluidos.
- Importes correspondientes.
- Costo total.
- Tiempos de procesamiento.
- Cantidad de ajustes realizados.

El cajero mantiene el control sobre la confirmación final del cobro.

## Alcance y limitaciones

El sistema constituye un prototipo académico orientado al reconocimiento de alimentos presentes en los servicios de almuerzo y cena de la cafetería.

Su desempeño depende de factores como:

- Condiciones de iluminación.
- Calidad y posición de la imagen capturada.
- Representatividad del dataset.
- Variabilidad en la presentación de los alimentos.
- Clases conocidas por el modelo entrenado.
- Compatibilidad entre el modelo y la configuración utilizada.

El sistema contempla la intervención humana para corregir posibles errores de identificación antes de confirmar el cobro.

Los precios y las políticas de cobro deben validarse con la administración de la cafetería antes de una implementación operativa.

## Documentación técnica

La documentación complementaria se encuentra disponible en:

- [Especificación técnica](docs/ESPECIFICACION_TECNICA.md)
- [Perfil del posprocesador](docs/PERFIL_POSPROCESADOR.md)
- [Plan de etapas de desarrollo](docs/PLAN_DE_ETAPAS.md)
- [Registro de decisiones y pendientes](docs/Pendientes.md)

## Autores

- Jackie Chung
- Gregory Lai
- Andrés Young

## Información académica

- Universidad Tecnológica de Panamá.
- Facultad de Ingeniería de Sistemas Computacionales.
- Carrera: Ingeniería de Sistemas y Computación.
- Asignatura: Ingeniería de Sistemas Inteligentes.
- Grupo: 1IL143.
- Entrega: Hito 4 - Consolidación y entrega de la memoria técnica de ingeniería.
- Año: 2026.

