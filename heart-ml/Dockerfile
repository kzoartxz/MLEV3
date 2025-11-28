# ============================================================================
# DOCKERFILE PARA PROYECTO HEART-ML
# Imagen Docker para servicio Kedro con soporte completo de ML y DVC
# ============================================================================

# Imagen base: Python 3.11 slim (optimizada)
FROM python:3.11-slim

# Establecer directorio de trabajo
WORKDIR /home/kedro

# ============================================================================
# INSTALACION DE DEPENDENCIAS DEL SISTEMA
# ============================================================================

# Actualizar repositorios e instalar dependencias necesarias
RUN apt-get update && apt-get install -y \
    git \
    gcc \
    g++ \
    build-essential \
    curl \
    vim \
    default-jdk-headless \
    && rm -rf /var/lib/apt/lists/*

# Configurar JAVA_HOME para PySpark (usar default-java que es un symlink)
ENV JAVA_HOME=/usr/lib/jvm/default-java
ENV PATH="${JAVA_HOME}/bin:${PATH}"

# ============================================================================
# CONFIGURACION DE USUARIO KEDRO
# ============================================================================

# Crear usuario kedro (no root por seguridad)
RUN useradd -m -s /bin/bash kedro && \
    chown -R kedro:kedro /home/kedro

# Cambiar a usuario kedro
USER kedro

# ============================================================================
# INSTALACION DE DEPENDENCIAS PYTHON
# ============================================================================

# Copiar archivo de requisitos
COPY --chown=kedro:kedro requirements.txt /tmp/requirements.txt

# Actualizar pip e instalar dependencias base de MLOps
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    # Framework Kedro y visualizacion
    kedro==0.19.2 \
    kedro-viz==7.0.0 \
    kedro-docker \
    # Control de versiones de datos
    dvc[all] \
    # Librerias de ciencia de datos
    pandas>=2.0.0 \
    numpy>=1.24.0 \
    # Machine Learning
    scikit-learn>=1.3.0 \
    scipy>=1.11.0 \
    # Visualizacion
    matplotlib>=3.7.0 \
    seaborn>=0.12.0 \
    plotly>=5.17.0 \
    # Analisis estadistico
    statsmodels>=0.14.0 \
    # Notebooks y desarrollo
    jupyter>=1.0.0 \
    ipython>=8.12.0 \
    # Tracking de experimentos
    mlflow>=2.8.0 \
    # Requisitos adicionales del proyecto
    -r /tmp/requirements.txt

# ============================================================================
# COPIA DEL PROYECTO KEDRO
# ============================================================================

# Copiar todo el proyecto Heart-ML
COPY --chown=kedro:kedro . /home/kedro/Heart-ML/

# Establecer directorio de trabajo del proyecto
WORKDIR /home/kedro/Heart-ML

# ============================================================================
# CONFIGURACION DE PUERTOS Y COMANDOS
# ============================================================================

# Exponer puerto para Kedro-Viz
EXPOSE 4141

# Comando por defecto: ejecutar pipeline de Kedro
CMD ["kedro", "run"]
