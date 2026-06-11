# Telecom Customer Churn Predictor - optional Docker image
#
# Build:
#   docker build -t telecom-churn-app .
#
# Run:
#   docker run -p 8501:8501 telecom-churn-app
#
# The Streamlit app will be available at http://localhost:8501.
# Confirm models/churn_lgbm_calibrated.joblib exists before building.

FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# libgomp1 is required by LightGBM. curl is used by the healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY app/ ./app/
COPY data/raw/ ./data/raw/
COPY models/ ./models/

RUN mkdir -p /root/.streamlit
RUN echo "\
[server]\n\
headless = true\n\
port = 8501\n\
address = 0.0.0.0\n\
" > /root/.streamlit/config.toml

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
