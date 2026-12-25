FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# PyTorch version CPU (beaucoup plus legere que la version GPU), puis uniquement
# les paquets dont l'application a besoin (voir requirements-docker.txt).
COPY requirements-docker.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements-docker.txt

# Code de l'application, du serveur MCP et de l'audit.
# Le PDF (data/) et les modeles ne sont pas dans l'image : ils sont montes ou telecharges au lancement.
COPY app.py biomed_core.py audit.py ./
COPY mcp_server ./mcp_server

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
