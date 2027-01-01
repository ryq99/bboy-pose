# Runtime image for bboy-pose.
#
# Build:
#   docker build -t bboy-pose .
# Annotate images in ./data/inputs (the model downloads to ./models once):
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" \
#       bboy-pose python predict.py data/inputs/example.png
# Notebook server (set your own token):
#   docker run --rm -p 8888:8888 -v "$PWD:/app" bboy-pose \
#       jupyter lab --ip=0.0.0.0 --no-browser --allow-root \
#       --IdentityProvider.token="$JUPYTER_TOKEN"

FROM python:3.11-slim-bookworm

# MediaPipe Tasks needs EGL/GLES even on CPU; OpenCV needs libglib and libGL.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libegl1 \
        libgl1 \
        libgles2 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY bboy_pose/ bboy_pose/
COPY predict.py .

EXPOSE 8888

CMD ["python", "predict.py", "--help"]
