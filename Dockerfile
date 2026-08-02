FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /workspace/mdt-point-cloud/CLIP-PCQA

RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY CLIP-PCQA/requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip setuptools wheel
RUN pip install -r /tmp/requirements.txt

COPY CLIP-PCQA /workspace/mdt-point-cloud/CLIP-PCQA

ENV PYTHONPATH=/workspace/mdt-point-cloud/CLIP-PCQA