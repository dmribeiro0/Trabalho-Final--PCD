ARG BASE_IMAGE=ubuntu:22.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        openmpi-bin \
        libopenmpi-dev \
        python3 \
        python3-numpy \
        python3-pandas \
        python3-matplotlib \
        python3-seaborn \
        ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
CMD ["tail", "-f", "/dev/null"]
