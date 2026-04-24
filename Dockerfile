FROM continuumio/miniconda3

ENV DEBIAN_FRONTEND=noninteractive

# Install dependencies
RUN apt-get update && apt-get install -y \
    wget curl git build-essential ca-certificates screen \
    && rm -rf /var/lib/apt/lists/*

# Install VS Code Server
RUN curl -fsSL https://code-server.dev/install.sh | sh

# Start conda environment
RUN /opt/conda/bin/conda create -n cubert_pansharp -c conda-forge python=3.12 -y

# Prepare the repository and install dependencies
WORKDIR /repo
COPY . /repo

RUN /opt/conda/bin/conda run -n cubert_pansharp pip install --no-cache-dir -e .

ENV PATH="/opt/conda/bin:$PATH"

# We activate the conda environment at startup
RUN echo "conda activate cubert_pansharp" >> ~/.bashrc

WORKDIR /home

EXPOSE 8080

CMD ["/bin/bash", "--login"]
