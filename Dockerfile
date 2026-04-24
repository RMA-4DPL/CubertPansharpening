FROM continuumio/miniconda3

ENV DEBIAN_FRONTEND=noninteractive

# Install dependencies
RUN apt-get update && apt-get install -y \
    wget curl git build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /repo
COPY . /repo

RUN /opt/conda/bin/conda create -n cubert_pansharp -c conda-forge python=3.12 -y && \
    /opt/conda/bin/conda run -n cubert_pansharp pip install --no-cache-dir -e .

ENV PATH="/opt/conda/bin:$PATH"

# Install VS Code Server
RUN curl -fsSL https://code-server.dev/install.sh | sh

# We activate the conda environment at startup
RUN echo "conda activate cubert_pansharp" >> ~/.bashrc

# H100s thrive on CUDA 12. Install a basic toolkit inside if needed, 
# or just rely on the host's drivers via the Toolkit.
# We'll stick to a clean install and let you manage envs via Conda.
WORKDIR /home

EXPOSE 8080

# CMD ["code-server", "--auth", "none", "--bind-addr", "0.0.0.0:8080", "/home"]
CMD ["/bin/bash", "--login"]
