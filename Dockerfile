FROM python:3.12-slim

WORKDIR /app

# Install system dependencies for audio/video
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (cache-friendly)
COPY requirements.txt .

# Create virtual environment
RUN python -m venv /app/venv
ENV PATH="/app/venv/bin:$PATH"

# Upgrade pip and install Python packages
RUN pip install --upgrade pip setuptools wheel
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code
COPY . .

# Default command
CMD ["/app/venv/bin/python", "generate_transcriptions_vast.py", "--max-workers", "6", "--shiur-api-count", "160"]