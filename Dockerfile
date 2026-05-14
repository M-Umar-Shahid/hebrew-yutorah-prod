FROM python:3.12-slim

WORKDIR /app

# No system-level ML/audio deps needed — the refiner only calls the Gemini API
RUN apt-get update && apt-get install -y \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (cache-friendly)
COPY requirements.txt .

# Create virtual environment
RUN python -m venv /app/venv
ENV PATH="/app/venv/bin:$PATH"

# Install Python packages
RUN pip install --upgrade pip setuptools wheel
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code
COPY . .

# Default command — runs the refinement service
CMD ["/app/venv/bin/python", "refine_word_level.py", "--max-workers", "4", "--shiur_api_count", "20"]
