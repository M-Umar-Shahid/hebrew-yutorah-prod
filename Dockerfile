# Use Python 3.9.6 slim base image
FROM python:3.9.6-slim

# Set working directory inside container
WORKDIR /app

# Copy requirements first for caching
COPY requirements.txt .

# Create virtual environment and install dependencies in it
RUN python -m venv /app/venv
ENV PATH="/app/venv/bin:$PATH"
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your code
COPY . .

# Run generate transcriptions (default args; override via docker run or use docker-compose + env)
CMD ["python", "generate_transcriptions.py", "--max-workers", "1", "--shiur-api-count", "2"]
