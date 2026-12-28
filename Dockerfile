
FROM python:3.12-slim

WORKDIR /app

# Install API dependencies
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Copy project files
COPY . .

# Enable portable MLflow model loading
ENV DOCKER_MODE=1

EXPOSE 8000

CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
