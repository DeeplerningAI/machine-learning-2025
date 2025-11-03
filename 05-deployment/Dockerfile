FROM python:3.8.12-slim

# Cài các gói cần thiết để build numpy, pandas, scikit-learn
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    gfortran \
    libatlas-base-dev \
    libffi-dev \
    libbz2-dev \
    liblzma-dev \
    libssl-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Cập nhật pip và cài các Python package trực tiếp
RUN pip install --upgrade pip
RUN pip install numpy pandas scikit-learn flask gunicorn

# Đặt working directory
WORKDIR /app

# Copy code + model
COPY ["predict.py", "model_C=1.0.bin", "./"]

# Expose port
EXPOSE 9697

# Chạy Gunicorn
CMD ["gunicorn", "--bind", "0.0.0.0:9697", "predict:app"]
