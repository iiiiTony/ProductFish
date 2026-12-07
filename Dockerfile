# 后端镜像：只包含 Python 运行环境，前端见 frontend/Dockerfile

# 构建阶段：部分依赖（如 psutil）在 arm64 上没有预编译包，需要编译器
FROM python:3.11-slim AS build

RUN apt-get update \
  && apt-get install -y --no-install-recommends gcc libc6-dev \
  && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /bin/

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app/backend

# 先只装依赖，源码改动时可复用这一层缓存
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 后端直接从源码运行（run.py 自行加入路径），不安装项目本身，改代码后重建无需联网
COPY backend ./

# 运行阶段：不带编译器和 uv
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PATH="/app/backend/.venv/bin:$PATH"

WORKDIR /app/backend
COPY locales /app/locales
COPY --from=build /app/backend /app/backend

EXPOSE 5001

CMD ["python", "run.py"]
