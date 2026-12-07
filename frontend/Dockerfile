# 前端镜像：构建上下文为项目根目录（需要 ../locales）
FROM node:20-alpine AS build

WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY locales /app/locales
COPY frontend ./
# 请求走同源 /api，由 nginx 转发到后端容器
RUN VITE_API_BASE_URL=/ npm run build

FROM nginx:1.27-alpine
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/frontend/dist /usr/share/nginx/html
EXPOSE 80
