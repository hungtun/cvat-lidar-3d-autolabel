FROM node:20-alpine AS builder

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY . .

ARG VITE_MICVAT_LOGIN_URL=http://localhost:8080/auth/login
ENV VITE_MICVAT_LOGIN_URL=${VITE_MICVAT_LOGIN_URL}

RUN npm run build

FROM nginxinc/nginx-unprivileged:1.31.2-alpine3.23-slim

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 8080
