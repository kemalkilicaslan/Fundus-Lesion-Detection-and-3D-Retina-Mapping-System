# Fundus Lesion Detection and 3D Retina Mapping System - Docker image
# The viewer as a static site: Node builds it, nginx serves it. ONNX models in web/public/models at build time are
# copied in; without them the viewer still shows the gallery and the eye geometry.

# Build the viewer (type-check and bundle; the tests run in CI)
FROM node:22-alpine AS build
WORKDIR /app
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Serve the static site
FROM nginx:1.27-alpine
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
