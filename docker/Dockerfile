FROM swanlab-registry-vpc.cn-hangzhou.cr.aliyuncs.com/builder/node:24-bookworm-slim AS builder
WORKDIR /app

# Override with --build-arg NPM_REGISTRY=https://registry.npmjs.org/ when
# building from networks where the China mirror is undesirable.
ARG NPM_REGISTRY=https://registry.npmmirror.com/

COPY package.json pnpm-lock.yaml ./

# Install the pnpm version declared by package.json's packageManager field
# (the builder image ships npm only). npm_config_registry applies to both the
# pnpm bootstrap install and `pnpm install` itself.
RUN --mount=type=cache,target=/root/.npm \
    PNPM_VERSION=$(node -p "require('./package.json').packageManager.split('@')[1].split('+')[0]") && \
    npm config set registry "${NPM_REGISTRY}" && \
    npm i -g --no-audit --no-fund "pnpm@${PNPM_VERSION}"

ENV npm_config_registry=${NPM_REGISTRY}

# pnpm install --frozen-lockfile installs strictly per pnpm-lock.yaml
# (reproducible, skips resolver work). The BuildKit cache mount persists the
# pnpm store across builds; --prefer-offline avoids registry round-trips on a
# warm store.
RUN --mount=type=cache,target=/root/.local/share/pnpm/store \
    pnpm install --frozen-lockfile --prefer-offline

COPY . .

ARG UMAMI_WEBSITE_ID
ENV UMAMI_WEBSITE_ID=${UMAMI_WEBSITE_ID}

# VitePress SSR rendering plus build-time plugin scans of this doc set exceed
# Node's default ~2GB heap. Raise it.
ENV NODE_OPTIONS=--max-old-space-size=4096

RUN pnpm docs:build

FROM swanlab-registry-vpc.cn-hangzhou.cr.aliyuncs.com/builder/nginx:alpine AS prod
COPY --from=builder /app/.vitepress/dist /usr/share/nginx/html
COPY --from=builder /app/nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
