# Multi-stage minimal Dockerfile for HelixZ (supports both linux/amd64 and linux/arm64)
FROM ubuntu:24.04 AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        g++ make zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Makefile ./
COPY src ./src
COPY include ./include

# Portable release build (override ARCH_FLAGS for host-specific AVX2/NEON tuning)
ARG ARCH_FLAGS=""
RUN make -B ARCH_FLAGS="${ARCH_FLAGS}" helixz lib

FROM ubuntu:24.04 AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        zlib1g libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/helixz /usr/local/bin/helixz
COPY --from=builder /src/libhelixz.a /usr/local/lib/libhelixz.a
COPY --from=builder /src/include/helixz.h /usr/local/include/helixz.h

ENTRYPOINT ["/usr/local/bin/helixz"]
