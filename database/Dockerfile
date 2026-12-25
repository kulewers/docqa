# PostgreSQL with pgvector for meanings and pg_textsearch for BM25 keyword ranking.
# The checksums pin the package: it can never change unnoticed.
FROM python:3.12-slim-bookworm AS package-amd64
ADD --checksum=sha256:d94b3efa913381ef62f6ac49ee7d89d672794275a94e817cf0d1bc8bb30c33e0 \
    https://github.com/timescale/pg_textsearch/releases/download/v1.6.1/pg-textsearch-v1.6.1-pg17-amd64.zip /package.zip

FROM python:3.12-slim-bookworm AS package-arm64
ADD --checksum=sha256:8669cb8ef590664dea17b9628f248fa4115093b3c8b784a0fd2c032c492021df \
    https://github.com/timescale/pg_textsearch/releases/download/v1.6.1/pg-textsearch-v1.6.1-pg17-arm64.zip /package.zip

ARG TARGETARCH
FROM package-${TARGETARCH} AS package
RUN python -m zipfile -e /package.zip /package

FROM pgvector/pgvector:pg17
RUN --mount=from=package,source=/package,target=/package dpkg --install /package/*.deb
# The extension works only when the server loads it at startup.
CMD ["postgres", "-c", "shared_preload_libraries=pg_textsearch"]
