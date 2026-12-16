# Build with the directory that tools/package fills as the context.
FROM debian:13-slim
RUN --mount=type=bind,target=/dist dpkg -i /dist/armemu_*_amd64.deb
LABEL org.opencontainers.image.title="armemu" \
      org.opencontainers.image.description="Full-system AArch64 emulator for x86-64-v3 Linux hosts" \
      org.opencontainers.image.source="https://github.com/jgarzik/armemu" \
      org.opencontainers.image.licenses="GPL-3.0-only"
# Mount kernels and disks here.
WORKDIR /work
ENTRYPOINT ["armemu"]
