FROM python:3.11-slim
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
RUN python -m pip install --no-cache-dir torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
WORKDIR /build
COPY pyproject.toml setup.py MANIFEST.in README.md LICENSE requirements.txt ./
COPY cellscoper/ cellscoper/
COPY config/ config/
COPY src/ src/
RUN python -m pip install --no-cache-dir . && python -m pip check
WORKDIR /work
ENTRYPOINT ["cellscoper"]
CMD ["--help"]
