# The container that tests SciCode replies. Built on this machine and never uploaded.
# inspect-evals' own file installs whatever is newest, without matplotlib and without the module some tests import.
FROM python:3.11-slim@sha256:d53230baf257e695b3d3096b8bfe47bb24ebde171eb74b9d3c5164cf017849cf
COPY . /opt/scicode/
RUN python -m pip install --no-cache-dir --no-deps --only-binary :all: --require-hashes -r /opt/scicode/requirements.lock.txt \
    && chmod -R a+rX /opt/scicode && python -m compileall -q /opt/scicode
# The tests' helper modules come from here and not from the folder where replies can write.
# Two threads, as in compose.yaml: the libraries would otherwise start one for every processor of the machine.
ENV PYTHONPATH=/opt/scicode PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp MPLCONFIGDIR=/tmp \
    OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
WORKDIR /work
USER 65534:65534
