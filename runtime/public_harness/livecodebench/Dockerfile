# The container that LiveCodeBench's programs are tested in on Linux: the pinned EvalScope environment and nothing else.
# Built by `infergrade public-benchmark prepare --livecodebench`. Every package is checked against the lock's digests.
ARG BASE
FROM ${BASE}
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
COPY build-tools.txt evalscope.lock.txt /opt/infergrade/
# A few locked packages exist only as source archives. They are built with the locked setuptools, as on the machine itself.
RUN python -m venv /opt/evalscope/venv \
 && /opt/evalscope/venv/bin/python -m pip install -q --isolated --no-deps --require-hashes -r /opt/infergrade/build-tools.txt \
 && /opt/evalscope/venv/bin/python -m pip install -q --isolated --no-deps --require-hashes --no-build-isolation -r /opt/infergrade/evalscope.lock.txt
COPY replay_and_grade.py /opt/infergrade/
USER 65534:65534
