FROM python:3.13

RUN mkdir /app/
WORKDIR /app

COPY src/Dsocalculationservice src/Dsocalculationservice
COPY pyproject.toml ./
COPY README.md ./
RUN pip install ./

ENTRYPOINT python3 src/Dsocalculationservice/dsocalculationservice.py