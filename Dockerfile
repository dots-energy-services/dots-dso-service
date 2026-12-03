FROM python:3.13

RUN mkdir /app/
WORKDIR /app

COPY src/Dsocalculationservice src/Dsocalculationservice
COPY pyproject.toml ./
COPY README.md ./
COPY requirements.txt ./
RUN pip install -r requirements.txt
RUN pip install ./
RUN apt-get update && apt-get install -y octave

ENTRYPOINT python3 src/Dsocalculationservice/dsocalculationservice.py