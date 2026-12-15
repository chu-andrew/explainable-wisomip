# explainable-wisomip

This project compares winter precipitation efficiency (PE) over the Nordic Seas in seven
isotope-enabled climate models (WisoMIP) with satellite observations, and uses explainable ML to
identify the factors driving PE in the models.

## Setup

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt -e .
```

## Run

```bash
.venv/bin/snakemake --profile workflow/profiles/local
```
