# Pasta & Co. — Draft 2 verification package

This folder contains the December paper, the 245-date historical CSV, a reproducible implementation of the censored-Poisson model, independent tests, generated results, and the Draft 2 computational appendix.

## Run the analysis

From this folder:

```powershell
python run_verification.py
python -m unittest discover -s tests -v
```

The first command regenerates every CSV in `results/`. The second checks the data accounting, chronological split, likelihood fits, service-order calculations, closed-form expectations, Monte Carlo estimates, and historical waste totals.

## Build the appendix

```powershell
python appendix/render_tables.py
Set-Location appendix
pdflatex -interaction=nonstopmode pasta_co_computational_appendix_draft_2.tex
pdflatex -interaction=nonstopmode pasta_co_computational_appendix_draft_2.tex
```
