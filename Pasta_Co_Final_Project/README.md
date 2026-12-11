# Pasta & Co. verification package

This folder contains the corrected December paper, the 245-date historical CSV, a reproducible implementation of the censored-Poisson model, independent tests, generated results, and the computational appendix. The paper's dataset-dependent statements and tables use the complete 245-date run; its writing and section structure otherwise remain unchanged.

## Run the analysis

From this folder:

```powershell
python run_verification.py
python -m unittest discover -s tests -v
```

The first command regenerates every CSV in `results/`. The second checks the data accounting, chronological split, likelihood fits, service-order calculations, closed-form expectations, Monte Carlo estimates, and historical waste totals.

## Build the corrected paper

```powershell
python paper/render_figures.py  # writes standalone graphs to assets/
Set-Location paper
pdflatex -interaction=nonstopmode Pasta_Co_Final_Corrected.tex
pdflatex -interaction=nonstopmode Pasta_Co_Final_Corrected.tex
```

## Build the appendix

```powershell
python appendix/render_tables.py
Set-Location appendix
pdflatex -interaction=nonstopmode pasta_co_computational_appendix.tex
pdflatex -interaction=nonstopmode pasta_co_computational_appendix.tex
```
