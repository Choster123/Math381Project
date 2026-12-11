# Paper assets

This folder contains the standalone graphs, their source data, and the generated appendix tables used by the corrected project. The graphs are generated directly from the verified CSV files in `results/` by running:

```powershell
python paper/render_figures.py
```

- `figure_1_validation.png`: observed and predicted held-out sellout percentages
- `figure_1_validation_data.csv`: verified data used by Figure 1
- `figure_2_policy.png`: weekly waste and service-level policy comparison
- `figure_2_policy_data.csv`: verified data used by Figure 2
- `generated_tables.tex`: generated table bundle used by the computational appendix
