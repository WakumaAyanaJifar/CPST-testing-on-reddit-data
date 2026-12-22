# Replicate from the original inputs

Install the CF2E analysis requirements. Use Python 3.10 or newer. ROOT is the extracted CF2E repository directory with scripts and data. PRIVATE is the folder with the four original uploaded split CSV files. Run from the extracted results folder. Use a copy to keep the supplied results intact.

    python check.py ROOT PRIVATE
    python diagnostics.py ROOT PRIVATE
    python adjusted.py ROOT PRIVATE

Use quotes around paths containing spaces. Bootstrap jobs use six and five workers, respectively. Each script checks the full-sample row order against both private record halves using all shared numerical features (absolute and relative tolerances 1e-11) and categorical labels. The public IDs differ. The temporary correspondence stays in process memory. Weekly author membership, cohort and total counts are checked. The raw SQLite database is unnecessary for these scripts.

indicators and medians report feature reliabilities. repeatability reproduces the weekly control. loadings lists unit PC weights, correlations with component scores, explained fractions and counts. As in the archive, missing adjusted rank scores are imputed at zero for PCA. Reply timing scores exclude authors with neither measure. spearman and pair_N use pairwise observed values. signed_components uses mean-oriented component scores. P excludes reply timing, C excludes link features, Pt and St denote physical and social textual proxies. sensitivity shows five specifications and two weighting choices. reduced drops all three control indicators without adding controls. adjusted_intervals reports the joint adjustment. bootstrap summarises paired draws, with invalid estimates blank in draws.csv.gz. Raw in that file means no reliability correction, with volume and tenure still adjusted. Scripts validate the original PCA scores on the common sample and the archived results. No raw inputs are bundled.
