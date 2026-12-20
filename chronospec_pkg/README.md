# ChronoSpec 0.4.0

ChronoSpec estimates how concentrated a gene's expression is across cell
lineages. It can also detect a change in the dominant lineage when overall
specificity stays constant.

## From single cells to a time contrast

Install from the package directory with `python -m pip install -e .`.
The example assumes an AnnData object with raw UMI counts, one condition
and region, and time labels that include `0h` and `7d`.

```python
import chronospec as cs

pb = cs.pp.pseudobulk(
    adata,
    layer="counts",
    groupby=["donor", "time", "condition", "region", "lineage"],
    min_cells=40,
    block_size=20000,
)

cs.tl.specificity(pb, stratum_cols=["time"], reference_stratum="0h")
pair = pb.uns["chronospec"]["longitudinal"]["0h->7d"]
hits = pair["gene_names"][pair["practical_remodel_call"]]
cs.pl.trajectory(pb, genes=["FOLH1", "RNF112"])
```

For just one comparison, call `cs.tl.specificity_longitudinal(pb, "0h", "7d")`.
Subset to the condition and region of interest before comparing times.
For multiple factors, `specificity` joins present stratum columns with `|`
and compares each label to the first sorted label unless you set
`reference_stratum`. Use `inplace=False` to return the results directly.

## Reading the estimates

- **Aggregation.** Subgroup `valid_group` flags are diagnostic. Counts,
  library sizes and cell counts are summed by donor and lineage before
  filtering on total cells per lineage within a stratum (default 20).
  Supply `obs["library_size"]` for gene panels. Without it, depth is the
  row sum. Without `n_cells`, only the positive-depth filter applies.
- **Static specificity.** A donor-blocked negative-binomial quasi-likelihood
  model estimates lineage rates. Positive-part Stein shrinkage precedes
  unweighted Yanai τ. The 95% interval contains the estimate and includes
  zero when the homogeneity test gives p ≥ 0.05. Single-donor fits use a
  fixed dispersion of 0.15 and unit quasi-likelihood scale. Interpret
  these as exploratory because there is no between-donor replication.
- **Longitudinal change.** Each pair uses shared lineages and joint
  shrinkage. Use `delta_tau` and `dtau_ci_lo` / `dtau_ci_hi` for change.
  Subtracting separately fitted static estimates can give a different
  result. `qval_scalar_vst` tests change in τ. `qval_vector_remodel` also
  detects redistribution among lineages. Both use Benjamini–Hochberg
  adjustment across observable genes within each comparison.
- **Interpretation.** The practical call requires vector q < 0.05 plus
  either |Δτ| ≥ `min_abs_delta_tau` (default 0.05) or a dominant-lineage
  swap. `dtau_dom` and `dtau_off` decompose Δτ into the baseline dominant
  lineage and the rest. Mechanism labels describe patterns in the estimated
  rates. Interpret them alongside the practical call.

## Additional analyses

* `cs.tl.chronobbb_sensitivity(tau_min, tau_max, cns_mpo)` reports both
  endpoint quadrants for each target and withholds a stable label if
  the quadrants differ or data are missing.
* `cs.tl.sri_orthogonal` reports the attainable two-sided permutation
  floor for a split vehicle group or an external injury axis.
* `cs.tl.fit_spillover_state_space_loco` forecasts each interval using
  the flux measured at its start. Set `causal_flux=False` for a sensitivity
  analysis using the average of both endpoints.
