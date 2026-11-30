# Locked-1000 overlap analysis (Phase 13)

This phase combines the two completed, frozen 500-target paired comparisons. It
does not run a search or inspect outcomes for the remaining PaRoutes targets.

It reports paired Weighted-first versus Direct Retro*-0 success for:

- all 1,000 evaluated targets;
- targets whose exact canonical product is absent from Closed-v2 train;
- a conservative subset absent from every Closed and candidate split.

The exact-product audit does not imply scaffold- or route-level independence.

## Run

```bash
bash -n experiments/weighted_astar_v1/run_locked1000_overlap_analysis.sh
python -m py_compile experiments/weighted_astar_v1/analyze_locked1000_overlap.py
bash experiments/weighted_astar_v1/run_locked1000_overlap_analysis.sh
```

## Result to inspect

```text
work/weighted_astar_paroutes_n5/locked1000_overlap_analysis_v1/summary.json
```
