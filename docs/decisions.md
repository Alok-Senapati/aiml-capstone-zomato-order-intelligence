# Decisions

| Context | Decision | Consequence |
|---|---|---|
| The source has duplicate orders and missing weather. | Deduplicate before stratification and preserve missing inputs in the modelling files. | Fold-specific preprocessing learns the fill values. |
| The two cancellation errors carry different costs. | Choose the operating threshold on training out-of-fold scores. | Altering the business cost requires another threshold sweep. |
| Short policy documents describe standalone rules. | Keep each policy intact and refuse low-similarity questions. | Users receive intact conditions, but unusual phrasings can be refused. |
| Predictions need latency and quality monitoring. | Store the score and runtime metadata only. | Operators can diagnose tail latency without retaining raw order requests. |

## Risk register

| Risk | Signal | Response |
|---|---|---|
| Dispatch estimates drift during storms | Distance and weather PSI, ETA residuals | Compare with dispatch records before retraining. |
| City performance varies | Recall and selection rates by city | Review representative labels and estimate uncertainty. |
| Assistant selects the wrong policy | Golden-set top-three and judge scores | Review failures and add phrasing variants to the evaluation set. |
| Untrusted model artifact | Changed file hash | Verify provenance before loading. |
