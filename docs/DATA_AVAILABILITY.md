# Data and model availability

The code repository includes frozen protocol settings, fixed-500 target
identifiers, aggregate numerical results, original source hashes and
synthetic CPU regression fixtures. It does not contain the full per-target
result archive, generation caches or trained neural assets.

## Benchmark sources

- **PaRoutes n5:** https://zenodo.org/records/7341155 . Exact target and stock
  hashes and a verified-download helper are documented in [ASSETS.md](ASSETS.md).
- **ChEMBL-1000 challenge targets:** `Data/Test/chembl_1000.pkl` in
  https://github.com/L-AJ/GuideRetro . This is the challenge-filtered benchmark
  collection used by PDVN and GuideRetro, not all of ChEMBL.
- **ChEMBL evaluation stock:** `dataset/origin_dict.csv` from the
  author-linked `retro_data.zip`, with 23,081,629 data rows. The source link,
  exact hashes and audit procedure are retained in
  [the Phase34 asset protocol](../experiments/weighted_astar_v1/PHASE34_CHEMBL1000_README.md).
  The file is not redistributed; upstream access and terms apply.
- **Underlying ORD resource:** https://open-reaction-database.org/ . The
  project-specific ORD Retro 50K Closed v2 processed split is a distinct asset;
  it retains CC BY-SA 4.0 and upstream attribution. Its hosted release link
  will be added after upload and verification.

## Trained assets and result archive

DeepSeek-R1-Distill-Qwen-7B is obtained from its upstream distribution.
Project-specific graph/reranker checkpoints and Edit/Product LoRA adapters
are not bundled. The author approved MIT terms for these project assets.
Their hosted locations and the final per-target result archive will be linked
after upload and verification. The processed ORD corpus has separate CC BY-SA
4.0 terms; third-party base weights and inventories retain their upstream terms.

Code versions can be identified by immutable Git commits. Asset records
should cite the exact hosting revision after upload; no unissued DOI is claimed.
