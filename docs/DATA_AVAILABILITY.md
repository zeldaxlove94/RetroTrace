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
  it retains CC BY-SA 4.0 and upstream attribution. The [frozen processed splits](https://huggingface.co/datasets/perrylin315/RetroTrace-ORD-50K/tree/155aa6ecc2cab28ee8870a1a7667a95f374c8f30)
  include model-ready inputs and Edit/Product SFT examples.

## Trained assets and result archive

DeepSeek-R1-Distill-Qwen-7B is obtained from its upstream distribution.
Project-specific graph/reranker checkpoints and Edit/Product LoRA adapters
are available under MIT in the [frozen model and results repository](https://huggingface.co/perrylin315/RetroTrace-models/tree/f3e606d3bd76cb5cb27dea01791e0c09b4fc0d05).
It also contains all 20,309 saved target JSON records (including labelled
smoke records), saved routes, summaries and training/protocol audits. The
compact results retain 20,546 files; 185,114 legacy raw-candidate cache
files are excluded. These caches are not required to inspect saved results,
but replaying the historical cached inference runtime is a separate task.
The MIT source snapshot at commit `35b3c583876c3403ba7622d20fb0cb657978c411`
is archived alongside the models. The processed ORD corpus has separate
CC BY-SA 4.0 terms; third-party base weights and inventories retain their
upstream terms.

Code versions are identified by immutable Git commits, and the links above
point to fixed Hugging Face revisions. The release was checked anonymously
against every published file hash; see [the receipt](HF_RELEASE_20261201.json).
The local compact archive was rebuilt with byte-identical payload files;
its gzip container hash differs from the original server compact archive.
Both identities and the file-level verification are retained in the manifest.
No unissued DOI is claimed.
