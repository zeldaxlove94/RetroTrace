# Assets, access and redistribution

## Included

Original project source code and provenance hashes, synthetic CPU fixtures,
frozen numerical aggregates, protocol settings and fixed target IDs.
Original source bytes are preserved so that existing source-hash gates and
AST-based regression fixtures remain meaningful.

## Not included

- The DeepSeek-R1-Distill-Qwen-7B base model or project checkpoints/adapters.
- PaRoutes or ChEMBL/eMolecules inventories, processed reaction datasets,
  full saved-route corpora or persistent generation caches.
- Credentials, browser/session files, local environments or the manuscript.
- Bundled copies of Syntheseus, RDKit, PyTorch, Transformers or other dependencies.

The author has approved MIT release terms for project-specific trained assets,
and CC BY-SA 4.0 for the processed ORD corpus. The files are not bundled here;
hosted access will be linked after upload and verification.

## PaRoutes n5

Source: https://zenodo.org/records/7341155 . Review the record's license and
citation terms before obtaining or redistributing its files.

| File | SHA-256 |
|---|---|
| targets_n5.txt | dd5d37e63ec05c3d72fee14607e4bd90d0ccc4eedf38129cd69dab3e5bdb0e56 |
| stock_n5.txt | 199ec2d9fad0638c3ae53f2ea091dcd6bf9207a938b12ae1aa9429c37dd097af |

`python scripts/fetch_paroutes.py` downloads and validates those files into
the ignored `data/external/` directory. It does not run during installation,
CI or CPU tests. The target file contains 10,000 nonempty records; a missing
final newline makes `wc -l` one lower.

## Model manifest

`configs/model_assets.example.json` names the five required local assets.
The original manifest builder also hashes runtime source files. In Stage 1,
generator-score ranking does not invoke the learned reranker; the historical
loader still validates all manifest asset paths. Fallback scoring uses the
reranker separately. Do not remove an asset silently or substitute a new
model while retaining an old fingerprint.

Absolute paths form part of the historical manifest identity. A newly frozen
local manifest can therefore have a different fingerprint. Reusing an old
cache requires matching identities; otherwise use a fresh cache.

## Other resources

Obtain Syntheseus 0.8.0 from its upstream distribution
(https://github.com/microsoft/syntheseus); its MIT license is independent of
this project's MIT license. Obtain the DeepSeek model from its official
model distribution and follow the model card and upstream terms. The ChEMBL
challenge collection, eMolecules stock and processed ORD corpus need their
own provenance and access descriptions; no redistribution permission is
assumed for them here.
