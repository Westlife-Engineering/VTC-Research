# VisA · macaroni2 / 026

Single-case illustration for the [E006 efficiency study](../../../../REPORT.md). Source code and protocol at 8be43645613902da13275b6482a7358d49aabaf5. Case ID, original image and mask hashes, map fingerprint, run ID and replay ID are in case.json. The renderer uses the final selected path. Competing trial prefixes are excluded.

- input.jpg and mask.png are 672 × 672 display derivatives of VisA, resized with bicubic and nearest-neighbor interpolation respectively. The mask is binarized. Source [VisA](https://registry.opendata.aws/visa/) by Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and Onkar Dabeer (2022), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- maps are four row-major 24 × 24 float32 nearest-normal distance grids. The layer maps were max-pooled over 2 × 2 patches before archiving. Source extension/adaptive/maps/test-VisA/input.npy matched by sha256 on Merger, L8, L16, L24 in order.
- order contains the selected 0-based cell IDs in winning order from oracle.json.gz. Language input uses original spatial order. The ground-truth intersections and areas in gt come from inputs/VisA.json and are for evaluation only. Coverage uses original mask areas. outputs are Full and routed in this order, checked against observations.jsonl.gz and products.json. This is a selected example, not an aggregate quality estimate.
