"""Plan the initial split from smoke costs, excluding the repeated direct runs."""
from run import CFG, GROUPS, Path, lines, json, dump

root=Path(json.loads(CFG.read_bytes())['root'])
verified=json.loads((root/'validated.json').read_bytes())
cohort=lines(root/'manifest.jsonl')
costs={}
for g,f in zip(GROUPS,verified['folders'],strict=True):
    rows=lines(Path(f)/(g+'-00000.jsonl'))
    # Smoke encodes twice per image to test cache equality. Preprocessing is shared.
    vision=sum({r['image_id']:r['visual_seconds_shared'] for r in rows}.values())/16
    decode=sum(r['seconds'] for r in rows)/16
    costs[g]=vision*len(cohort)+decode*17863
gpus=round(8*costs['fourier']/sum(costs.values()))
summary=dict(projected_gpu_seconds=costs, ideal_wall_seconds=sum(costs.values())/8,
             split=[gpus,8-gpus], smoke_images=8, smoke_questions=16)
dump(root/'estimate.json',summary)
print(json.dumps(summary,indent=2))
