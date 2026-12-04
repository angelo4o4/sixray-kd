"""Compare the validation-selected PKD detector with the archived control for each seed."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

def report(root, reference):
    rows = []
    for seed in range(43,47):
        for split in ("val","test"):
            path = root/"evaluation"/f"seed_{seed}_pkd_encoder_aug_{split}.json"
            if not path.exists():
                continue
            pkd = json.loads(path.read_text())
            control = json.loads((reference/f"seed_{seed}_control_aug_{split}.json").read_text())
            def metrics(result):
                m=result["metrics"]
                assert m["classes"] == list(range(5))
                return {**{k:m[k] for k in ("map","map_50","map_75")},
                        **dict(zip(control["class_names"],m["map_per_class"], strict=True))}
            a,b=metrics(control),metrics(pkd)
            for key in a:
                rows.append(dict(seed=seed,split=split,metric=key,control=a[key],pkd=b[key],paired_gain=b[key]-a[key]))
    if rows:
        path=root/"paired_results.csv"
        with path.with_suffix(".tmp").open("w",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        path.with_suffix(".tmp").replace(path)
    if len(rows)==4*2*8:
        summary={}
        for split in ("val","test"):
            summary[split]={}
            for metric in sorted(set(r["metric"] for r in rows)):
                group=[r for r in rows if r["metric"]==metric and r["split"]==split]
                summary[split][metric]={key:{"mean":mean(r[key] for r in group),"sample_sd":stdev(r[key] for r in group)} for key in ("control","pkd","paired_gain")}
        (root/"summary.json").write_text(json.dumps(summary,indent=2))
