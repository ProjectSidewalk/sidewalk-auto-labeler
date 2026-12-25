# Vancouver, WA: AI curb-ramp labels that were sent twice

Data behind the 2026-12-24 correction in [`docs/ps-clustering-eval.md`](../../ps-clustering-eval.md)
([#255](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/255)). Written by
claude-opus-5-6. **No label has been removed from any server.** Which copy is "extra" is a
proposal for Jon to decide.

| file | what |
|---|---|
| `pairs.csv` | 1,357 rows, one per pair: `city`, the label id to keep, the extra label id, why, and how many votes the extra carries (1 on two rows, else 0) |
| `arms.csv` | each clustering arm scored with and without the extras. `frame` is the fusion camera height in metres (`-` = none used; 2.5 stands in for the published `auto`, which put every pano at 2.5 m but needs a depth index not at hand); blank `near*` = not measured for that row |

A `label_id` means nothing without its `city`. A pair is two labels with the same city, user, pano,
label type and pixel; the script also requires the same position and confidence. It keeps the copy with
the most Agree/Disagree votes, then the most votes of any kind, then the earlier one.

## Reproduce

Offline, a few minutes, with pandas, scipy, haversine and shapely installed:

```bash
python scripts/duplicate_labels.py pairs vancouver-wa vancouver_ai.gz --out pairs.csv
python scripts/duplicate_labels.py score vancouver_ai.gz --pairs pairs.csv \
    --human-labels vancouver_human.gz --clusters vancouver_clusters.gz \
    --inventory inventory.json.gz --run-dir <dir holding results.jsonl> --out arms.csv
```

The inputs are not committed: the label pulls carry user ids. They were pulled on 2026-12-24
and live data moves on, so a fresh pull will not match exactly. sha256 of each uncompressed file:

| file | from | sha256 |
|---|---|---|
| `vancouver_ai` | `/v3/api/rawLabels?labelSource=ai&filetype=csv` | `c8f04678f9d105840e0b6fec948765e1833e38fcdc0d1714f920a5d26898748d` |
| `vancouver_human` | `/v3/api/rawLabels?labelSource=human&labelType=CurbRamp&filetype=csv` | `02c05dfd175d0ae83d2af0c8a07d4c0795514f1f4e1039ee2c19651232c9c495` |
| `vancouver_clusters` | `/v3/api/labelClusters?labelType=CurbRamp&includeRawLabels=true&filetype=geojson` | `d06fc7871112a0d4e111d75ae4ce58c31b41b633f84e7e488ec554dc17bc9d7c` |
| `inventory.json` | City of Vancouver `COV_TransCurbRamp`, `STATUS = 'Available'` | `2479f42ede4c2299f2f585a10f7712ce9bd8088ea97c09119d7a8d213a0947c5` |
| `results.jsonl` | the store-rebuilt run (#56) | `7fdf4005824f3edbebb93c6f365d25c54d1c61384b801b0213aaafa97ef79f28` |

The same `pairs` search on that day's pulls of Richmond (12,962 AI labels), Laurens (1,575) and Juneau
(4,932) found none.
