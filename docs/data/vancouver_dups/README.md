# Vancouver, WA: AI curb-ramp labels that were sent twice

Data behind the 2026-12-24 correction in [`docs/ps-clustering-eval.md`](../../ps-clustering-eval.md).
Written by claude-opus-5-6. Everything came from read-only public API pulls; nothing was sent to a
server, and **no label has been removed**: the `remove` column is a proposal for Jon to decide.

`vancouver-wa_pairs.csv` has 1,357 rows, one per pair, keyed by (`city`, label id). A `label_id` means
nothing without its city. No id appears twice, and no id is on both sides. sha256
`9feefee67b65c1fe6a584e5627990130c1348556115c83011e47ae5ac3c5ee49`.

- **Keep rule** (`reason`): most decided votes, then any vote, then the earlier copy.
- `needs_human` = 1 on the two pairs where the removed copy also carries a vote.
- `*_cluster` are live cluster ids on the pull date; they change when the server re-clusters.
- The first copies are 1,357 of label ids 24921 to 26280 (2025-09-18, 22:05:34 to 22:07:29 UTC).

## Scripts

One-off analysis scripts, kept as run (two print statements that showed voter-id prefixes and image
contributors were cut). Run them from this directory, `pull.py` and `pull2.py` first. They read local
files under `~/Git` and `~/Data`, need numpy and scipy, and live data has moved on, so a fresh pull will
not match exactly.

| script | what |
|---|---|
| `pull.py`, `pull2.py` | the public API pulls |
| `analyze.py` | pairs, keep rule, `vancouver-wa_pairs.csv`, before/after re-cluster |
| `effects.py` | order noise, random-removal control, access-score exposure |
| `evalfx.py` | the correction's table (fetches the City's curb-ramp inventory) |
| `contam.py` | duplicates inside our own dataset files |
| `cross.py`, `crossb.py`, `reup.py` | the same search in Richmond, Laurens and Juneau: none found |

## Inputs (not committed: the label pulls carry user ids)

sha256 of each uncompressed file, pulled 2026-12-24. `inventory` is the script's own JSON dump.

```
2479f42ede4c2299f2f585a10f7712ce9bd8088ea97c09119d7a8d213a0947c5  inventory
2ad4823d0892119f094589a2f6bdaf720e4ec14a92bbf0e6e0d930b37fadb187  juneau_ai
4b554ce1e2f9bcda630aa16691bd140deac6742661cdea8a71578a1bb3cec432  laurens_ai
d3490efedfcaca8dce923090ea8f881a7afb327de1f67a97939837dcf594f0a7  richmond_ai
7e085ea44c4eef216e06ce244d33a206584ed2e7d3b88ec8fb6c5067d6931269  v_as_config
0377e4539d4209e7065c38175023d66291342bb195533a9fa008fa10693e45e0  v_as_inter
2c2579debb7cad9121cc68daff9fa6b8fc4f975f554746089064235d25574f84  v_as_regions
4af7a093c96201b41b4bfc9e1aebf4e44c2fe6c1d3ae0dfc60a8ff7cf0151d49  v_as_streets
23d998d75d1c56c151ac5076db3cc2452d78c43b92c883325470656e692a21b5  v_cards
fbffdb6a098634778c6afe4fcf9370bb8600bcc4c29e9bbdfcabc159ec08ebf0  v_clusters_all
22857fd9ef37471dac48d0e87c003ae6aaae80975e416f9e17f8bbac99f973f2  v_dataset
795ca6d87043559b0b56c9c444eb7e0b23067589c4b38b626fef4c38165b6b50  v_edits
a400f9b9f18ef9f62b099019628f634fed4926c62800d405c302e9213381166b  v_human_all
2f1b47fcd340d1c7ff3b022ac7c53ffc53069549a4734efbff89e766a6625be3  v_stats
c8f04678f9d105840e0b6fec948765e1833e38fcdc0d1714f920a5d26898748d  vancouver_ai
d06fc7871112a0d4e111d75ae4ce58c31b41b633f84e7e488ec554dc17bc9d7c  vancouver_clusters
02c05dfd175d0ae83d2af0c8a07d4c0795514f1f4e1039ee2c19651232c9c495  vancouver_human
f64bec62cf3b9faf25a0b64f7c6c122b8d512d49260713fc70040f3c5aaa5499  vancouver_votes
```
