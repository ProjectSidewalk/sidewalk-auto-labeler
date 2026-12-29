# Production deployment

How a city actually gets labeled, end to end, on the machines we really use. The
[`README.md`](../README.md) explains *what* the pipeline is and documents every flag;
[`makeability-quickstart.md`](makeability-quickstart.md) is the RA-facing happy path for a
single-box run on the lab GPU server. This document covers the part neither of them does:
the **multi-host production path** — a Slurm GPU cluster (UW Hyak, `klone`), where every
city run from Richmond onward was actually detected, and the lab file server, where all of
their imagery is archived.

> **Account names below are placeholders.** `<netid>`, `<group>`, and `<slurm-account>`
> are per-user and per-lab; substitute your own. Nothing in this document is a
> credential — but don't copy the paths literally. Hostnames are real where the rest of
> the repo already names them (`makelab2`, the lab file server); both it and the cluster
> sit behind institutional auth.

---

## There is no automated deployment — and that is deliberate

Worth stating up front, because it is the single most load-bearing fact about operating
this repo, and it is invisible from the code:

- **No webhooks.** Unlike [`SidewalkWebpage`](https://github.com/ProjectSidewalk/SidewalkWebpage),
  this repo has no webhook of any kind configured on GitHub.
- **No CI/CD deploy.** The only GitHub Actions workflow is
  [`tests.yml`](../.github/workflows/tests.yml) — it runs `pytest` and ships nothing.
  There are no Actions secrets, no environments, no deployments.
- **No branch protection, no rulesets.**
- **No cron jobs and no systemd timers** on any of the hosts.
- **No server-side checkout.** The Project Sidewalk server never pulls this code; it only
  ever receives HTTP POSTs from [`send_to_ps.py`](../send_to_ps.py), which a human runs.

Every stage below is launched by hand. Nothing observes a branch, a tag, or a push.
The practical consequences:

- Merging to the default branch deploys **nothing**. A city run keeps using whatever
  commit is checked out on the host it runs on, until someone updates that checkout.
- Conversely, **renaming the default branch cannot break production.** The only place the
  default branch name appears in this repo is the `push:` trigger in `tests.yml`.
- The flip side: **the checkouts drift.** They routinely sit on whichever
  `add-<city>-area` branch ran last, which is rarely the one you want next. Always check
  `git -C $SAL_ROOT/repo log --oneline -1` before you launch, and see
  [The branch guard](#the-branch-guard-copy-it-into-every-sbatch) below.

---

## Where each stage runs

| Stage | Host | Why there |
| :--- | :--- | :--- |
| Scope the area (`--scan-only`) | laptop | No GPU needed; it just counts panos |
| Smoke test (25–100 panos) | laptop / lab GPU box | Catch a bad geometry before burning cluster hours |
| **Full detection run** | **Hyak cluster, `ckpt-g2`, 1× L40S** | Free (checkpoint partition), fastest GPU we have access to |
| Native-res imagery archive | **lab file server (`makelab2`)** | Hundreds of GB per city — far past the cluster's quota (see below) |
| Benchmark bundle → GT review | `makelab2` → [RampNet](https://github.com/ProjectSidewalk/RampNet) | Only this repo can fetch pixels; scoring lives in RampNet |
| Multi-view fusion | laptop | CPU-only, no network — reads a finished `runs/<city>/` |
| Submit to Project Sidewalk | laptop | Just HTTP POSTs to the city's server |

The lab GPU box also has a GPU (A40) and can do the whole detection run itself — that is
what `makeability-quickstart.md` describes, and it is the right choice for a small city or
when the cluster is congested. Hyak is faster and doesn't compete with the lab's
[`sidewalk-ai-api`](https://github.com/ProjectSidewalk/sidewalk-ai-api) service for the A40.

### Compute on the cluster, storage on the lab server

These are two different machines for a reason, and it is not preference — the cluster
**physically cannot hold the output**:

| Cluster storage | Quota | In use |
| :--- | :--- | :--- |
| Shared group scratch | 1 TB, and 1M files | **~87% full, ~80% of the file quota** |
| Per-user home | 10 GB | **100% full** |

A single city's native-res archive runs from 23 GB (Richmond) to 1.2 TB (Bend). Bend alone
exceeds the entire shared group quota; Clovis (846 GB) would consume nearly all of it. The
file-count quota bites just as hard — one pano is one file, so a 35k-pano city is 35k files
against a 1M shared ceiling.

That scratch space is **shared across the whole lab**, so filling it doesn't just fail your
job, it breaks everyone else's. Cluster storage is a **staging area, not a destination**:
finish the run, copy the (small) run directory off, archive the (huge) imagery on the lab
file server, and clean up. Treat anything left on the cluster as transient.

---

## 1. Scope and smoke-test locally

Never send an unscoped geometry to the cluster.

```bash
python main.py example_geojson/<city>.geojson --name <city> --scan-only
```

This loads no model and processes nothing — it reports the pano count and a runtime
estimate. Note that the estimate's throughput constant is calibrated to a local RTX 3070
and is **pessimistic by ~3.5× for an L40S** (São Paulo: estimated 9.4 h, actual 2.7 h).
Use it for order-of-magnitude scoping, not for `--time`.

Then do a real smoke run of a few dozen panos before committing cluster hours — it is the
cheapest way to catch a geometry that is empty, inverted, or in the wrong hemisphere.

The GeoJSON may be a bare `Polygon`/`MultiPolygon` or one wrapped in a
`Feature`/`FeatureCollection`; `main.py` extracts the geometry before hashing, so either form
binds to the same run. City geometries live on their own `add-<city>-area` branch until merged.

---

## 2. Get the code onto the cluster — via a git bundle

The cluster has no credentials for our GitHub org, and a new city's geometry usually lives
on an unpushed branch. A **git bundle** solves both: it is a single file containing exactly
the refs you choose, and `git` treats it as a remote.

Throughout this section:

```bash
SAL_ROOT=/gscratch/<group>/<netid>/sidewalk-auto-labeler   # cluster work dir
```

First time (creates `repo/` and the conda env, ~15 min, mostly the CUDA torch wheel):

```bash
# locally — pack the branches you need
git bundle create sal.bundle --all
scp sal.bundle klone:$SAL_ROOT/sal.bundle

# on the cluster — idempotent setup
bash $SAL_ROOT/hyak_sal_setup.sh
```

> ⚠️ **`hyak_sal_setup.sh` is not in this repo** — like the archive drivers in §5, it
> lives only in `$SAL_ROOT` on the cluster, so a genuinely first-time setup means copying
> it from an existing `$SAL_ROOT` (or writing the equivalent: unbundle into `repo/`,
> install miniforge, `conda create` the `sal` env, `pip install -r requirements.txt` plus
> the CUDA torch wheel). It also ends with a **hardcoded `git checkout mapillary-source`**
> — a stale branch from the first Richmond run — so a fresh setup leaves you on the
> *wrong* branch. Check out the branch you actually want before submitting, and rely on
> the branch guard below to catch it if you forget.

Updating an existing checkout — an **incremental** bundle is a couple of KB rather than
14 MB, since it carries only the new commits:

```bash
# locally — everything on the city branch the cluster doesn't have yet
git bundle create <city>2.bundle <last-commit-cluster-has>..add-<city>-area
scp <city>2.bundle klone:$SAL_ROOT/
```

```bash
# on the cluster
cd $SAL_ROOT/repo
git fetch ../<city>2.bundle 'refs/heads/*:refs/remotes/origin/*'
git checkout add-<city>-area && git merge --ff-only origin/add-<city>-area
```

Note that `repo`'s `origin` is a **local bundle file**, not GitHub. Nothing on the cluster
tracks the GitHub repo, so nothing on the cluster is affected by anything done to it —
including renaming a branch.

---

## 3. Submit the run (Slurm)

Never run detection on a login node. Hyak reaps heavy login-node processes, and that reap
also kills any shared SSH control master, so a violation breaks other people's sessions too.

The template below is the most refined of our run scripts and the one to copy for a new
city. Every non-obvious line earned its place:

```bash
#!/bin/bash
#SBATCH --job-name=sal-<city>
#SBATCH --account=<slurm-account>
#SBATCH --partition=ckpt-g2          # free checkpoint partition — preemptible
#SBATCH --gpus=l40s:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --time=2-00:00:00
#SBATCH --requeue                    # REQUIRED on ckpt: restart after preemption
#SBATCH --open-mode=append           # so a requeue doesn't truncate the log
#SBATCH --output=%x_%j.log
set -euo pipefail
WORKDIR="$SAL_ROOT"
export HF_HOME=$WORKDIR/hf_home
export HF_HUB_OFFLINE=1              # see "HF_HUB_OFFLINE" below
source "$WORKDIR/miniforge3/etc/profile.d/conda.sh"
conda activate sal
cd "$WORKDIR/repo"

git rev-parse --abbrev-ref HEAD | grep -qx add-<city>-area \
  || { echo "FATAL: repo is not on add-<city>-area"; exit 1; }

python -c "import requests; requests.get('https://maps.googleapis.com', timeout=10); print('network OK')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python main.py example_geojson/<city>.geojson --name <city>
```

> **Two lines change for a Mapillary city** (Clovis and Morgantown were both run this
> way). Make the token available (export it, or keep it in the checkout's `.env`) —
> `sources/mapillary.py` hard-exits without it, and Slurm does not inherit your login
> shell's environment:
>
> ```bash
> export MAPILLARY_ACCESS_TOKEN='MLY|...'   # quoted: unquoted, the MLY|id|hash token parses as a pipe
> # ...or skip the export: main.py loads ./.env itself. Never `. .env` in bash unless the
> # value inside it is quoted, for the same reason.
> ```
>
> …and point the preflight at the host the run actually talks to, since
> `maps.googleapis.com` says nothing about Mapillary reachability:
>
> ```bash
> python -c "import requests; requests.get('https://graph.mapillary.com', timeout=10); print('network OK')"
> ```

```bash
cd $SAL_ROOT && sbatch sal_<city>.sbatch
```

### Why `ckpt-g2` is safe here

`ckpt` is free but **preemptible** — your job can be killed at any moment and requeued.
That is normally a serious constraint, and here it is nearly free, because the pipeline is
checkpointed at the pano level: `runs/<city>/already_processed.txt` is appended and flushed
line by line, so a requeued job re-runs the ~1 min coverage rescan and then picks up exactly
where it stopped. Gainesville survived a real preemption with zero lost work.

`--requeue` and `--open-mode=append` are what make that true. Without them a preemption
ends the run silently, or the restart truncates the log you would use to diagnose it.

### The branch guard: copy it into every sbatch

The `git rev-parse | grep -qx` line is not ceremony. A requeue can land hours later on a
tree that someone (or a past you) left on a different branch. A run directory is bound to
one geometry hash and one imagery source, so the wrong branch would abort mid-run — or, if
the geometry file merely doesn't exist there, waste the allocation. Failing in the first
second is much cheaper.

### `HF_HUB_OFFLINE=1`

The RampNet weights (~690 MB) are already in `$HF_HOME`. Without this, one run hung for
**over 11 minutes** at startup on an unauthenticated Hub call checking for updates (5 s of
CPU, RSS stuck at 590 MB — it looks like a crash, not a stall). Offline mode uses the cache
directly: same revision, no network dependency, and it fails fast instead of hanging if the
cache is ever incomplete.

### The network preflight

Compute nodes are not guaranteed to reach the imagery APIs. One `requests.get` costs a
second and turns "silently zero results for two hours" into an immediate, obvious failure.
It only buys you that if it names the host the run will actually use, so swap it for
`graph.mapillary.com` on a Mapillary city.

### GSV runs don't end when the progress bar does

A GSV run finishes with an automatic **gap-fill phase** (issue #32): link-target panos that
the run's own records reference but the tile scan never enumerated get fetched by id and
kept if in-area, iterating until the view graph is closed. Two operational consequences:

- Wall clock runs past what `--scan-only` estimated — that estimate covers the main pass
  only. Size `--time` with headroom.
- A run made before this existed can be retrofitted without re-detecting anything:
  `python main.py runs/<city>/area.geojson --name <city> --gap-fill-only`
  (add `--scan-only` to just count the missing targets first).

Each pass is recorded as a `phase: gap_fill` entry in the manifest's run history, so you
can tell from the manifest alone whether a given run's graph was closed.

### Monitoring

```bash
squeue -u $USER
tail -20 $SAL_ROOT/sal-<city>_<jobid>.log
sacct -j <jobid> --format=JobID,JobName%20,Elapsed,State
```

### Measured throughput

São Paulo (Brás + Sé/Cambuci/Bom Retiro, 13.95 km², GSV) — `ckpt-g2`, one L40S, 16 CPUs,
64 GB:

| | |
| :--- | :--- |
| Wall clock | **2 h 39 m** (`COMPLETED`, no preemption) |
| Panos processed | 22,540 (9 failed → retried on a later pass) |
| Effective rate | **≈ 2.4 panos/sec**, including the coverage scan |

For comparison, the lab A40 runs ~1.7 panos/sec while sharing the card with
`sidewalk-ai-api`. Cluster run logs for every city are kept beside the sbatch files in
`$SAL_ROOT`.

---

## 4. Get the run directory off the cluster

Do this promptly — cluster scratch is shared, quota-tight, and not where results live. The
run directory is the deliverable, and it is small (São Paulo's `results.jsonl` is 41 MB for
22.7k panos):

```
runs/<city>/results.jsonl        # one JSON line per successfully processed pano
runs/<city>/manifest.json        # geometry hash, model provenance, source, storage floor
runs/<city>/area.geojson         # exact geometry used
runs/<city>/already_processed.txt
```

Copy `results.jsonl`, `manifest.json`, and `area.geojson` to wherever the next stage runs —
the lab file server for archiving, and your laptop for fusion and submission (`scp`/`rsync`).

Keep `already_processed.txt` with the copy you might resume from; without it a rerun
re-downloads everything.

---

## 5. Archive the imagery at native resolution (lab file server)

This is the step that must happen **soon after** the run: GSV panoramas decay — Google
retires imagery, and once it is gone the pixels are unrecoverable. Bend lost 8 panos this
way. The archive is also RampNet's only source of native-res imagery, since this repo is
the only one that can fetch pixels.

It runs on the lab file server (`makelab2`), not the cluster, for the quota reasons in
[Compute on the cluster, storage on the lab server](#compute-on-the-cluster-storage-on-the-lab-server).
The per-city driver scripts live **only on that host**, not in this repo. They are three
lines around one command:

```bash
cd <lab-server>/sidewalk-auto-labeler
.venv/bin/python scripts/export_benchmark.py "runs/<city>/results.jsonl" \
    --out "runs/<city>/panos" >> "runs/<city>/fetch.log" 2>&1
```

Run it under `tmux` — a city takes hours and hundreds of GB. It is **resumable** (panos
already on disk are skipped) and **self-verifying**: it writes `index.csv` and
`decayed.txt` beside `panos/` and reconciles them 1:1 against `results.jsonl`, so
"finished" means "provably complete", and any decayed pano is named explicitly.

Archive sizes to plan for — every city archived so far, measured on disk: Richmond 23 GB,
Budapest 30 GB, Morgantown 39 GB, Annapolis 143 GB, São Paulo 369 GB, Paterson 495 GB,
Gainesville 626 GB, Clovis 847 GB, Bend 1.2 TB. Size tracks pano count × native
resolution, not area: GSV cities land around 14–18 MB/pano (most GSV panos are natively
16384×8192), Mapillary anywhere from 2.5 MB/pano (Richmond) to 11.6 MB (Clovis, GoPro
Fusion). Multiply before you start, not after.

---

## 6. Downstream: GT, fusion, submission

**Benchmark bundle for RampNet** — a spatially de-clustered sample rather than the whole
city, for human GT review:

```bash
python scripts/export_benchmark.py runs/<city>/results.jsonl \
    --bundle ../RampNet/benchmark/<city> --sample 100 --empty-sample 25
```

Scoring and GT tooling live in RampNet (`rampnet.validation`, `scripts/gt_gallery.py`) —
see [`docs/adding_a_benchmark_city.md`](https://github.com/ProjectSidewalk/RampNet/blob/main/docs/adding_a_benchmark_city.md)
there. Use `--records-only` when the pixels will be copied from an existing full-city
archive instead of re-fetched.

**Multi-view fusion** (optional today — the stage-4 promotion path is not wired into
submission yet):

```bash
python scripts/fuse_sites.py runs/<city>          # → sites.jsonl
python scripts/eval_sites.py <city>               # → runs/<city>/fusion_eval/report.md
python scripts/site_explorer.py <city>            # visual review
```

**Submit.** Two prerequisites, both external to this repo: a Project Sidewalk instance for
the city must already exist (see the README's "Prerequisites" and
[`bend-onboarding.md`](bend-onboarding.md)), and you need **that instance's**
`INTERNAL_API_KEY` from its maintainers. The ingest endpoint answers `401` without it, and
the key is per-instance — one city's key will not authenticate to another's. Put it in
`PS_INTERNAL_API_KEY`, via a gitignored `.env` (copy [`.env.example`](../.env.example)) or
inline; never commit it.

Go out in stages. A capped run records what landed, so each command below picks up where
the last one stopped:

```bash
# 1. transform only — no network, no key needed
python send_to_ps.py runs/<city>/results.jsonl --dry-run

# 2. a handful, against the city's *test* instance if it has one
python send_to_ps.py runs/<city>/results.jsonl --limit 3 \
    --endpoint https://<test-server>/ai/submitLabelsOnPano

# 3a. ONLY if step 2 went to a different server (a -test instance): move its sidecar
#     aside so production starts from line 1. The guard refuses step 3b otherwise.
#     Skip this when step 2 already went to production - moving a live campaign's
#     sidecar makes the guard refuse with "missing, truncated".
mv runs/<city>/results.jsonl.submitted runs/<city>/results.jsonl.submitted.staging

# 3b. the rest, for real
python send_to_ps.py runs/<city>/results.jsonl \
    --endpoint https://<server>/ai/submitLabelsOnPano
```

Between 2 and 3, actually *look* at the labels in the Project Sidewalk interface —
placement, pano rendering, street snapping. `--limit` exists so that a bad transform costs
you three labels instead of thousands.

> ⚠️ **The `.submitted` sidecar is endpoint-agnostic.** Progress is tracked in
> `<file>.submitted` by *line number* only — it does not record where those lines went, so
> left in place, a staging run at step 2 would make the production run at step 3 skip
> exactly those records, and they would never reach the live city. The git-tracked
> `<file>.submission.json` beside it records, per endpoint, what did go where, and
> `send_to_ps.py` **refuses** step 3 while the sidecar still holds the staging lines. Move
> the sidecar aside (as above) so production starts from line 1; the record keeps the
> staging count. Don't delete the sidecar of an endpoint that is still in progress — with
> the record saying more lines went there than the sidecar holds, the guard refuses that
> too, because a lost sidecar is how a city's labels get duplicated. The record also pins
> each endpoint's `--min-confidence`: a resume at a different threshold refuses, since one
> server should hold one threshold's labels. `--dry-run` reads and writes none of this, so
> step 1 is always safe. **A sidecar with no record beside it is unprotected** — a campaign
> begun before the record existed is attributed to whichever endpoint runs first, so know
> where its lines went and backfill the record (Laurens: 26 lines to `-test`) before that run.

> **Gap-filling an already-submitted run is fine.** `main.py --gap-fill-only` appends to
> `results.jsonl`; the lines already sent keep their numbers, so re-running `send_to_ps.py`
> sends only the new ones. It says so (`APPEND: … N new line(s) were appended`) and updates
> the record's hash and byte length. It also checks that the appended panos are *new* ones —
> a real gap-fill only fetches ids the run never processed, so a file that re-appends panos
> already submitted (a doubled file, or a re-run after the gitignored `already_processed.txt`
> was lost) is refused by `panorama_id`, not by byte count. A record written before the byte
> length existed refuses too; migrate it rather than override it:
>
> ```bash
> python send_to_ps.py runs/<city>/results.jsonl --prefix-digest <the record's total_lines>
> ```
>
> If the `sha256` it prints is the one in the record, the submitted region is intact: add the
> `total_bytes` it prints to the record and re-run normally. It prints a second pair when the
> lines after the Nth are blank — a record covers a whole file, so a file that ended with a
> blank line has it inside its digest; match whichever `sha256` the record holds.

On confidence: `results.jsonl` stores candidates down to the storage floor (0.10), not
beliefs. You do **not** need to do anything about that — `--min-confidence` already
defaults to `OPERATIONAL_CONFIDENCE` (0.30 since 2026-09-21, issue #20; 0.55 before), so
the commands above submit only operational detections. Records whose detections all fall
below it still submit, as "checked, nothing found". Lowering the flag is the dangerous
direction, not omitting it.

**A city that is already live at an older, higher threshold** does not get re-submitted:
the server refuses panos that already hold live AI labels of the type (409, since
SidewalkWebpage v11.19.0), and an older server would double its labels. The labels the new
threshold adds are a *band*. **Only a server older than v11.19.0 can take one**; on a current
server there is no supported way to add them, and `send_to_ps.py` refuses a band before its first
POST. The dry run works anywhere and says the real send would be refused. If you have confirmed
that the server is older, `--allow-band-old-server` sends the band, on top of the campaign the
record shows complete, and is recorded:

```bash
python send_to_ps.py runs/<city>/results.jsonl --endpoint <test>     --min-confidence 0.30 --max-confidence 0.55 --dry-run   # count what would ship
python send_to_ps.py runs/<city>/results.jsonl --endpoint <test> --min-confidence 0.30 --max-confidence 0.55 --allow-band-old-server
python send_to_ps.py runs/<city>/results.jsonl --endpoint <prod> --min-confidence 0.30 --max-confidence 0.55 --allow-band-old-server
```

Under the override the guard still allows a band only when the record shows that
endpoint complete at exactly `--max-confidence` on the unchanged file; progress lives in
`<file>.band-0.3-0.55.submitted` (move it aside between test and prod exactly like the
base sidecar), records with nothing in the band are marked done without a POST, and the
record gains a `bands` entry per endpoint.

### A city that predates the storage floor

This route ends in a band, so it too is only for a server older than v11.19.0 (above). Check that
before spending GPU time on it.

If the run's manifest has no `detection_storage_floor`, `results.jsonl` holds nothing below
0.55 and there is no band in it. **Do not point a band at that file** — it would POST
nothing, mark every line done, and then record the endpoint as holding 0.30, which it does
not. (The guard refuses this, by counting the band over the whole file first.)

Re-inference supplies the band, but it is not a drop-in: the panos are re-run through the
model, so the confidences are *new numbers* and one that sat just above 0.55 in the original
campaign can land just below it now — which a naive band would ship as a duplicate of a label
already live. Richmond has exactly one such detection (0.550011 → 0.549993). So:

```bash
python scripts/reinfer.py runs/<city>                                    # GPU; writes results.f01.jsonl
python scripts/reinfer.py runs/<city> --verify --band-floor 0.30         # no network, no GPU
python scripts/reinfer.py runs/<city> --verify --band-floor 0.30 --write-band-file
```

`--verify` compares every pano against `results.jsonl` at **the tier the submission record
says the server holds**, on the pixel key PS stores, and also requires width, height, lat,
lng and heading to be unchanged. `--write-band-file` writes `results.band.jsonl` — the new
record where the pano reproduced, the **old** record where it did not (so its band is empty
and it is never POSTed) — asserts that the file's labels at the server's tier are exactly the
live ones, and derives `results.band.jsonl.submission.json` from the old campaign. **Ship
from `results.band.jsonl`**, which the band's record guards accept without
`--ignore-submission-guard` (the real send still needs `--allow-band-old-server`):

```bash
python scripts/position_check.py runs/<city> --results runs/<city>/results.band.jsonl   # Mapillary only
python send_to_ps.py runs/<city>/results.band.jsonl --endpoint <prod> \
    --min-confidence 0.30 --max-confidence 0.55 --dry-run
```

The position gate applies to the new file in its own right, so a Mapillary city needs a check
against `results.band.jsonl` before the band will go. A band inherits the pano positions the
base campaign already shipped, so if that check flags sequences the base campaign also shipped
under, `--ignore-position-check` is the honest answer — repositioning is a separate decision
covering *all* of the city's labels, and it needs the live ones retired first
(SidewalkWebpage#5382). The tools enforce that (issue #62): `scripts/reposition.py` refuses an
output, and `send_to_ps.py` a file, with any pano at other coordinates than its live position
on the endpoint — the position the newest recorded campaign that sent it used — both
unless given `--reposition-live-city`. Note the check itself only gates *gross* drift (a
submitted field > 5 m from the street with the other field > 2 m closer per pano);
differences under ~2 m are reported as undecidable and are not a reason to reposition.

### A city whose boundary grew

When a live city's PS regions are extended, **run only the added area**, in a new run dir.
Don't re-run the whole new boundary. The old run dir refuses a new geometry anyway, and a
fresh run of the whole boundary re-thins the old area from a new coverage scan. Thinning
keeps the newest pano per 5 m cell, so any capture added since the first run replaces a pano
whose labels are already live. PS is insert-only, so those would be duplicates with no way to
retire them. The thinning grid is global (lat/lon cells, not anchored to the area), so the
added area's cells line up with the old run's.

```bash
# 1. Pull the current boundary from the server (prod and -test should agree; diff them)
curl -s 'https://<server>/v3/api/regions?utm_source=team' -o example_geojson/<city>_<yyyy-mm>.ps_regions.geojson
# 2. New minus old (drops the float slivers along the shared edges; warns if the boundary also shrank)
python scripts/area_difference.py example_geojson/<city>_<yyyy-mm>.ps_regions.geojson runs/<city>/area.geojson \
    --union-out example_geojson/<city>_<yyyy-mm>.geojson \
    --out example_geojson/<city>_expansion_<yyyy-mm>.geojson
# 3. Scope, run, then the usual position check / dry run / test-then-prod send
python main.py example_geojson/<city>_expansion_<yyyy-mm>.geojson --name <city>_expansion --source <src> --scan-only
python main.py example_geojson/<city>_expansion_<yyyy-mm>.geojson --name <city>_expansion --source <src> --reuse-scan
```

Before sending, check that no `panorama_id` in the new `results.jsonl` is in the old run's
submitted file. They are disjoint by construction (the old run kept only panos inside the old
area), but a check costs nothing. Use the same model revision as the live campaign; the
manifest records it.

**Juneau, 2026-11-07 (the first expansion).** Prod and -test regions were identical:
4 regions, 6.554 km², containing the old 4.808 km² run area, plus 1.746 km² to the south.

| Item | Value |
| :--- | :--- |
| Regions pull | `example_geojson/juneau_2026-11.ps_regions.geojson`, `https://sidewalk-juneau.cs.washington.edu/v3/api/regions` at 2026-11-07T14:20:00Z, sha256 `2f316b01…`. Its label/distance counts are a snapshot; only the geometry is used |
| Old area | `runs/juneau/area.geojson`, sha256 `856b6f08…` |
| Full new boundary | `example_geojson/juneau_2026-11.geojson`, sha256 `cd7f1024…` |
| Added area | `example_geojson/juneau_expansion_2026-11.geojson`, sha256 `ad5ea7ef…` = `runs/juneau_expansion/area.geojson` (area hash `8252b6dc…`); 19 slivers dropped |
| Run | `runs/juneau_expansion/`, Mapillary, code at `97764da`, `rampnet-model@606a11956743`, local RTX 3070, 334 panos (383 before 5 m thinning), 0 failed, 424.7 s |
| Overlap with the live run | 0 of 334 `panorama_id`s are in `runs/juneau/results.check.jsonl` (4,999) |
| Position check | 4 sequences, 0 flagged (3 undecidable within 2 m), so sent from `results.jsonl` (sha256 `92e8d532…`) |
| Submitted | 334 lines, 109 labels at 0.30, -test 2026-11-07T14:32:53Z then prod 14:36:24Z (`runs/juneau_expansion/results.jsonl.submission.json`) |
| Run files | `runs/juneau_expansion/` and `runs/juneau/` on the lab file server (`results*.jsonl`, sidecars, scan, logs) |
| Pixels | Not re-fetched: the PS pano store already holds them at native resolution (`sidewalk_panos/Panoramas/juneau-ak/<id[:2]>/<id>.jpg` on the lab file server, written by the sidewalk-panorama-tools scraper). On 2026-11-07 it held all 4,999 downtown panos, with width/height equal to `results.jsonl`; the 334 expansion panos arrive with its next nightly scrape |

`scripts/area_difference.py` with the arguments in its docstring reproduces both
`example_geojson` outputs byte for byte. `results.jsonl` is gitignored like every run's; the
copy of record is on the lab file server.

For a city that is already live on PS, check the PS pano store before running step 5's
archive: the scraper fetches every pano the server knows about, AI-submitted ones included.

---

## Gotchas, collected

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Job dies in ~49 s on the cluster with a `pyexiv2` import error | The cluster is Rocky 8 (glibc 2.28); published `pyexiv2` wheels bundle a libexiv2 needing glibc ≥ 2.29 | Already fixed on the default branch (`sources/gsv.py` installs a stub). Any city branch cut before that fix must merge or cherry-pick it |
| Startup hangs > 11 min at 590 MB RSS | Unauthenticated HuggingFace Hub update check | `export HF_HUB_OFFLINE=1` |
| Run aborts complaining about the geometry or source | Run directory is bound to one geometry hash + source + storage floor; the checkout is on the wrong branch | Check out the right branch; use the branch guard |
| Fresh cluster setup is on `mapillary-source` | `hyak_sal_setup.sh` hardcodes that checkout | Check out the branch you want after setup |
| "Metadata unavailable" errors pile up mid-run | Google is soft-throttling the host IP | Lower `--processing-concurrency` to 10–20; the run is resumable and failures retry |
| Job fails writing output, or the whole lab's jobs start failing | Shared scratch quota (1 TB / 1M files) is near its ceiling | Archive to the lab file server and clean up; never archive imagery on the cluster |
| Files vanish between cluster sessions | `/tmp` is node-local and login nodes are load-balanced | Stage to shared group scratch, never `/tmp` |
| GPU util ~100% but power well under cap on the lab box | Time-slicing with `sidewalk-ai-api` | Nothing to do; let it run |
| Mapillary run exits immediately on the cluster | Slurm doesn't inherit your login shell, so `MAPILLARY_ACCESS_TOKEN` is unset | Export it in the sbatch, or put `.env` in the checkout and let `main.py` load it (sourcing it in bash breaks on the `|` in the token) |
| `send_to_ps.py` returns `401` | No API key sent | Set `PS_INTERNAL_API_KEY` to *that instance's* `INTERNAL_API_KEY`; keys are per-instance |
| `send_to_ps.py` refuses to run before sending | A key is set and the remote `--endpoint` is `http://` | Use `https://`; the guard exists so a mistyped URL can't leak the key |
| `send_to_ps.py` refuses: the sidecar holds more lines than the record says "went to" this endpoint | The `.submitted` sidecar is endpoint-agnostic: either an earlier staging run claimed those lines, or a run against this server was killed before it wrote the record | Staging's lines: move `<file>.submitted` aside (e.g. `.submitted.staging`) so production starts from line 1. This server's lines: **leave it where it is** (moving it sends them again) and pass `--ignore-submission-guard` on one run, which sends only the rest and credits the lines in the record |
| `send_to_ps.py` stops or refuses: a line "may or may not be live" | A run was killed during that line's POST, or no attempt got a clear answer (a server restart, a timeout), or the retry after one got a 409 that does not match the line | Look for the labels the message names on the server, change `12?` in the sidecar to `12` if they are there or delete it if not, and re-run |
| `send_to_ps.py` refuses: record says N lines already submitted, sidecar accounts for fewer | The sidecar was lost or truncated, or the run moved to a machine that never had it; resuming would re-POST live records | Restore the sidecar from a backup. `--ignore-submission-guard` only for a case checked by hand |
| `send_to_ps.py` refuses: `<file>.submission.json` is not readable | A merge conflict or truncated write in the git-tracked record | Repair it (`git show HEAD:<path>` recovers the committed copy) rather than override — the record is the memory of what is live |
| `send_to_ps.py` refuses: the file "has changed" after a gap-fill | The record predates the append check, so it has no `total_bytes` to prove the appended-to prefix with | `--prefix-digest <total_lines>`; if the sha256 matches the record, add the printed `total_bytes` to it and re-run under the normal guard (not `--ignore-submission-guard`, which also silences the sidecar and endpoint checks) |
| `send_to_ps.py` refuses: "the bytes are new but the panos are not" | The appended lines carry pano ids already submitted — a doubled file, or `main.py` re-processing the whole area after `already_processed.txt` was lost | Don't override: PS is insert-only, so those labels would be duplicated with no way to retire them. Rebuild the run's append (keep the submitted prefix, drop the repeated ids) or start a new campaign |
