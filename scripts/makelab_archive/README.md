# makelab2 native-res archive drivers (verbatim copies)

These are the shell drivers that built the native-resolution pano archives on makelab2 under
`/projects/makeabilitylab/sidewalk-auto-labeler/runs/<city>/`. Until 2026-11-22 they lived
only on the lab share, beside the archive, so an archive could not be re-run exactly from
this repo. They are copied here **byte for byte**. `SHA256SUMS` holds the hashes read on the
host, and `.gitattributes` marks the files `-text` so a CRLF checkout cannot rewrite them.

Each driver is a thin wrapper around one command,
`scripts/export_benchmark.py runs/<city>/results.jsonl --out runs/<city>/panos`, appended to
`runs/<city>/fetch.log`. `export_benchmark.py` does the work: resumable (panos already
present are skipped), verifying (writes `index.csv` + `decayed.txt` and reconciles records
1:1), and non-zero unless the archive matches the records. The commands to run it by hand are
in [docs/commands.md](../../docs/commands.md) ("Ground truth lives in RampNet; benchmark
bundles and native-res archives").

**Where the exit code ends up.** It differs by driver, and the scripts are kept as they ran:

- Every driver writes `export_benchmark.py`'s exit code into the city's `fetch.log`
  (`=== END <city> rc=N` for the first eight, `end rc=N` for the Panoramax two).
- The single-city drivers and `archive_laurens.sh` also write a `runs/<city>_archive.done`
  marker holding `rc=N`. `archive_both.sh` writes one `runs/archive_all.done` with only
  `ALL_DONE <date>` and no exit code, so for Morgantown and Budapest the code is only in
  `fetch.log`.
- Only `bayonne_archive.sh` and `lyon_archive.sh` end with `exit $rc`. The first eight
  exit 0 whatever `export_benchmark.py` returned (each exits 1 only if its `cd` fails), so
  read the marker or `fetch.log`, never the driver's own status.
- The Panoramax two write the `.done` marker before the final `end rc=` line of `fetch.log`
  (the first eight do the reverse). If you clone one as a template, write the marker last, so
  that anything waiting on it sees a complete log, and point `PY` / `SCRIPT` at a checkout of
  current main, not `632e819` (main paces Panoramax requests; see "Re-running an archive"
  below).

**Don't run these from a checkout.** They `cd` to the absolute share path, and each calls a
specific interpreter. The first eight use `.venv/bin/python scripts/export_benchmark.py`
relative to the share copy of the repo. That copy's files now carry mtimes up to 2026-08-31,
so the archives before that date (all but Laurens) may have run an earlier state of it.
The Panoramax two use the makelab Python 3.12 checkout (the `PY` and `SCRIPT` lines name it).

**Re-running an archive.** The table's last column is the record of what ran. Only the
Panoramax two have a commit (`632e819`); for the first eight, use current main. For
Panoramax, always use current main, not `632e819`: that commit predates the request pacing
of [PR #173](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/pull/173), which the
Panoramax maintainers asked for
([#161](https://github.com/ProjectSidewalk/sidewalk-auto-labeler/issues/161)). The same
`export_benchmark.py` command runs unchanged on main.

| Driver | Cities | Host mtime (UTC) | Code it ran |
|---|---|---|---|
| `archive_both.sh` | morgantown, budapest_district5 | 2026-07-25 04:37 | share copy (state not recorded) |
| `archive_annapolis.sh` | annapolis | 2026-07-28 01:52 | share copy (state not recorded) |
| `archive_richmond.sh` | richmond | 2026-07-28 22:32 | share copy (state not recorded) |
| `archive_bend.sh` | bend | 2026-07-29 00:01 | share copy (state not recorded) |
| `archive_paterson.sh` | paterson | 2026-07-29 20:51 | share copy (state not recorded) |
| `archive_gainesville.sh` | gainesville | 2026-07-30 02:53 | share copy (state not recorded) |
| `archive_sao_paulo.sh` | sao_paulo | 2026-08-01 13:49 | share copy (state not recorded) |
| `archive_laurens.sh` | laurens, laurens_gsv | 2026-08-31 20:02 | share copy (state not recorded) |
| `bayonne_archive.sh` | bayonne (10 m pass 2026-10-01, 5 m pass 2026-10-07) | 2026-10-01 05:50 | py312 checkout at `632e819` |
| `lyon_archive.sh` | lyon (2026-10-08 to 10-09) | 2026-10-08 00:18 | py312 checkout at `632e819` |

**The Panoramax two ran `632e819`.** The py312 checkout's reflog shows a clone at `660ccd5`
on 2026-09-28 and one fast-forward to `632e819` on 2026-09-30, and no move after that. On
2026-11-22 its working tree differed from `632e819` only in two run manifests
(`runs/bayonne/manifest.json`, `runs/vancouver/manifest.json`), and `scripts/export_benchmark.py`
was unmodified. For the first eight, the state of the share copy each one ran is not recorded
as a commit; each city's archive `manifest.json` / `fetch.log` is the record of what it did.

Read from the lab share on 2026-11-22; each file was read in full before it was committed.
