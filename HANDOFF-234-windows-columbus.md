# Handoff for a Claude session on the Windows desktop (JONFHOME): Columbus inputs for PR 234

Written 2026-12-21 by the Mac session working on sidewalk-auto-labeler issue 246 and PR 234
(https://github.com/ProjectSidewalk/sidewalk-auto-labeler/pull/234). Jon booted the desktop for this.

## Goal (small, about 15 minutes)

PR 234 (the NoSidewalk per-side readout evaluation) must be re-run on Columbus. The Columbus inputs it reads
are **gitignored caches that exist only on this machine**. Package them, verify them, and put them on klone so
the Mac session can re-run the evaluation. **Do not re-run the evaluation here and do not change any code.** The
tie-rule fix that the re-run needs is being made on the Mac.

## The two inputs (paths from the script, `scripts/nosidewalk_side_intervals_eval.py` lines 111 and 492)

Both are inside the worktree `D:\Git\labeler-wt\ns220` (branch `220-nosidewalk-phase0`):

1. `docs\nosidewalk-phase0\census_cache\ps\columbus-oh\streets.geojson.gz`
   - Its sha256 must be `3e2bd1997e3005c1db806ac3149976c8ab13d3d33fd695752736f03f3abf875b`.
2. `docs\nosidewalk-phase0\columbus\cache\inventory\`: the whole directory, including `fetch_meta.json`.
   - Every page's sha256 must match the one `fetch_meta.json` records. The eval refuses otherwise.

If the worktree or either path is missing, search `D:\Git` for `streets.geojson.gz` under a `columbus-oh` folder
and for a `fetch_meta.json` under `columbus\cache\inventory`. Report what you find; don't substitute a re-fetched
copy, because the sha256 pins the exact file.

## Steps

1. Read `claude-remote-hosts.md` in the dotfiles (your guard requires it before the first ssh call).
2. Check both inputs: recompute the streets sha256, and every inventory page's sha256 against `fetch_meta.json`.
   Record the file count and total bytes.
3. Make one tar, `ns220_columbus_inputs_2026-12-21.tar`, with paths relative to the worktree root (so it unpacks as
   `docs/nosidewalk-phase0/...`). Add a `MANIFEST.txt` listing every file with its sha256 and size, plus the git
   commit of the worktree (`git -C D:\Git\labeler-wt\ns220 rev-parse HEAD`) and whether it is clean.
4. Upload to klone at `/gscratch/makelab/jonf/archives/` with `D:\Git\dotfiles\wsl-ssh.ps1 klone ...` (the tar,
   its `.sha256` and `MANIFEST.txt`).
   - If klone's ssh master is dead, ask Jon to run `klone open`. Claude cannot answer Duo; do not retry.
   - After the upload, run `sha256sum` on klone and compare.
5. Message the Mac session (it is "Labeler whole-face-246 handoff: dc_houston" in `ListAgents`) with:
   - the klone path;
   - the sha256s;
   - the file count and bytes;
   - the worktree commit and whether it is clean;
   - anything that did not match.

   If `ListAgents` does not show it, tell Jon.

## Do not

- Delete or move anything under `D:\Git\labeler-wt`. Deleting a tree deletes through NTFS junctions (see the
  dotfiles CLAUDE.md); nothing here needs a delete.
- Write to makelab1/makelab2 (each write needs Jon's OK); klone's `/gscratch/makelab` is the destination.
- Run streetscape-tracker collectors, or touch any `.env` or secret.
- Push, commit or open PRs.

## While the desktop is up (Jon's call, not this agent's unless he asks)

These items are Windows-only too (Mac memory `windows-desktop-offline`):
- RampNet commit `d42f9d7c` on `crosswalk-s8`, never pushed.
- `D:\Git\pano-dinov3`, which has no git remote (a klone copy exists).
- `D:\Git\sal-scratch-keep`.
- Untracked `reports/`, `research_notes/` and `runs/desmoines_crosswalk/` in the Windows checkout.
- `PS_INTERNAL_API_KEY`, for klone's shared `.env` (needed by the Evansdale-test send). Jon handles this one
  himself, since it is a secret.
