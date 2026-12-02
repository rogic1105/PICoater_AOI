# Latest automated test campaign

> This file is overwritten by the next recorded campaign. Git history is the durable record.

- Result: **PASS**
- Run: `20260820-110529`
- Commit: `aa22898`
- Working tree: dirty
- Mode: `PhysicalCaptureSoak`
- Machine: `DESKTOP-C1MN5KD`
- Finished: 2026-08-20 11:26:05 +08:00
- Raw artifacts: `artifacts/test-reports/20260820-110529-aa22898/` (local, ignored by Git)

## Results

| Layer | Check | Result | Theory / acceptance | Experimental value / evidence | Seconds |
|---|---|---:|---|---|---:|
| Physical capture soak | Physical repeated capture soak | **PASS** | High 10 seconds / Low 4 seconds for the configured duration; every High produces one request, gate, aligned first set, complete waterfall first band, image-before-curve result, clean gate close, archive, and remote enqueue; storage and light remain green; UI and resource guards pass; clean shutdown. | cycles=85/85; flowCountGuards=7/6; checker=40 PASS/0 FAIL; resources samples=41 privateMB=8417.3->14383.6 max=16923.5 handles=1479->1486 max=1502 gdi=135->135 user=283->275 threads=148->144 ratesPerHour=private:23008.8MB medianPrivate:82632.6MB postExpansionPrivate:0MB postExpansionSeconds=0 largestPrivateStepMB=5887.6 cyclic=True troughDeltaMB=-827.4 troughRateMBPerHour=-6381.7 handles:27 observer=external | 1235.79 |

## Improvement record

- Inspect the tested commit and worktree diff for product changes; the campaign runner does not infer them.
- The commit STAR body records the exact implementation change and verified result.

## Not covered by this campaign

- Seven-camera full-load acquisition remains untested; this run covered only the connected cameras.
- Background capture and preview are covered by the separate PhysicalCamera scenario, not this run.
- Physical IO and light disconnect/reconnect timing.
- Storage-PC SMB interruption, remote backlog transfer, and real-disk/UI low-space status and recovery.
- Shift/24-hour product soak with the IO simulator, cameras, storage transfer, and operator interactions.

These cases remain **NOT COVERED**, not PASS. Run their dedicated DVT or soak campaign before release.
