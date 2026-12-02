# Latest automated test campaign

> This file is overwritten by the next recorded campaign. Git history is the durable record.

- Result: **FAIL**
- Run: `20260819-092652`
- Commit: `aa22898`
- Working tree: dirty
- Mode: `PhysicalCaptureSoak`
- Machine: `DESKTOP-C1MN5KD`
- Finished: 2026-08-19 17:28:17 +08:00
- Raw artifacts: `artifacts/test-reports/20260819-092652-aa22898/` (local, ignored by Git)

## Results

| Layer | Check | Result | Theory / acceptance | Experimental value / evidence | Seconds |
|---|---|---:|---|---|---:|
| Build | Release x64 solution build | **PASS** | Release\|x64 build; 0 compiler errors; 0 warnings. | exit code 0 | 3.1 |
| Physical capture soak | Physical repeated capture soak | **FAIL** | High 10 seconds / Low 4 seconds for the configured duration; every High produces one request, gate, aligned first set, complete waterfall first band, image-before-curve result, clean gate close, archive, and remote enqueue; storage and light remain green; UI and resource guards pass; clean shutdown. | cycles=2059/2057; flowCountGuards=7/6; checker=35 PASS/7 FAIL; resources samples=959 privateMB=13042.3->17446.8 max=23238.1 handles=1478->1825 max=1825 gdi=135->136 user=282->288 threads=148->154 ratesPerHour=private:555.3MB medianPrivate:-30432MB postExpansionPrivate:0MB postExpansionSeconds=0 largestPrivateStepMB=9528.9 cyclic=True troughDeltaMB=828.6 troughRateMBPerHour=208.9 handles:43.7 observer=external; resource guard failed privateDeltaMB=4404.5 handleDelta=347 gdiDelta=1 userDelta=6 threadDelta=6 notResponding=0 privateRateMBPerHour=555.3 medianPrivateRateMBPerHour=-30432 postExpansionRateMBPerHour=0 postExpansionSeconds=0 cycleTroughDeltaMB=828.6 cycleTroughRateMBPerHour=208.9 handleRatePerHour=43.7 | 28881.93 |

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
