# Frame-timing diagnostics

Off-tree tooling used to find the wp-commit-timing stutter (Nov 2026). Not part of the release build.

- `frame-timing.patch` adds `debug { log-frame-timing }` (per-frame CSV in
  `$XDG_RUNTIME_DIR/niri-frame-timing.csv`: render start, CPU/queue time, GPU fence completion,
  actual presentation) and `debug { disable-blur-halo }`.
- `frame-timing-report.py [csv] [--last SECONDS]` summarizes that CSV per output and frame kind.

```sh
git apply packaging/diagnostics/frame-timing.patch   # then build, enable log-frame-timing
python3 packaging/diagnostics/frame-timing-report.py --last 30
git apply -R packaging/diagnostics/frame-timing.patch
```
