# Model code (`vllm/models/`)

Layout, routing and specialized directories: [README.md](README.md).

- When code picks a class, kernel or path by GPU arch (in `supports()`,
  `SUPPORTS`, or a general model's selector), check every declared feature on
  each branch. A feature a branch doesn't handle is refused there (decline in
  `supports`/`SUPPORTS`, or raise at construction naming the arch and the
  feature), never silently skipped. Name the exact arches a path supports
  (`sm90`, not "Hopper or newer").
