# Reproducibility Protocol

Formal performance claims require all of the following:

1. The source checkout is a clean Git commit, not a dirty working tree.
2. `scripts/cluster_validate.sh` writes results outside the source checkout.
3. `scripts/build.py` records CUDA arch, compiler, configure/build commands, and
   solver binary hashes.
4. `scripts/run_all.py` embeds that build provenance and the source fingerprint
   in every manifest.
5. `scripts/verify_run.py` is invoked with `--require-clean-git`,
   `--require-build-provenance`, and `--require-external-run-root`.
6. Every reported timing is labeled as export, MOSEK reference, solver-process,
   or complete problem wall time.  These quantities are not interchangeable.
7. A downside benchmark is marked binding only if removing group (5), solving
   the relaxed QP, and checking the original rows produces at least one
   violated row beyond tolerance.

The standard cluster entry point is:

```bash
bash scripts/cluster_validate.sh "$PWD" 0
```

It first runs `scripts/cluster_preflight.py` so missing CUDA, MOSEK, cmake,
pytest, pyflakes, Git, or an incorrectly placed run root fails before any long
experiment starts.

`FORMAL=0` is available only for non-reportable debugging of a dirty checkout.
Formal evidence must use the default `FORMAL=1`.

The default run root is `$HOME/runs/dyan`.  Results can be copied into the
repository only after verification and after deciding whether result snapshots
are part of the public release.  A verified external run can be imported with:

```bash
python scripts/import_formal_run.py "$HOME/runs/dyan/<run_id>"
```

The importer refuses to overwrite an existing destination and verifies both
the source and copied snapshots.
