"""Add ``card.npz`` (``gwsl.posterior``) to the runs of a dataset on Hugging Face that were published before it existed,
so that their cards can be remade without downloading ``samples.npz``.

Every run with ``exact.npz`` and no ``card.npz`` is done, a batch of runs at a time: their ``samples.npz`` and
``exact.npz`` are downloaded into a temporary folder, ``card.npz`` is written, and the batch is committed (on top of the
revision that was read, so a concurrent publish makes the commit fail rather than be overwritten). The downloads are
deleted after each batch, so the disk holds one batch at a time (about 22 MB a run for IMRPhenomXPHM).

    python scripts/backfill_card_data.py speed-limits/catalogue              # what would be done
    python scripts/backfill_card_data.py speed-limits/catalogue --upload     # do it
"""
import argparse
import tempfile
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download

from gwsl.posterior import CARD_DATA, write


def todo(api, repo_id, revision):
    """The folders of the runs with ``exact.npz`` and without ``card.npz``, and the size of their ``samples.npz``."""
    files = {f.path: f.size for f in api.list_repo_tree(repo_id, repo_type="dataset", revision=revision,
                                                         recursive=True) if hasattr(f, "size")}
    runs = sorted({p.rsplit("/", 1)[0] for p in files if p.endswith("/exact.npz")})
    runs = [r for r in runs if f"{r}/{CARD_DATA}" not in files and f"{r}/samples.npz" in files]
    return runs, sum(files[f"{r}/samples.npz"] for r in runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("repo_id")
    parser.add_argument("--batch", type=int, default=200, help="runs a commit (default 200, about 4.5 GB to download)")
    parser.add_argument("--upload", action="store_true", help="write and commit card.npz (default: only list)")
    args = parser.parse_args()
    api = HfApi()
    head = api.repo_info(args.repo_id, repo_type="dataset").sha
    runs, size = todo(api, args.repo_id, head)
    print(f"{len(runs)} runs without {CARD_DATA}; their samples.npz come to {size / 1e9:.1f} GB")
    if not args.upload:
        return
    for start in range(0, len(runs), args.batch):
        batch = runs[start:start + args.batch]
        with tempfile.TemporaryDirectory() as tmp:
            snapshot_download(args.repo_id, repo_type="dataset", revision=head, local_dir=tmp,
                              allow_patterns=[f"{r}/{name}" for r in batch for name in ("samples.npz", "exact.npz")])
            operations = []
            for r in batch:
                path = write(Path(tmp) / r)
                if path is not None:
                    operations.append(CommitOperationAdd(f"{r}/{CARD_DATA}", str(path)))
            commit = api.create_commit(args.repo_id, operations, repo_type="dataset", parent_commit=head,
                                       commit_message=f"Add {CARD_DATA} to {len(operations)} runs")
            head = commit.oid
        print(f"{start + len(batch)} of {len(runs)} runs: {commit.commit_url}", flush=True)


if __name__ == "__main__":
    main()
