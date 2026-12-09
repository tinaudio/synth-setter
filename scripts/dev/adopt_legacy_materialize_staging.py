"""Adopt finished data files from a pre-resume materialize staging directory.

usage: adopt_legacy_materialize_staging.py <source-split-uri> <legacy-staging-dir> \
<new-staging-dir> <column>...

Before materialization became resumable, a split was streamed by one ordered scan
into ``.<split>.lance.<uuid>.partial/data/*.lance`` and nothing was committed
until the scan ended. Each finished file there holds a contiguous run of source
rows starting at row zero. This hardlinks the finished files (never an in-flight
``.tmp*``) into ``.<split>.lance.partial``, commits them as fragments in write
order, and writes the request sidecar the resumable code checks, so the next
``materialize_splits`` call continues after the adopted rows.

Stop the legacy writer first; delete its staging directory only after the
resumed run has logged ``lance_materialize.resume``. The request is assumed to be
unpinned with no row limit.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import lance
from lance.fragment import LanceFragment

from synth_setter.pipeline import r2_io
from synth_setter.pipeline.data.lance_materialize import (
    LANCE_DATA_STORAGE_VERSION,
    MaterializeManifest,
    _open_source,
    _transaction_uuid,
    request_hash,
    sidecar_path,
)


def adopt(source_uri: str, legacy: Path, staging: Path, columns: tuple[str, ...]) -> int:
    """Commit the legacy directory's finished data files as resumable staging.

    :param source_uri: Source split URI exactly as ``materialize_splits`` builds it.
    :param legacy: Legacy ``.<split>.lance.<uuid>.partial`` directory.
    :param staging: New ``.<split>.lance.partial`` directory; must not exist.
    :param columns: Projected columns of the interrupted request, in order.
    :returns: Number of adopted rows.
    :raises FileExistsError: ``staging`` already exists.
    :raises FileNotFoundError: ``legacy`` holds no finished data file.
    """
    if staging.exists():
        raise FileExistsError(staging)
    finished = sorted(
        (path for path in (legacy / "data").iterdir() if path.suffix == ".lance"),
        key=lambda path: path.stat().st_mtime_ns,
    )
    if not finished:
        raise FileNotFoundError(f"no finished data file under {legacy}")
    source = _open_source(source_uri)
    version = source.version
    manifest = MaterializeManifest(
        source_uri=source_uri,
        txid=None,
        resolved_version=version,
        resolved_txid=_transaction_uuid(source, version),
        columns=columns,
        limit=None,
        request_hash=request_hash(source_uri, None, version, columns, None),
    )
    schema = source.scanner(columns=list(columns), limit=0).projected_schema
    (staging / "data").mkdir(parents=True)
    sidecar_path(staging).write_text(manifest.model_dump_json(), encoding="utf-8")
    staged = lance.write_dataset(
        iter(()),
        str(staging),
        schema=schema,
        mode="create",
        transaction_properties={"cloned_from_version": str(version)},
        data_storage_version=LANCE_DATA_STORAGE_VERSION,
    )
    fragments = []
    for fragment_id, path in enumerate(finished):
        os.link(path, staging / "data" / path.name)
        fragments.append(LanceFragment.create_from_file(path.name, staged, fragment_id))
    staged = lance.LanceDataset.commit(
        str(staging), lance.LanceOperation.Append(fragments), read_version=staged.version
    )
    staged.validate()
    return staged.count_rows()


if __name__ == "__main__":
    r2_io.ensure_r2_env_loaded()
    adopted_rows = adopt(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), tuple(sys.argv[4:]))
    sys.stdout.write(f"ADOPTED rows={adopted_rows}\n")
