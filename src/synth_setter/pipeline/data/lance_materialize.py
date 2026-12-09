"""Rematerialize a Lance column/row subset to local disk.

Streams a projected scan of one source snapshot into a fresh local Lance
dataset, so hydration transfers only the columns and rows a training run
reads instead of the whole dataset directory. A manifest inside the
materialized directory records the request and gates cache reuse: a request
may reuse an intact copy containing every requested column; all other drift
fails loudly.

The scan is committed to a staging dataset in bounded pieces, so an
interrupted request resumes after its last committed row; staging written
for any other request or source snapshot is discarded, never continued.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from itertools import groupby
from pathlib import Path

import lance
import pyarrow as pa
import structlog
from pydantic import BaseModel, ConfigDict, ValidationError
from tenacity import (
    RetryCallState,
    RetryError,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from synth_setter.pipeline import r2_io
from synth_setter.pipeline.constants import DATASET_COMPLETE_FILENAME
from synth_setter.pipeline.data.lance_shard import (
    LANCE_DATA_STORAGE_VERSION,
    LANCE_MAX_BYTES_PER_FILE,
)
from synth_setter.pipeline.file_uri import file_uri_to_path, is_file_uri

logger = structlog.get_logger(__name__)

_SIDECAR_FILENAME = "_materialize.json"
# Long enough that two live subsets under one root never collide, short enough
# to stay readable next to the prefix.
_DIRNAME_DIGEST_CHARS = 8
_DIRNAME_PREFIX_CHARS = 8
_MAX_LANCE_READ_ATTEMPTS = 3
_LANCE_READ_BACKOFF_INITIAL_SECONDS = 0.25
_LANCE_READ_BACKOFF_MAX_SECONDS = 2.0
_SAFE_MATERIALIZE_BATCH_SIZE = 512
_SAFE_MATERIALIZE_MAX_ROWS_PER_GROUP = 1024
_HIGH_MEMORY_MATERIALIZE_BATCH_SIZE = 8192
_HIGH_MEMORY_MATERIALIZE_IO_BUFFER_SIZE = 32 * 1024**3
_HIGH_MEMORY_MATERIALIZE_FRAGMENT_READAHEAD = 128
_HIGH_MEMORY_MATERIALIZE_BATCH_READAHEAD = 2
_HIGH_MEMORY_MATERIALIZE_MAX_ROWS_PER_GROUP = 4096
_HIGH_MEMORY_MATERIALIZE_MAX_BYTES_PER_FILE = 256 * 1024**3
# Arrow bytes staged per commit: bounds the work an interruption can lose.
_RESUME_COMMIT_BYTES = 8 * 1024**3
_RETRYABLE_LANCE_IO_MARKERS = (
    "408 request timeout",
    "429 too many requests",
    "500 internal server error",
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway timeout",
    "connection closed",
    "connection refused",
    "connection reset",
    "error sending request",
    "request timeout",
    "temporarily unavailable",
    "timed out",
)


def _is_retryable_lance_read_error(error: BaseException) -> bool:
    """Return whether a Lance read failed on transient object-store transport.

    :param error: Exception raised by ``lance.dataset`` or ``read_transaction``.
    :returns: Whether retrying the same idempotent metadata read is safe.
    """
    if isinstance(error, (ConnectionError, TimeoutError)):
        return True
    # pylance 7.0 exposes object-store failures as ValueError without structured status fields.
    message = str(error).casefold()
    return "lanceerror(io)" in message and any(
        marker in message for marker in _RETRYABLE_LANCE_IO_MARKERS
    )


def retry_lance_read[ReadResult](
    operation_name: str, read: Callable[[], ReadResult]
) -> ReadResult:
    """Run one idempotent Lance read under the bounded retry policy.

    :param operation_name: Secret-free operation label included in retry logs.
    :param read: Zero-argument Lance read operation.
    :returns: The successful read result.
    :raises RuntimeError: All transient attempts failed; third-party details are suppressed.
    """

    def log_failed_attempt(retry_state: RetryCallState) -> None:
        logger.warning(
            "lance_read_attempt_failed",
            operation=operation_name,
            attempt=retry_state.attempt_number,
            max_attempts=_MAX_LANCE_READ_ATTEMPTS,
        )

    retrying = Retrying(
        after=log_failed_attempt,
        retry=retry_if_exception(_is_retryable_lance_read_error),
        stop=stop_after_attempt(_MAX_LANCE_READ_ATTEMPTS),
        wait=wait_exponential(
            multiplier=_LANCE_READ_BACKOFF_INITIAL_SECONDS,
            max=_LANCE_READ_BACKOFF_MAX_SECONDS,
        ),
    )
    try:
        return retrying(read)
    except RetryError:
        raise RuntimeError(
            f"Lance {operation_name} failed after "
            f"{_MAX_LANCE_READ_ATTEMPTS} transient attempts"
        ) from None


class MaterializeManifest(BaseModel):
    """Sidecar record of one materialization request (trust boundary: read back from disk).

    .. attribute :: model_config

        Strict parsing configuration for the on-disk JSON.

    .. attribute :: source_uri

        Source dataset URI exactly as the caller passed it (``r2://`` or local path).

    .. attribute :: txid

        Transaction uuid pinning the source snapshot, or ``None`` for latest.

    .. attribute :: resolved_version

        Source dataset version selected at materialization time.

    .. attribute :: resolved_txid

        Transaction uuid identifying the selected source snapshot when recorded.

    .. attribute :: materialized_txid

        Transaction uuid identifying the local materialized dataset.

    .. attribute :: columns

        Projected column names, in scan order.

    .. attribute :: limit

        First-N row cap, or ``None`` for all rows.

    .. attribute :: request_hash

        :func:`request_hash` over the other five fields; gates cache reuse.
    """

    model_config = ConfigDict(strict=True, frozen=True)

    source_uri: str
    txid: str | None
    resolved_version: int
    resolved_txid: str | None = None
    materialized_txid: str | None = None
    columns: tuple[str, ...]
    limit: int | None
    request_hash: str


def _digest(payload: Mapping[str, object]) -> str:
    """Hash a request payload through one canonical JSON encoding.

    :param payload: JSON-encodable request fields.
    :returns: sha256 hex digest, stable across dict ordering.
    """
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def request_hash(
    source_uri: str,
    txid: str | None,
    resolved_version: int,
    columns: tuple[str, ...],
    limit: int | None,
) -> str:
    """Hash one materialization request for sidecar-gated cache reuse.

    :param source_uri: Source dataset URI as the caller passed it.
    :param txid: Transaction uuid pinning the source snapshot, or ``None`` for latest.
    :param resolved_version: Source version selected for materialization.
    :param columns: Projected column names, in scan order.
    :param limit: First-N row cap, or ``None`` for all rows.
    :returns: sha256 hex digest over the canonical JSON encoding of the fields.
    """
    return _digest(
        {
            "source_uri": source_uri,
            "txid": txid,
            "resolved_version": resolved_version,
            "columns": list(columns),
            "limit": limit,
        }
    )


def subset_dirname(
    prefix: str,
    source_root_uri: str,
    *,
    txids: Mapping[str, str] | None,
    projection: Mapping[str, Sequence[str]],
    row_limit: int | None,
) -> str:
    """Name the directory addressing one whole-root materialization request.

    Derived from configuration alone so every rank computes the same directory
    without a source read — ``prepare_data`` runs on one rank, ``setup`` on all.
    The resolved source version is deliberately excluded: drift within a
    directory is the sidecar manifest's job, not the path's.

    :param prefix: Readable leading token, truncated to keep the name short.
    :param source_root_uri: Hydration root as the caller passed it.
    :param txids: Per-split transaction pins, or ``None`` for latest snapshots.
    :param projection: Columns to materialize per split.
    :param row_limit: First-N row cap per split, or ``None`` for all rows.
    :returns: ``<prefix>-<digest>`` directory name.
    """
    digest = _digest(
        {
            "source_root_uri": source_root_uri,
            "txids": dict(txids) if txids is not None else None,
            "projection": {split: list(columns) for split, columns in projection.items()},
            "row_limit": row_limit,
        }
    )
    return f"{prefix[:_DIRNAME_PREFIX_CHARS]}-{digest[:_DIRNAME_DIGEST_CHARS]}"


def sidecar_path(dest_path: Path) -> Path:
    """Return the manifest path inside a materialized dataset directory.

    Keeping the identity record inside the staged directory makes publication
    atomic when the directory is renamed into place.

    :param dest_path: Materialized Lance dataset directory.
    :returns: Materialization manifest within ``dest_path``.
    """
    return dest_path / _SIDECAR_FILENAME


def resolve_txid_version(ds: lance.LanceDataset, txid: str) -> int:
    """Resolve a transaction uuid to the dataset version it committed.

    Linear scan over live versions — O(versions) with one small object read
    each; callers cache the result via the sidecar manifest.

    :param ds: Open Lance dataset to scan.
    :param txid: Transaction uuid to look up.
    :returns: The matching version number.
    :raises LookupError: No live version's transaction matches ``txid`` — the
        pin was cleaned up by ``cleanup_old_versions()`` or never existed.
    """
    versions = retry_lance_read("version_list", ds.versions)
    for entry in versions:
        version = entry["version"]
        transaction = retry_lance_read(
            "transaction_read", lambda: ds.read_transaction(version)
        )
        if transaction is not None and transaction.uuid == txid:
            return version
    raise LookupError(
        f"txid {txid!r} matches no live version of {ds.uri} — the pinned "
        "version was cleaned up or the txid never existed"
    )


def _open_source(source_uri: str) -> lance.LanceDataset:
    """Open a local, file-URI, or R2 Lance source.

    :param source_uri: Source dataset location.
    :returns: Open source dataset at its current version.
    """
    if r2_io.is_r2_uri(source_uri):
        open_uri, storage_options = r2_io.lance_target(source_uri)
    elif is_file_uri(source_uri):
        open_uri, storage_options = file_uri_to_path(source_uri).as_uri(), None
    else:
        open_uri, storage_options = source_uri, None
    return retry_lance_read(
        "source_open", lambda: lance.dataset(open_uri, storage_options=storage_options)
    )


def _transaction_uuid(ds: lance.LanceDataset, version: int) -> str:
    """Return the transaction uuid identifying a source version.

    :param ds: Open source dataset.
    :param version: Source version to identify.
    :returns: Transaction uuid for ``version``.
    :raises ValueError: The source version has no transaction record.
    """
    transaction = retry_lance_read(
        "transaction_read", lambda: ds.read_transaction(version)
    )
    if transaction is None:
        raise ValueError(f"source version {version} has no transaction record")
    return transaction.uuid


def _read_manifest(manifest_path: Path) -> MaterializeManifest:
    """Parse an existing sidecar manifest, failing loudly on any damage.

    :param manifest_path: Sidecar JSON path (must exist).
    :returns: The parsed manifest.
    :raises ValueError: The sidecar is unreadable or fails strict validation.
    """
    try:
        return MaterializeManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as exc:
        raise ValueError(f"unparsable materialize sidecar {manifest_path}: {exc}") from exc


def _manifest_matches_request(
    manifest: MaterializeManifest,
    *,
    source_uri: str,
    txid: str | None,
    resolved_version: int,
    columns: tuple[str, ...],
    limit: int | None,
    resolved_txid: str | None,
) -> bool:
    """Return whether a sidecar covers the request and selected source identity.

    The stored hash remains an exact integrity check over the manifest. Reuse
    compatibility is separate: a materialized projection may contain extra
    columns, but every other request field must match exactly.

    :param manifest: Parsed sidecar manifest.
    :param source_uri: Current request's source URI.
    :param txid: Current request's transaction uuid, or ``None``.
    :param resolved_version: Source version selected by the current request.
    :param columns: Current request's projected columns.
    :param limit: Current request's row cap.
    :param resolved_txid: Current source transaction for an unpinned request.
    :returns: Whether the manifest is internally sound and covers the request.
    """
    stored_hash = request_hash(
        manifest.source_uri,
        manifest.txid,
        manifest.resolved_version,
        manifest.columns,
        manifest.limit,
    )
    if manifest.txid is not None:
        source_identity_matches = manifest.resolved_txid in (None, manifest.txid)
    else:
        source_identity_matches = manifest.resolved_txid == resolved_txid
    return (
        manifest.request_hash == stored_hash
        and manifest.source_uri == source_uri
        and manifest.txid == txid
        and manifest.resolved_version == resolved_version
        and set(columns).issubset(manifest.columns)
        and manifest.limit == limit
        and source_identity_matches
    )


def _validate_materialized_destination(
    dest_path: Path, manifest: MaterializeManifest
) -> None:
    """Verify that a cache still names the Lance dataset originally published.

    :param dest_path: Existing local materialized dataset.
    :param manifest: Parsed cache sidecar.
    :raises ValueError: The sidecar lacks destination identity, the dataset was replaced, or Lance
        reports structural corruption.
    """
    if manifest.materialized_txid is None:
        raise ValueError(
            f"materialized dataset {dest_path} sidecar has no destination identity; "
            "delete the dataset and re-materialize"
        )
    try:
        destination = retry_lance_read(
            "destination_open", lambda: lance.dataset(str(dest_path))
        )
        transaction = retry_lance_read(
            "destination_transaction_read",
            lambda: destination.read_transaction(destination.version),
        )
        retry_lance_read("destination_validate", destination.validate)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"materialized dataset {dest_path} failed Lance validation; "
            "delete the dataset and re-materialize"
        ) from exc
    if transaction is None or transaction.uuid != manifest.materialized_txid:
        raise ValueError(
            f"materialized dataset {dest_path} identity differs from its sidecar; "
            "delete the dataset and re-materialize"
        )


def _reuse_or_raise(
    dest_path: Path,
    *,
    source_uri: str,
    txid: str | None,
    columns: tuple[str, ...],
    limit: int | None,
    resolved_version: int | None = None,
    resolved_txid: str | None = None,
) -> Path:
    """Validate an existing destination against the current request.

    Recomputes the hash from the current request. Pinned requests retain the
    stored resolved version; unpinned requests include the source's current
    version so an advanced source rejects the stale cache.

    :param dest_path: Existing materialized dataset directory.
    :param source_uri: Current request's source URI.
    :param txid: Current request's transaction uuid, or ``None`` for latest.
    :param columns: Current request's projected columns.
    :param limit: Current request's row cap.
    :param resolved_version: Current latest version for an unpinned request.
    :param resolved_txid: Current source transaction uuid for an unpinned request.
    :returns: ``dest_path`` on a cache hit.
    :raises ValueError: The sidecar or local Lance dataset is invalid, or the
        request diverges from the recorded source and destination identities.
    """
    manifest_path = sidecar_path(dest_path)
    if not manifest_path.is_file():
        raise ValueError(
            f"materialized dataset {dest_path} has no sidecar manifest "
            f"({manifest_path}); delete the dataset and re-materialize"
        )
    manifest = _read_manifest(manifest_path)
    requested_version = (
        manifest.resolved_version if resolved_version is None else resolved_version
    )
    if not _manifest_matches_request(
        manifest,
        source_uri=source_uri,
        txid=txid,
        resolved_version=requested_version,
        columns=columns,
        limit=limit,
        resolved_txid=resolved_txid,
    ):
        raise ValueError(
            f"materialize request hash mismatch for {dest_path}: sidecar was written "
            f"for source={manifest.source_uri!r} txid={manifest.txid!r} "
            f"columns={manifest.columns} limit={manifest.limit}; current request is "
            f"source={source_uri!r} txid={txid!r} columns={columns} limit={limit} — "
            "delete the dataset and re-materialize"
        )
    _validate_materialized_destination(dest_path, manifest)
    logger.info(
        "lance_materialize.cache_hit",
        dest_path=str(dest_path),
        txid=txid,
        resolved_version=manifest.resolved_version,
    )
    _evict_lance_data_cache(dest_path)
    return dest_path


def _evict_lance_data_cache(dataset_path: Path) -> None:
    """Release clean pages for a completed local Lance dataset.

    :param dataset_path: Published dataset whose data-file pages should be evicted.
    """
    advise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if advise is None or dontneed is None:
        return
    for data_path in (dataset_path / "data").rglob("*"):
        if not data_path.is_file():
            continue
        try:
            fd = os.open(data_path, os.O_RDWR)
        except OSError as error:
            logger.warning(
                "lance_materialize.cache_flush_open_failed",
                path=str(data_path),
                errno=error.errno,
            )
        else:
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        try:
            with data_path.open("rb", buffering=0) as stream:
                advise(stream.fileno(), 0, 0, dontneed)
        except OSError as error:
            logger.warning(
                "lance_materialize.cache_evict_failed",
                path=str(data_path),
                errno=error.errno,
            )


def _write_sidecar(dataset_path: Path, manifest: MaterializeManifest) -> None:
    """Atomically replace a dataset directory's sidecar manifest.

    A torn in-place write would leave committed staging unidentifiable.

    :param dataset_path: Staging or materialized dataset directory.
    :param manifest: Manifest to persist.
    """
    manifest_path = sidecar_path(dataset_path)
    pending_path = manifest_path.with_name(f"{manifest_path.name}.tmp")
    pending_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    pending_path.replace(manifest_path)


@contextmanager
def _destination_lock(dest_path: Path) -> Iterator[None]:
    """Hold the exclusive writer lock for one destination until the block exits.

    The staging directory is shared by every writer of ``dest_path``, so writers
    must not overlap; the kernel releases the lock when a writer is killed.

    :param dest_path: Destination dataset directory the lock guards.
    :yields None: Control, with the lock held for the duration of the block.
    """
    with (dest_path.parent / f".{dest_path.name}.lock").open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield


def _open_resumable_staging(
    staging_path: Path, manifest: MaterializeManifest
) -> lance.LanceDataset | None:
    """Open staging left by an interrupted run of this exact request, else reset it.

    :param staging_path: Staging dataset directory for the destination.
    :param manifest: Request and source identity of the current run.
    :returns: The staged dataset holding the first committed rows, or ``None``
        after resetting staging that is absent, uncommitted, or for another request.
    """
    try:
        staged_manifest = _read_manifest(sidecar_path(staging_path))
        same_request = staged_manifest.model_copy(update={"materialized_txid": None}) == manifest
        staged = lance.dataset(str(staging_path)) if same_request else None
    except ValueError:
        # Unparsable sidecar, or the first commit never landed.
        staged = None
    if staged is None:
        if staging_path.exists():
            logger.warning(
                "lance_materialize.staging_discarded", staging_path=str(staging_path)
            )
            shutil.rmtree(staging_path)
        staging_path.mkdir(parents=True)
        _write_sidecar(staging_path, manifest)
        return None
    # An interrupted commit leaves data files no version references; Lance's
    # own cleanup keeps files newer than the latest manifest.
    committed = {
        data_file.path
        for fragment in staged.get_fragments()
        for data_file in fragment.data_files()
    }
    # A zero-row stage has no data directory.
    for data_path in (staging_path / "data").glob("*"):
        if data_path.name not in committed:
            data_path.unlink()
    logger.info(
        "lance_materialize.resume",
        staging_path=str(staging_path),
        staged_rows=staged.count_rows(),
    )
    return staged


def _stage_snapshot(
    snapshot: lance.LanceDataset,
    *,
    staging_path: Path,
    manifest: MaterializeManifest,
    batch_size: int | None,
    high_memory_materialization: bool,
) -> lance.LanceDataset:
    """Append the request's not-yet-staged rows to the staging dataset.

    Each commit holds about ``_RESUME_COMMIT_BYTES`` of scanned rows, so an
    interruption loses at most the commit in flight.

    :param snapshot: Selected source dataset snapshot.
    :param staging_path: Staging dataset directory for the destination.
    :param manifest: Validated request and source identity.
    :param batch_size: Optional scan batch-size override in rows.
    :param high_memory_materialization: Whether to use high-memory Lance tuning.
    :returns: The staging dataset after its last commit.
    """
    if high_memory_materialization:
        default_batch_size = _HIGH_MEMORY_MATERIALIZE_BATCH_SIZE
        io_buffer_size = _HIGH_MEMORY_MATERIALIZE_IO_BUFFER_SIZE
        fragment_readahead = _HIGH_MEMORY_MATERIALIZE_FRAGMENT_READAHEAD
        batch_readahead = _HIGH_MEMORY_MATERIALIZE_BATCH_READAHEAD
        max_rows_per_group = _HIGH_MEMORY_MATERIALIZE_MAX_ROWS_PER_GROUP
        max_bytes_per_file = _HIGH_MEMORY_MATERIALIZE_MAX_BYTES_PER_FILE
    else:
        default_batch_size = _SAFE_MATERIALIZE_BATCH_SIZE
        io_buffer_size = None
        fragment_readahead = None
        batch_readahead = None
        max_rows_per_group = _SAFE_MATERIALIZE_MAX_ROWS_PER_GROUP
        max_bytes_per_file = LANCE_MAX_BYTES_PER_FILE
    staged = _open_resumable_staging(staging_path, manifest)
    staged_rows = 0 if staged is None else staged.count_rows()
    scanner = snapshot.scanner(
        columns=list(manifest.columns),
        offset=staged_rows or None,
        limit=None if manifest.limit is None else max(manifest.limit - staged_rows, 0),
        batch_size=default_batch_size if batch_size is None else batch_size,
        io_buffer_size=io_buffer_size,
        fragment_readahead=fragment_readahead,
        batch_readahead=batch_readahead,
    )
    transaction_properties = (
        {"cloned_from_txn": manifest.txid}
        if manifest.txid is not None
        else {"cloned_from_version": str(manifest.resolved_version)}
    )

    def commit(batches: Iterator[pa.RecordBatch]) -> lance.LanceDataset:
        return lance.write_dataset(
            batches,
            str(staging_path),
            schema=scanner.projected_schema,
            mode="create" if staged is None else "append",
            transaction_properties=transaction_properties,
            data_storage_version=LANCE_DATA_STORAGE_VERSION,
            max_rows_per_group=max_rows_per_group,
            max_bytes_per_file=max_bytes_per_file,
        )

    scanned_bytes = 0

    def commit_index(batch: pa.RecordBatch) -> int:
        nonlocal scanned_bytes
        index = scanned_bytes // _RESUME_COMMIT_BYTES
        scanned_bytes += batch.nbytes
        return index

    for _, batches in groupby(scanner.to_batches(), key=commit_index):
        staged = commit(batches)
    # A request selecting no rows still publishes an empty dataset.
    return commit(iter(())) if staged is None else staged


def _write_materialized_snapshot(
    snapshot: lance.LanceDataset,
    *,
    dest_path: Path,
    manifest: MaterializeManifest,
    batch_size: int | None,
    high_memory_materialization: bool,
) -> Path:
    """Write one selected source snapshot and its cache manifest, resuming prior staging.

    :param snapshot: Selected source dataset snapshot.
    :param dest_path: Local destination dataset directory.
    :param manifest: Validated request and source identity to persist.
    :param batch_size: Optional scan batch-size override in rows.
    :param high_memory_materialization: Whether to use high-memory Lance tuning.
    :returns: ``dest_path``.
    :raises ValueError: The staged dataset has no transaction identity or its row
        count differs from the requested source rows.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path = dest_path.parent / f".{dest_path.name}.partial"
    with _destination_lock(dest_path):
        if dest_path.exists():
            return _reuse_or_raise(
                dest_path,
                source_uri=manifest.source_uri,
                txid=manifest.txid,
                columns=manifest.columns,
                limit=manifest.limit,
                resolved_version=(
                    manifest.resolved_version if manifest.txid is None else None
                ),
                resolved_txid=manifest.resolved_txid,
            )
        logger.info(
            "lance_materialize.start",
            source_uri=manifest.source_uri,
            dest_path=str(dest_path),
            txid=manifest.txid,
            resolved_version=manifest.resolved_version,
            columns=manifest.columns,
            limit=manifest.limit,
        )
        staged = _stage_snapshot(
            snapshot,
            staging_path=staging_path,
            manifest=manifest,
            batch_size=batch_size,
            high_memory_materialization=high_memory_materialization,
        )
        row_count = staged.count_rows()
        source_rows = retry_lance_read("source_count_rows", snapshot.count_rows)
        requested_rows = (
            source_rows if manifest.limit is None else min(manifest.limit, source_rows)
        )
        if row_count != requested_rows:
            raise ValueError(
                f"staged dataset {staging_path} holds {row_count} rows but the request "
                f"selects {requested_rows}; delete the staging directory and re-materialize"
            )
        transaction = staged.read_transaction(staged.version)
        if transaction is None:
            raise ValueError(f"materialized dataset {staging_path} has no transaction record")
        published_manifest = manifest.model_copy(
            update={"materialized_txid": transaction.uuid}
        )
        _write_sidecar(staging_path, published_manifest)
        staging_path.replace(dest_path)
    _evict_lance_data_cache(dest_path)
    logger.info(
        "lance_materialize.done",
        dest_path=str(dest_path),
        rows=row_count,
    )
    return dest_path


# DOC502: the documented LookupError/ValueError propagate from
# resolve_txid_version, _reuse_or_raise, and _transaction_uuid.
def materialize_lance_subset(  # noqa: DOC502, DOC503
    source_uri: str,
    dest_path: Path,
    *,
    txid: str | None,
    columns: Sequence[str],
    version: int | None = None,
    branch: str | None = None,
    source_base_uri: str | None = None,
    limit: int | None = None,
    batch_size: int | None = None,
    high_memory_materialization: bool = False,
) -> Path:
    """Stream a projected source snapshot scan into ``dest_path``.

    Memory use depends on the selected tuning and projected row width;
    transferred bytes scale with the subset, not the source. A txid pins the
    source snapshot when supplied; otherwise the latest version at hydration
    time is used.

    :param source_uri: Source dataset — ``r2://`` URI (resolved via
        :func:`synth_setter.pipeline.r2_io.lance_target`) or local path.
    :param dest_path: Local destination dataset directory; must not hold an
        unrelated dataset.
    :param txid: Transaction uuid pinning the source snapshot, or ``None`` for latest.
    :param columns: Columns to project, in scan order.
    :param version: Explicit source version. Unlike ``txid`` it leaves the request
        hash equal to an unpinned resolve of that version. Mutually exclusive with ``txid``.
    :param branch: Native branch selected from ``source_base_uri`` at ``version``.
    :param source_base_uri: Parent dataset URI used to resolve inherited branch fragments.
    :param limit: First-N row cap, or ``None`` for all rows.
    :param batch_size: Optional scan batch-size override in rows.
    :param high_memory_materialization: Whether to opt into high-memory scanner and
        writer tuning. Cache reuse is unaffected because contents are identical.
    :returns: ``dest_path``.
    :raises LookupError: ``txid`` matches no live source version.
    :raises RuntimeError: A transient source read exhausts the retry budget.
    :raises ValueError: ``dest_path`` exists with a missing/unparsable
        sidecar or a sidecar whose request hash differs from this request.
    """
    if txid is not None and version is not None:
        raise ValueError("txid and version are mutually exclusive snapshot pins")
    if branch is not None and (version is None or source_base_uri is None):
        raise ValueError("branch materialization requires version and source_base_uri")
    dest_path = Path(dest_path)
    requested_columns = tuple(columns)
    if dest_path.exists() and txid is not None:
        return _reuse_or_raise(
            dest_path,
            source_uri=source_uri,
            txid=txid,
            columns=requested_columns,
            limit=limit,
        )
    ds = _open_source(source_base_uri or source_uri)
    if branch is not None:
        ds = ds.checkout_version((branch, version))
    resolved_version = (
        version
        if version is not None
        else ds.version if txid is None else resolve_txid_version(ds, txid)
    )
    resolved_txid = None if branch is not None else _transaction_uuid(ds, resolved_version)
    if dest_path.exists():
        return _reuse_or_raise(
            dest_path,
            source_uri=source_uri,
            txid=txid,
            columns=requested_columns,
            limit=limit,
            resolved_version=resolved_version,
            resolved_txid=resolved_txid,
        )
    snapshot = ds.checkout_version(resolved_version)
    manifest = MaterializeManifest(
        source_uri=source_uri,
        txid=txid,
        resolved_version=resolved_version,
        resolved_txid=resolved_txid,
        columns=requested_columns,
        limit=limit,
        request_hash=request_hash(source_uri, txid, resolved_version, requested_columns, limit),
    )
    return _write_materialized_snapshot(
        snapshot,
        dest_path=dest_path,
        manifest=manifest,
        batch_size=batch_size,
        high_memory_materialization=high_memory_materialization,
    )


def _require_dataset_complete(source_root_uri: str) -> None:
    """Require the finalize marker before reading any split from a dataset root.

    :param source_root_uri: R2 URI, file URI, or local dataset root.
    :raises FileNotFoundError: The dataset completion marker is absent.
    """
    if r2_io.is_r2_uri(source_root_uri):
        marker = f"{source_root_uri.rstrip('/')}/{DATASET_COMPLETE_FILENAME}"
        marker_exists = r2_io.object_size(marker) is not None
    else:
        source_root = (
            file_uri_to_path(source_root_uri)
            if is_file_uri(source_root_uri)
            else Path(source_root_uri)
        )
        marker_path = source_root / DATASET_COMPLETE_FILENAME
        marker = str(marker_path)
        marker_exists = marker_path.is_file()
    if not marker_exists:
        raise FileNotFoundError(
            f"dataset completion marker {marker} is missing; finalize the dataset before hydration"
        )


def resolve_latest_versions(
    source_root_uri: str, splits: Iterable[str], shard_suffix: str
) -> dict[str, int]:
    """Read the current version of each split under a finalized dataset root.

    :param source_root_uri: Hydration root holding the split datasets.
    :param splits: Split names to resolve.
    :param shard_suffix: Split dataset suffix, e.g. ``.lance``.
    :returns: ``{split: latest_version}``.
    """
    _require_dataset_complete(source_root_uri)
    return {
        split: _open_source(f"{source_root_uri.rstrip('/')}/{split}{shard_suffix}").version
        for split in splits
    }


def materialize_splits(
    source_root_uri: str,
    dest_root: Path,
    *,
    txids: Mapping[str, str] | None,
    versions: Mapping[str, int] | None = None,
    projection: Mapping[str, Sequence[str]],
    row_limit: int | None,
    shard_suffix: str,
    high_memory_materialization: bool = False,
) -> None:
    """Materialize each split under a root, then rclone non-Lance sidecars.

    :param source_root_uri: Hydration root (``r2://``, ``file://``, or local path)
        holding the split datasets.
    :param dest_root: Local destination root; each split lands at
        ``dest_root / f"{split}{shard_suffix}"``.
    :param txids: Per-split transaction uuids, or ``None`` to use latest snapshots.
    :param versions: Per-split source versions pinning an unpinned request, or ``None``.
    :param projection: Columns to materialize per split.
    :param row_limit: First-N row cap per split, or ``None`` for all rows.
    :param shard_suffix: Split dataset suffix, e.g. ``.lance``.
    :param high_memory_materialization: Whether to use high-memory Lance tuning.
    """
    _require_dataset_complete(source_root_uri)
    for split, columns in projection.items():
        name = f"{split}{shard_suffix}"
        materialize_lance_subset(
            f"{source_root_uri.rstrip('/')}/{name}",
            dest_root / name,
            txid=txids[split] if txids is not None else None,
            version=versions[split] if versions is not None else None,
            columns=columns,
            limit=row_limit,
            high_memory_materialization=high_memory_materialization,
        )
    # Non-Lance sidecars (stats.npz, dataset.json) still hydrate via rclone;
    # split datasets and pipeline-internal metadata/ never feed the loaders.
    r2_io.download_dir_no_overwrite(
        source_root_uri,
        dest_root,
        exclude=f"{{*{shard_suffix}/**,metadata/**}}",
    )
