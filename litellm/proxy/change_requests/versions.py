import json
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Final, LiteralString, NamedTuple, Protocol, runtime_checkable

from pydantic import JsonValue


class Version(NamedTuple):
    number: int
    config: Mapping[str, JsonValue]
    by: str
    at: datetime


class _VersionTable(Protocol):
    async def create(self, data: Mapping[str, object]) -> object: ...

    async def create_many(self, data: Sequence[Mapping[str, object]], *, skip_duplicates: bool) -> int: ...


@runtime_checkable
class VersionTransaction(Protocol):
    @property
    def litellm_resourceversion(self) -> _VersionTable: ...

    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


def version_transaction(tx: object) -> VersionTransaction:
    if not isinstance(tx, VersionTransaction):
        raise TypeError("Recording a version requires a resource version table")
    return tx


# interface-ok: the one writer of deployed versions, shared by every writer of a governed resource
async def record_version(
    tx: VersionTransaction,
    resource_type: str,
    resource_id: str,
    *,
    before: Version | None,
    after: Version | None,
    by: str,
) -> None:
    """Record a write as its next deployed version in the writer's transaction; `after` is None on a delete.

    A resource still at version 0 first gets version 0, credited to whoever last wrote it before versions began.
    """
    if before is not None and before.number == 0:
        baseline: Final = _deployed(resource_type, resource_id, before.number, before.config, before.by, before.at)
        await _insert(tx, baseline, baseline=True)
    now: Final = datetime.now(timezone.utc)
    if after is not None:
        await _insert(tx, _deployed(resource_type, resource_id, after.number, after.config, by, now))
    elif before is not None:
        await _insert(tx, _deployed(resource_type, resource_id, before.number + 1, None, by, now))


async def _insert(tx: VersionTransaction, row: Mapping[str, object], *, baseline: bool = False) -> None:
    from prisma.errors import DataError

    try:
        if baseline:
            await tx.litellm_resourceversion.create_many(data=(row,), skip_duplicates=True)
        else:
            await tx.litellm_resourceversion.create(data=row)
    except DataError as exc:
        if "recursion limit exceeded" not in str(exc) or "config" not in row:
            raise
        # Wrapping a readable JSON column in a snapshot can exceed Prisma's input depth. Parse it in Postgres.
        await _insert_snapshots(tx, (row,), baseline=baseline)


async def record_version_updates(
    tx: VersionTransaction,
    resource_type: str,
    before: Mapping[str, Version],
    after: Mapping[str, Version],
    by: str,
) -> None:
    """Record a batch of locked updates. Only an existing baseline may be skipped."""
    if before.keys() != after.keys():
        raise ValueError("Missing updated resources")
    baselines: Final = [
        _deployed(resource_type, key, 0, old.config, old.by, old.at) for key, old in before.items() if old.number == 0
    ]
    if baselines:
        await _insert_snapshots(tx, baselines, baseline=True)
    now: Final = datetime.now(timezone.utc)
    updates: Final = [_deployed(resource_type, key, new.number, new.config, by, now) for key, new in after.items()]
    await _insert_snapshots(tx, updates, baseline=False)


async def _insert_snapshots(tx: VersionTransaction, rows: Sequence[Mapping[str, object]], *, baseline: bool) -> None:
    # Bind one text value so neither the batch size nor nested configs hit Prisma's parameter or depth limits.
    payload: Final = [{**row, "id": str(uuid.uuid4()), "decided_at": str(row["decided_at"])} for row in rows]
    conflict: Final = " ON CONFLICT (resource_type, resource_id, version) DO NOTHING" if baseline else ""
    _ = await tx.execute_raw(
        'INSERT INTO "LiteLLM_ResourceVersion" '
        "(id, resource_type, resource_id, made_from, version, status, created_by, decided_by, decided_at, created_at, config) "
        "SELECT id, resource_type, resource_id, made_from, version, status, created_by, decided_by, "
        "decided_at AT TIME ZONE 'UTC', now() AT TIME ZONE 'UTC', config::jsonb "
        "FROM jsonb_to_recordset($1::text::jsonb) AS r(id text, resource_type text, resource_id text, "
        "made_from int, version int, status text, created_by text, decided_by text, decided_at timestamptz, config text)"
        + conflict,
        json.dumps(payload),
    )


def _deployed(
    resource_type: str, resource_id: str, number: int, config: Mapping[str, JsonValue] | None, by: str, at: datetime
) -> Mapping[str, object]:
    return {
        "resource_type": resource_type,
        "resource_id": resource_id,
        "made_from": max(number - 1, 0),
        "version": number,
        "status": "deployed",
        "created_by": by,
        "decided_by": by,
        "decided_at": at,
        **({"config": json.dumps(config)} if config is not None else {}),
    }
