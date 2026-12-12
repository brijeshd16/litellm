import json
import math
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timezone
from functools import wraps
from typing import TYPE_CHECKING, Final, Literal, ParamSpec, Protocol, TypeAlias, TypeVar
from uuid import uuid4

from pydantic import JsonValue, TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import UI_TEAM_ID, LiteLLM_TeamTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.change_requests.agent_config import NEW_AGENT_CONFIG, hidden_agent_changes
from litellm.proxy.change_requests.types import (
    Proposal,
    ProposalStatus,
    ProposeRequest,
    Refusal,
    RollbackRequest,
    SnapshotConfig,
    ToDeploy,
)
from litellm.proxy.change_requests.versions import DeployFailed, Version
from litellm.proxy.management.teams.authz import is_team_admin, is_team_member
from litellm.proxy.utils import PrismaClient
from litellm.repositories.table_repositories import ResourceVersionRepository
from litellm.types.integrations.slack_alerting import AlertType
from litellm.types.proxy.auth.user_api_key_auth import user_api_key_has_admin_view

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ResourceVersion as VersionRow


_VIEW_ONLY_ROLES: Final = frozenset((LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY))


class GovernedResource(Protocol):
    async def read(self, caller: UserAPIKeyAuth, resource_id: str, /) -> Version | Refusal: ...

    async def retry_names(self, caller: UserAPIKeyAuth, resource_ids: Sequence[str], /) -> Mapping[str, str]: ...

    async def review_versions(self, resource_ids: Sequence[str], /) -> Mapping[str, Version]: ...

    async def validate(
        self, resource_id: str, live: Version | None, change: Mapping[str, JsonValue], request_base_url: str, /
    ) -> SnapshotConfig | Refusal: ...

    async def deploy(self, by: str, change: ToDeploy, /) -> SnapshotConfig | Refusal | None:
        """Return the written snapshot, or None for a delete."""
        ...

    async def rollback(self, by: str, resource_id: str, config: SnapshotConfig, /) -> int | Refusal: ...

    def redact(
        self, resource_id: str, config: SnapshotConfig, /, *, is_admin: bool, request_base_url: str
    ) -> SnapshotConfig: ...


class _VersionGroup(TypedDict):
    resource_type: ReadOnly[str]
    resource_id: ReadOnly[str]
    _max: ReadOnly[Mapping[str, int | None]]


TeamLookup: TypeAlias = Callable[[str], Awaitable[LiteLLM_TeamTable | None]]
AlertSender: TypeAlias = Callable[[AlertType, str], Awaitable[None]]
_VERSION_GROUPS: Final = TypeAdapter(list[_VersionGroup])
_PAGE: Final = 100
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_T = TypeVar("_T")
_P = ParamSpec("_P")
_BUSY: Final = Refusal(status_code=503, detail="The change request database is busy")
_TOO_DEEP: Final = Refusal(status_code=400, detail="The proposed configuration is nested too deeply")
_INVALID_TEXT: Final = re.compile(r"[\x00\ud800-\udfff]")
_INVALID_NOTE: Final = Refusal(status_code=400, detail="A note must contain valid Unicode without NUL characters")
# A snapshot can wrap an agent JSON column that already reaches Prisma's decoder limit.
_VERSION_FIELDS: Final = """
    id, resource_type, resource_id, config::text AS config, made_from, is_create,
    version, status, team_id, created_by, decided_by, note, created_at, decided_at
"""


def _refuse_when_busy(operation: Callable[_P, Awaitable[_T]]) -> Callable[_P, Awaitable[_T | Refusal]]:
    @wraps(operation)
    async def run(*args: _P.args, **kwargs: _P.kwargs) -> _T | Refusal:  # kwargs-ok: preserves each method's ParamSpec
        from prisma.errors import DataError

        try:
            return await operation(*args, **kwargs)
        except DataError as error:
            from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

            if not PrismaDBExceptionHandler.is_lock_timeout_error(error):
                raise
            return _BUSY

    return run


async def _write(operation: Awaitable[_T]) -> _T | Refusal:
    from prisma.errors import DataError

    try:
        return await operation
    except DataError as error:
        from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

        if "Underlying error: recursion limit exceeded at line " in str(error):
            return _TOO_DEEP
        if PrismaDBExceptionHandler.postgres_sqlstate(error) != "25006":
            raise
        return Refusal(status_code=503, detail="The change request database is read-only")


async def no_alert(alert_type: AlertType, message: str) -> None:
    return None


class ChangeRequests:
    def __init__(
        self,
        prisma_client: PrismaClient,
        resources: Mapping[str, GovernedResource],
        team_lookup: TeamLookup,
        team_admins_approve: bool = False,
        alert: AlertSender = no_alert,
    ) -> None:
        self._versions: Final = ResourceVersionRepository(prisma_client, use_writer=True).table
        self._db: Final = prisma_client.writer_db
        self._resources: Final = resources
        self._team_lookup: Final = team_lookup
        self._team_admins_approve: Final = team_admins_approve
        self._alert: Final = alert

    @_refuse_when_busy
    async def propose(
        self, caller: UserAPIKeyAuth, request: ProposeRequest, request_base_url: str
    ) -> Proposal | Refusal:
        if caller.user_role in _VIEW_ONLY_ROLES:
            return Refusal(status_code=403, detail="A view-only user cannot propose a change")
        team_id: Final = request.team_id or caller.team_id
        if caller.user_id is None or team_id is None:
            return Refusal(status_code=403, detail="Proposing a change needs a key that belongs to a user on a team")
        if caller.team_id not in (team_id, UI_TEAM_ID):
            return Refusal(
                status_code=403, detail="Only a dashboard session can propose for a team other than its key's"
            )
        if team_id == UI_TEAM_ID or _INVALID_TEXT.search(team_id):
            return Refusal(status_code=400, detail="Pick a team to propose for")
        team: Final = await self._team_lookup(team_id)
        if team is None:
            return Refusal(status_code=400, detail="Pick a team to propose for")
        if not is_team_member(caller, team):
            return Refusal(status_code=403, detail="Proposing a change needs a key whose user is on the team")
        if request.resource_id is not None and _INVALID_TEXT.search(request.resource_id):
            return Refusal(status_code=404, detail="Resource not found")
        resource: Final = self._resources[request.resource_type]
        proposer: Final = caller.model_copy(update={"team_id": team_id})
        live: Final = None if request.resource_id is None else await resource.read(proposer, request.resource_id)
        if isinstance(live, Refusal):
            return live
        if request.change is None and live is None:
            return Refusal(status_code=400, detail="A create needs a change")
        if request.change is not None and not _storable(request.change):
            return Refusal(
                status_code=400,
                detail="A change must contain valid Unicode without NUL characters and numbers in the supported range",
            )
        resource_id: Final = request.resource_id or str(uuid4())
        config: Final = (
            None
            if request.change is None
            else await resource.validate(resource_id, live, request.change, request_base_url)
        )
        if isinstance(config, Refusal):
            return config
        creation: Final = self._versions.create(
            data={
                "resource_type": request.resource_type,
                "resource_id": resource_id,
                "made_from": 0 if live is None else live.number,
                "is_create": live is None,
                "status": "proposed",
                "team_id": team_id,
                "created_by": caller.user_id,
                **({} if config is None else {"config": json.dumps(config)}),
            }
        )
        created: Final = await _write(creation)
        # Prisma can reject the extra snapshot layer before executing SQL for an existing agent.
        # Only an edit that nests no deeper than the live agent may skip it, so the row stays readable.
        row: Final = (
            await _write(
                self._store_edit(request.resource_type, resource_id, live.number, team_id, caller.user_id, config)
            )
            if created is _TOO_DEEP
            and live is not None
            and config is not None
            and _depth(config) <= _depth(live.config)
            else created
        )
        if isinstance(row, Refusal):
            return row
        # Report the version read for this proposal. Get and list check for intervening deployments.
        shown: Final = self._proposal(caller, row, False, request_base_url)
        return await self._announced(AlertType.change_request_proposed, shown)

    async def _store_edit(
        self, resource_type: str, resource_id: str, made_from: int, team_id: str, author: str, config: SnapshotConfig
    ) -> "VersionRow":
        from prisma.models import LiteLLM_ResourceVersion

        rows: Final = await self._db.query_raw(
            """
            INSERT INTO "LiteLLM_ResourceVersion"
                (id, resource_type, resource_id, made_from, status, team_id, created_by, config)
            VALUES ($1, $2, $3, $4, 'proposed', $5, $6, $7::text::jsonb)
            RETURNING """
            + _VERSION_FIELDS,
            str(uuid4()),
            resource_type,
            resource_id,
            made_from,
            team_id,
            author,
            json.dumps(config),
        )
        return LiteLLM_ResourceVersion.model_validate(rows[0])

    @_refuse_when_busy
    async def withdraw(self, caller: UserAPIKeyAuth, proposal_id: str, request_base_url: str) -> Proposal | Refusal:
        if caller.user_role in _VIEW_ONLY_ROLES:
            return Refusal(status_code=403, detail="A view-only user cannot withdraw a change")
        row: Final = await self._proposal_row(proposal_id)
        if row is None or row.created_by != caller.user_id:
            return _not_found(proposal_id)
        return await self._decide(caller, row, "withdrawn", None, request_base_url)

    @_refuse_when_busy
    async def reject(
        self, caller: UserAPIKeyAuth, proposal_id: str, note: str | None, request_base_url: str
    ) -> Proposal | Refusal:
        row: Final = await self._decidable(caller, proposal_id)
        if isinstance(row, Refusal):
            return row
        rejected: Final = await self._decide(caller, row, "rejected", note, request_base_url)
        return await self._announced(AlertType.change_request_decided, rejected)

    @_refuse_when_busy
    async def deploy(
        self, caller: UserAPIKeyAuth, proposal_id: str, request_base_url: str, note: str | None = None
    ) -> Proposal | Refusal:
        row: Final = await self._decidable(caller, proposal_id)
        if isinstance(row, Refusal):
            return row
        if row.status != "proposed":
            return Refusal(status_code=409, detail=f"Change request {row.id} is already decided")
        if note is not None and _INVALID_TEXT.search(note):
            return _INVALID_NOTE
        config: Final = None if row.config is None else _JSON_OBJECT.validate_python(row.config)
        by: Final = caller.user_id or "unknown"
        change: Final = ToDeploy(row.id, row.resource_id, config, row.team_id, row.is_create, note, _decision_time())
        try:
            written: Final = await _write(self._resources[row.resource_type].deploy(by, change))
        except DeployFailed as failed:
            return Refusal(status_code=failed.status_code, detail=str(failed))
        if isinstance(written, Refusal):
            return written
        # The guarded write only lands the next version. A read after commit can fail independently.
        deployed: Final = row.model_copy(
            update={
                "status": "deployed",
                "version": row.made_from + 1,
                "config": written,
                "decided_by": by,
                "decided_at": change.decided_at,
                "note": row.note if note is None else note,
            }
        )
        return await self._announced(
            AlertType.change_request_decided, self._proposal(caller, deployed, False, request_base_url)
        )

    @_refuse_when_busy
    async def history(
        self, caller: UserAPIKeyAuth, resource_id: str, request_base_url: str
    ) -> Sequence[Proposal] | Refusal:
        if caller.user_role != LitellmUserRoles.PROXY_ADMIN:
            return _admin_only("read a resource's history")
        rows: Final = await self._deployed_versions("agent", resource_id)
        return await self._shown(caller, rows, request_base_url)

    async def _deployed_versions(
        self, resource_type: str, resource_id: str, version: int | None = None
    ) -> Sequence["VersionRow"]:
        from prisma.models import LiteLLM_ResourceVersion

        if _INVALID_TEXT.search(resource_id):
            return ()

        # Prisma's JSONB decoder cannot read deeply nested configs. The model
        # can validate the same JSON once the writer returns it as text.
        rows: Final = await self._db.query_raw(
            "SELECT "
            + _VERSION_FIELDS
            + """
            FROM "LiteLLM_ResourceVersion"
            WHERE resource_type = $1 AND resource_id = $2 AND status = 'deployed'
              AND ($3::integer IS NULL OR version = $3)
            ORDER BY version ASC
            """,
            resource_type,
            resource_id,
            version,
        )
        return tuple(LiteLLM_ResourceVersion.model_validate(row) for row in rows)

    @_refuse_when_busy
    async def rollback(
        self, caller: UserAPIKeyAuth, request: RollbackRequest, request_base_url: str
    ) -> Proposal | Refusal:
        if caller.user_role != LitellmUserRoles.PROXY_ADMIN:
            return _admin_only("roll back a resource")
        if _INVALID_TEXT.search(request.resource_id):
            return Refusal(status_code=404, detail="Resource not found")
        missing: Final = Refusal(
            status_code=404, detail=f"Version {request.version} of {request.resource_id} not found"
        )
        # PostgreSQL stores resource versions as signed 32-bit integers.
        if not 0 <= request.version < 2**31:
            return missing
        targets: Final = await self._deployed_versions(request.resource_type, request.resource_id, request.version)
        if not targets:
            return missing
        target: Final = targets[0]
        if target.config is None:
            return Refusal(status_code=400, detail=f"Version {request.version} deleted the resource")
        try:
            version: Final = await _write(
                self._resources[request.resource_type].rollback(
                    caller.user_id or "unknown", request.resource_id, _JSON_OBJECT.validate_python(target.config)
                )
            )
        except DeployFailed as failed:
            return Refusal(status_code=failed.status_code, detail=str(failed))
        if isinstance(version, Refusal):
            return version
        restored: Final = await self._deployed_versions(request.resource_type, request.resource_id, version)
        if not restored:
            return Refusal(status_code=409, detail="The restored version is no longer available")
        return (await self._shown(caller, restored, request_base_url))[0]

    @_refuse_when_busy
    async def get(self, caller: UserAPIKeyAuth, proposal_id: str, request_base_url: str) -> Proposal | Refusal:
        row: Final = await self._proposal_row(proposal_id)
        if row is None or not (
            user_api_key_has_admin_view(caller)
            or row.created_by == caller.user_id
            or (self._team_admins_approve and await self._administers(caller, row.team_id))
        ):
            return _not_found(proposal_id)
        return (await self._shown(caller, (row,), request_base_url))[0]

    async def list(
        self, caller: UserAPIKeyAuth, status: ProposalStatus | None, request_base_url: str, *, mine: bool = False
    ) -> Sequence[Proposal]:
        result: Final = await self._list(caller, status, request_base_url, mine=mine)
        if isinstance(result, Refusal):
            from fastapi import HTTPException

            raise HTTPException(status_code=result.status_code, detail=result.detail)
        return result

    @_refuse_when_busy
    async def _list(
        self, caller: UserAPIKeyAuth, status: ProposalStatus | None, request_base_url: str, *, mine: bool = False
    ) -> Sequence[Proposal]:
        author: Final = None if not mine and user_api_key_has_admin_view(caller) else caller.user_id or ""
        include_team: Final = self._team_admins_approve and not mine and caller.user_id is not None
        rows: Final = await self._proposal_rows(status=status, author=author, include_team=include_team)
        shown: Final = await self._shown(caller, rows, request_base_url)
        if status is None and caller.team_id == UI_TEAM_ID and caller.user_role == LitellmUserRoles.INTERNAL_USER:
            return await self._with_retry_names(caller, shown)
        if mine or status != "proposed" or not user_api_key_has_admin_view(caller):
            return shown
        # The worker serving the dashboard's agent list can still have the previous version.
        ids: Final = tuple({item.resource_id for item in shown if item.resource_type == "agent" and not item.is_create})
        resource: Final = self._resources["agent"]
        current: Final[Mapping[str, Version]] = await resource.review_versions(ids) if ids else {}
        is_admin: Final = caller.user_role == LitellmUserRoles.PROXY_ADMIN

        def review(item: Proposal, row: "VersionRow") -> Proposal:
            if item.resource_type != "agent":
                return item
            proposed: Final = None if row.config is None else _JSON_OBJECT.validate_python(row.config)
            if item.is_create and proposed is not None:
                return item.model_copy(update={"hidden_changes": hidden_agent_changes(proposed, NEW_AGENT_CONFIG)})
            live: Final = current.get(item.resource_id)
            if live is None:
                return item
            config: Final = resource.redact(
                item.resource_id, live.config, is_admin=is_admin, request_base_url=request_base_url
            )
            return item.model_copy(
                update={
                    "live_config": config or None,
                    "hidden_changes": hidden_agent_changes(proposed, live.config) if proposed is not None else (),
                    "out_of_date": item.out_of_date or live.number != item.made_from,
                }
            )

        return tuple(review(item, row) for item, row in zip(shown, rows, strict=True))

    async def _with_retry_names(self, caller: UserAPIKeyAuth, shown: Sequence[Proposal]) -> Sequence[Proposal]:
        candidates: Final = tuple(
            item
            for item in shown
            if item.resource_type == "agent"
            and item.created_by == caller.user_id
            and not item.is_create
            and (item.out_of_date or item.status in ("withdrawn", "rejected"))
        )
        if not candidates:
            return shown
        ids: Final = tuple({item.resource_id for item in candidates})
        names: Final = await self._resources["agent"].retry_names(caller, ids)
        targets: Final = {item.id: names[item.resource_id] for item in candidates if item.resource_id in names}
        return tuple(
            item.model_copy(update={"live_config": {"agent_name": targets[item.id]}}) if item.id in targets else item
            for item in shown
        )

    async def _decidable(self, caller: UserAPIKeyAuth, proposal_id: str) -> "VersionRow | Refusal":
        is_proxy_admin: Final = caller.user_role == LitellmUserRoles.PROXY_ADMIN
        if caller.user_role in _VIEW_ONLY_ROLES or not (is_proxy_admin or self._team_admins_approve):
            return _admin_only("decide a change request")
        row: Final = await self._proposal_row(proposal_id)
        if row is None:
            return _not_found(proposal_id)
        if row.created_by == caller.user_id:
            return Refusal(status_code=403, detail="A change request is decided by someone other than its proposer")
        if is_proxy_admin:
            return row
        return await self._team_admin_decision(caller, row)

    async def _team_admin_decision(self, caller: UserAPIKeyAuth, row: "VersionRow") -> "VersionRow | Refusal":
        denied: Final = Refusal(
            status_code=403,
            detail="Only a proxy admin can decide a change to an existing resource, and a new one is decided by "
            "an admin of the proposing team",
        )
        if not row.is_create or not await self._administers(caller, row.team_id):
            return denied
        # A concurrent decision can land while we check team membership.
        current: Final = await self._proposal_row(row.id)
        return current if current is not None else _not_found(row.id)

    async def _administers(self, caller: UserAPIKeyAuth, team_id: str | None) -> bool:
        team: Final = None if team_id is None else await self._team_lookup(team_id)
        return team is not None and is_team_admin(caller, team)

    async def _proposal_row(self, proposal_id: str) -> "VersionRow | None":
        if _INVALID_TEXT.search(proposal_id):
            return None
        rows: Final = await self._proposal_rows(proposal_id=proposal_id)
        return rows[0] if rows else None

    async def _proposal_rows(
        self,
        *,
        proposal_id: str | None = None,
        status: ProposalStatus | None = None,
        author: str | None = None,
        include_team: bool = False,
    ) -> Sequence["VersionRow"]:
        from prisma.models import LiteLLM_ResourceVersion

        rows: Final = await self._db.query_raw(
            "SELECT "
            + _VERSION_FIELDS
            + """
            FROM "LiteLLM_ResourceVersion" v
            WHERE team_id IS NOT NULL AND ($1::text IS NULL OR id = $1)
              AND ($2::text IS NULL OR status = $2)
              AND ($3::text IS NULL OR created_by = $3 OR ($5::boolean AND EXISTS (
                  SELECT 1 FROM "LiteLLM_TeamTable" t WHERE t.team_id = v.team_id
                  AND t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id', $3::text, 'role', 'admin'))
              )))
            ORDER BY created_at DESC, id DESC
            LIMIT $4
            """,
            proposal_id,
            status,
            author,
            _PAGE,
            include_team,
        )
        return tuple(LiteLLM_ResourceVersion.model_validate(row) for row in rows)

    async def _decide(
        self,
        caller: UserAPIKeyAuth,
        row: "VersionRow",
        status: Literal["withdrawn", "rejected"],
        note: str | None,
        request_base_url: str,
    ) -> Proposal | Refusal:
        updated: Final = {
            "status": status,
            "decided_by": caller.user_id or "unknown",
            "decided_at": _decision_time(),
            "note": note,
        }
        if note is not None and _INVALID_TEXT.search(note):
            return _INVALID_NOTE
        decision: Final = self._versions.update_many(where={"id": row.id, "status": "proposed"}, data=updated)
        decided: Final = await _write(decision)
        if isinstance(decided, Refusal):
            return decided
        if decided == 0:
            return Refusal(status_code=409, detail=f"Change request {row.id} is already decided")
        return self._proposal(caller, row.model_copy(update=updated), False, request_base_url)

    async def _announced(self, alert_type: AlertType, result: Proposal | Refusal) -> Proposal | Refusal:
        if isinstance(result, Refusal):
            return result
        try:
            await self._alert(alert_type, _alert_text(result))
        except Exception as e:  # noqa: BLE001  # an alerting outage must not fail a change request that is already saved
            verbose_proxy_logger.warning(
                "Failed to send %s alert for change request %s: %s", alert_type.value, result.id, e
            )
        return result

    async def _shown(
        self, caller: UserAPIKeyAuth, rows: Sequence["VersionRow"], request_base_url: str
    ) -> Sequence[Proposal]:
        pending: Final = tuple(row for row in rows if row.status == "proposed")
        live: Final = await self._live_versions(pending)
        return tuple(
            self._proposal(
                caller,
                row,
                row.status == "proposed" and live.get((row.resource_type, row.resource_id), 0) > row.made_from,
                request_base_url,
            )
            for row in rows
        )

    def _proposal(
        self, caller: UserAPIKeyAuth, row: "VersionRow", out_of_date: bool, request_base_url: str
    ) -> Proposal:
        return Proposal(
            id=row.id,
            resource_type=row.resource_type,
            resource_id=row.resource_id,
            made_from=row.made_from,
            is_create=row.is_create,
            out_of_date=out_of_date,
            status=row.status,  # pyright: ignore[reportArgumentType]  # the table's CHECK and writers keep status to these four values
            version=row.version,
            config=self._redacted(row, caller.user_role == LitellmUserRoles.PROXY_ADMIN, request_base_url),
            team_id=row.team_id,
            created_by=row.created_by,
            decided_by=row.decided_by,
            note=row.note,
            created_at=row.created_at,
            decided_at=row.decided_at,
        )

    def _redacted(self, row: "VersionRow", is_admin: bool, request_base_url: str) -> SnapshotConfig | None:
        if row.config is None:
            return None
        return self._resources[row.resource_type].redact(
            row.resource_id,
            _JSON_OBJECT.validate_python(row.config),
            is_admin=is_admin,
            request_base_url=request_base_url,
        )

    async def _live_versions(self, rows: Sequence["VersionRow"]) -> Mapping[tuple[str, str], int]:
        if not rows:
            return {}
        # A deployed snapshot can exceed Prisma's JSON depth limit. Only read its version.
        deployed: Final = await self._versions.group_by(
            by=["resource_type", "resource_id"],
            # bounded-ok: at most _PAGE (100) pending rows. Deployed history contributes none.
            where={"status": "deployed", "resource_id": {"in": list({row.resource_id for row in rows})}},
            max={"version": True},
        )
        return {
            (group["resource_type"], group["resource_id"]): group["_max"]["version"] or 0
            for group in _VERSION_GROUPS.validate_python(deployed)
        }


def _decision_time() -> datetime:
    # The column keeps milliseconds, so the response matches a later read.
    now: Final = datetime.now(timezone.utc)
    return now.replace(microsecond=now.microsecond // 1000 * 1000)


def _alert_text(proposal: Proposal) -> str:
    actor: Final = proposal.decided_by or proposal.created_by
    return (
        f"Change request {proposal.id} to {proposal.resource_type} {proposal.resource_id} "
        f"from team {proposal.team_id} was {proposal.status} by {actor}"
    )


def _admin_only(action: str) -> Refusal:
    return Refusal(status_code=403, detail=f"Only a proxy admin can {action}")


def _not_found(proposal_id: str) -> Refusal:
    if _INVALID_TEXT.search(proposal_id):
        return Refusal(status_code=404, detail="Change request not found")
    return Refusal(status_code=404, detail=f"Change request {proposal_id} not found")


def _depth(value: JsonValue | SnapshotConfig) -> int:
    if isinstance(value, Mapping):
        return 1 + max(map(_depth, value.values()), default=0)
    if isinstance(value, list):
        return 1 + max(map(_depth, value), default=0)
    return 0


def _storable(value: JsonValue | SnapshotConfig) -> bool:
    if isinstance(value, Mapping):
        return all(not _INVALID_TEXT.search(key) and _storable(child) for key, child in value.items())
    if isinstance(value, list):
        return all(map(_storable, value))
    if isinstance(value, str):
        return not _INVALID_TEXT.search(value)
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, int):
        return -(2**63) <= value < 2**64
    return True
