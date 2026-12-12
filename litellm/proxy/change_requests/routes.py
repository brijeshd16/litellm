from collections.abc import Sequence
from typing import Annotated, Final, TypeAlias, TypeVar

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, StrictBool, TypeAdapter, ValidationError
from starlette.routing import Match
from starlette.types import Scope

from litellm.proxy._types import LiteLLM_TeamTable, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import TeamNotFoundError, get_team_object
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.change_requests.agent_resource import AgentResource
from litellm.proxy.change_requests.engine import ChangeRequests
from litellm.proxy.change_requests.types import Proposal, ProposalStatus, ProposeRequest, Refusal, RollbackRequest
from litellm.proxy.common_utils.rbac_utils import check_feature_access_for_user
from litellm.types.integrations.slack_alerting import AlertType

_T = TypeVar("_T")
_CHANGE_REQUESTS_FLAG: Final = TypeAdapter(bool)


def change_requests_enabled() -> bool:
    from litellm.proxy.proxy_server import current_general_settings

    try:
        return _CHANGE_REQUESTS_FLAG.validate_python(current_general_settings().get("enable_change_requests", False))
    except ValidationError:
        return False


class _SwitchedRoute(APIRoute):
    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        match, child_scope = super().matches(scope)
        return (Match.NONE, {}) if match is not Match.NONE and not change_requests_enabled() else (match, child_scope)


router: Final = APIRouter(prefix="/v1/change_requests", route_class=_SwitchedRoute, tags=["Change Requests"])


class DecideRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    deploy: StrictBool
    note: str | None = None


async def _caller(
    caller: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
) -> UserAPIKeyAuth:
    await check_feature_access_for_user(caller, "agents")
    return caller


Caller: TypeAlias = Annotated[UserAPIKeyAuth, Depends(_caller)]


async def _team(team_id: str) -> LiteLLM_TeamTable | None:
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    try:
        return await get_team_object(
            team_id, prisma_client, user_api_key_cache, proxy_logging_obj=proxy_logging_obj, check_db_only=True
        )
    except TeamNotFoundError:
        return None


async def _alert(alert_type: AlertType, message: str) -> None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    await proxy_logging_obj.slack_alerting_instance.send_alert(
        message=message, level="Medium", alert_type=alert_type, alerting_metadata={}
    )


def team_admins_approve() -> bool:
    from litellm.proxy.proxy_server import current_general_settings

    approvers: Final = current_general_settings().get("change_request_approvers")
    return isinstance(approvers, list) and "team_admin" in approvers


def _engine() -> ChangeRequests:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")
    return ChangeRequests(
        prisma_client,
        {"agent": AgentResource(prisma_client)},
        _team,
        team_admins_approve(),
        _alert,
    )


def _answer(result: _T | Refusal) -> _T:
    if isinstance(result, Refusal):
        raise HTTPException(status_code=result.status_code, detail=result.detail)
    return result


@router.post("", include_in_schema=False)
async def propose(body: ProposeRequest, request: Request, caller: Caller) -> Proposal:
    return _answer(await _engine().propose(caller, body, str(request.base_url)))


@router.get("", include_in_schema=False)
async def list_change_requests(
    request: Request,
    caller: Caller,
    status: ProposalStatus | None = None,
    resource_id: str | None = None,
    mine: bool = False,
) -> Sequence[Proposal]:
    if resource_id is not None:
        return _answer(await _engine().history(caller, resource_id, str(request.base_url)))
    return await _engine().list(caller, status, str(request.base_url), mine=mine)


@router.post("/rollback")
# interface-ok: FastAPI publishes the route description in OpenAPI.
async def rollback(body: RollbackRequest, request: Request, caller: Caller) -> Proposal:
    """Write a stored version of an agent back as its next version, for a proxy admin."""
    return _answer(await _engine().rollback(caller, body, str(request.base_url)))


@router.get("/{proposal_id}", include_in_schema=False)
async def get_change_request(proposal_id: str, request: Request, caller: Caller) -> Proposal:
    return _answer(await _engine().get(caller, proposal_id, str(request.base_url)))


@router.post("/{proposal_id}/withdraw", include_in_schema=False)
async def withdraw(proposal_id: str, request: Request, caller: Caller) -> Proposal:
    return _answer(await _engine().withdraw(caller, proposal_id, str(request.base_url)))


@router.post("/{proposal_id}/decide", include_in_schema=False)
async def decide(proposal_id: str, body: DecideRequest, request: Request, caller: Caller) -> Proposal:
    engine: Final = _engine()
    if body.deploy:
        return _answer(await engine.deploy(caller, proposal_id, str(request.base_url), note=body.note))
    return _answer(await engine.reject(caller, proposal_id, body.note, str(request.base_url)))
