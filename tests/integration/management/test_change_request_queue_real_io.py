import uuid
from typing import Final

import pytest

from litellm.proxy._types import UI_TEAM_ID, LiteLLM_ObjectPermissionTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.change_requests.types import ProposeRequest
from litellm.types.agents import AgentKillSwitchConfig
from tests.integration._support.database import write_rows
from tests.integration.management._change_request_world import ADMIN, BASE_URL, KILL_SWITCH, VIEWER, isolated_world


@pytest.mark.asyncio
async def test_the_review_queue_compares_against_the_writer_even_when_the_registry_lags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent({"static_headers": {"Authorization": "fake-header"}})
        proposal: Final = await world.propose_rename(agent_id, f"proposed-{uuid.uuid4().hex}")
        create: Final = await world.propose_create("team-a")
        renamed: Final = f"live-{uuid.uuid4().hex}"
        registry: Final = AgentRegistry()
        await registry.patch_agent_in_db(agent_id, {"agent_name": renamed}, world.client, "root")
        for reviewer in (ADMIN, VIEWER):
            queue = await world.engine.list(reviewer, "proposed", BASE_URL)
            assert next(item for item in queue if item.id == create.id).live_config is None
            review = next(item for item in queue if item.id == proposal.id)
            assert review.out_of_date
            assert review.live_config is not None
            assert review.live_config["agent_name"] == renamed
            assert review.live_config["static_headers"] is None
            assert review.hidden_changes == ()
            assert "fake-header" not in review.model_dump_json()
        mine: Final = await world.engine.list(UserAPIKeyAuth(user_id="ana"), "proposed", BASE_URL)
        assert next(item for item in mine if item.id == proposal.id).live_config is None
        await registry.delete_agent_from_db(agent_id, world.client, "root")
        deleted: Final = await world.engine.list(ADMIN, "proposed", BASE_URL)
        assert next(item for item in deleted if item.id == proposal.id).live_config is None


@pytest.mark.asyncio
async def test_review_distinguishes_hidden_changes_from_unchanged_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        proposal: Final = await world.propose(
            ProposeRequest(
                resource_type="agent",
                resource_id=agent_id,
                change={"agent_name": "fake-rename", "static_headers": {"fake-name": "fake-value"}},
            )
        )
        await AgentRegistry().patch_agent_in_db(
            agent_id,
            {
                "kill_switch": AgentKillSwitchConfig.model_validate(KILL_SWITCH),
                "object_permission": {"agents": ["fake-other"]},
            },
            world.client,
            "root",
        )
        write_rows(
            'INSERT INTO "LiteLLM_AgentIdentity" (agent_id, provider, issuer, tenant_id, client_id, revision) '
            "VALUES (%s, 'okta', 'https://fake.example.com/oauth2/default', 'fake.example.com', %s, 'fake-revision')",
            (agent_id, f"fake-client-{agent_id}"),
        )
        for reviewer in (ADMIN, VIEWER):
            queue = await world.engine.list(reviewer, "proposed", BASE_URL)
            review = next(item for item in queue if item.id == proposal.id)
            assert review.hidden_changes == ("static_headers", "identity", "kill_switch", "object_permission")
            assert "fake-name" not in review.model_dump_json()
            assert "fake-value" not in review.model_dump_json()
        mine: Final = await world.engine.list(UserAPIKeyAuth(user_id="ana"), "proposed", BASE_URL)
        assert next(item for item in mine if item.id == proposal.id).hidden_changes == ()


@pytest.mark.asyncio
async def test_dashboard_retries_only_show_the_current_name_of_reachable_agents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent({"static_headers": {"Authorization": "fake-header"}})
        other: Final = await world.admin_agent()
        hidden: Final = await world.propose_rename(other, "proposed-other")
        deletion: Final = ProposeRequest(resource_type="agent", resource_id=agent_id)
        stale: Final = await world.propose(deletion)
        rejected: Final = await world.propose(deletion)
        await world.engine.reject(ADMIN, rejected.id, "revise", BASE_URL)
        registry: Final = AgentRegistry()
        name: Final = f"renamed-{uuid.uuid4().hex}"
        await registry.patch_agent_in_db(agent_id, {"agent_name": name}, world.client, "root")
        await registry.patch_agent_in_db(other, {"agent_name": f"other-{uuid.uuid4().hex}"}, world.client, "root")
        member: Final = UserAPIKeyAuth(
            user_id="ana",
            team_id=UI_TEAM_ID,
            user_role=LitellmUserRoles.INTERNAL_USER,
            object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="test-permission", agents=[agent_id]),
        )
        mine: Final = {item.id: item for item in await world.engine.list(member, None, BASE_URL)}
        assert mine[stale.id].out_of_date
        assert mine[stale.id].live_config == mine[rejected.id].live_config == {"agent_name": name}
        assert mine[hidden.id].live_config is None
        await registry.delete_agent_from_db(agent_id, world.client, "root")
        deleted: Final = await world.engine.list(member, None, BASE_URL)
        assert next(item for item in deleted if item.id == stale.id).live_config is None
