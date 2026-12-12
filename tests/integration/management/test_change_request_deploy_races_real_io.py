import asyncio
import os
import uuid
from collections.abc import Sequence
from typing import Final, Literal
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from fastapi import HTTPException, Request
from hypothesis import given, settings
from hypothesis import strategies as st

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_endpoints import agent_registry, endpoints
from litellm.proxy.agent_endpoints.agent_registry import AgentDeploy, AgentRegistry
from litellm.proxy.change_requests.types import Proposal, ProposeRequest, Refusal, SnapshotConfig
from litellm.proxy.db.prisma_client import PrismaWrapper
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper
from litellm.types.agents import AgentConfig
from tests.integration._support.database import read_rows, write_rows
from tests.integration.management._change_request_world import ADMIN, BASE_URL, agent_rows, isolated_world, versions_of


@pytest.mark.asyncio
async def test_admin_can_reuse_an_approved_delete_name_while_peer_and_replica_still_list_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    peer: Final = AgentRegistry()
    monkeypatch.setattr(endpoints, "AGENT_REGISTRY", peer)
    request: Final = Request({"type": "http", "method": "POST", "path": "/v1/agents", "headers": []})
    name: Final = f"fake-agent-{uuid.uuid4()}"
    async with isolated_world(monkeypatch) as world:
        other: Final = await endpoints.create_agent({"agent_name": f"{name}-other"}, request, ADMIN)
        world.track_agent(other.agent_id)
        old: Final = await endpoints.create_agent({"agent_name": name}, request, ADMIN)
        world.track_agent(old.agent_id)
        deletion: Final = await world.propose(
            ProposeRequest(resource_type="agent", resource_id=old.agent_id, change=None)
        )
        async with world.client.tx() as replica:
            await replica.execute_raw("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            assert await replica.litellm_agentstable.find_unique(where={"agent_name": name}) is not None
            await world.deployed(deletion)
            assert peer.get_agent_by_name(name) is not None
            with monkeypatch.context() as context:
                context.setattr(
                    world.client, "db", RoutingPrismaWrapper(world.client.writer_db, PrismaWrapper(replica))
                )
                new: Final = await endpoints.create_agent({"agent_name": name}, request, ADMIN)
                world.track_agent(new.agent_id)
        assert agent_rows(old.agent_id) == []
        assert agent_rows(new.agent_id)[0]["agent_name"] == name
        assert [agent.agent_id for agent in peer.get_agent_list([name])] == [new.agent_id]
        assert peer.get_agent_by_id(old.agent_id) is None
        assert peer.get_agent_by_id(other.agent_id) == other


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["yaml", "shadowed_yaml", "database"])
async def test_admin_cannot_replace_a_configured_name_or_its_new_database_owner(
    monkeypatch: pytest.MonkeyPatch, owner: str
) -> None:
    peer: Final = AgentRegistry()
    monkeypatch.setattr(endpoints, "AGENT_REGISTRY", peer)
    request: Final = Request({"type": "http", "method": "POST", "path": "/v1/agents", "headers": []})
    name: Final = f"fake-agent-{uuid.uuid4()}"
    config: Final[AgentConfig] = {"agent_name": name, "agent_card_params": {"url": "http://fake-agent.invalid/a2a"}}
    async with isolated_world(monkeypatch) as world:
        if owner == "database":
            old: Final = await endpoints.create_agent({"agent_name": name}, request, ADMIN)
            world.track_agent(old.agent_id)
            await world.deployed(await world.propose_rename(old.agent_id, f"{name}-renamed"))
            expected = [await world.admin_agent(config)]
            assert peer.get_agent_by_name(name) == old
        else:
            peer.load_agents_from_config([config])
            if owner == "shadowed_yaml":
                peer.deregister_agent(name)
            expected = []
        before: Final = peer.get_agent_list()
        with pytest.raises(HTTPException) as conflict:
            await endpoints.create_agent({"agent_name": name}, request, ADMIN)
        assert conflict.value.status_code == 400
        assert peer.get_agent_list() == before
        assert [
            row["agent_id"]
            for row in read_rows('SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_name = %s', (name,))
        ] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["create", "rename", "delete"])
async def test_a_deploy_on_a_read_only_writer_can_be_retried(monkeypatch: pytest.MonkeyPatch, action: str) -> None:
    database_url: Final = os.environ["DATABASE_URL"]
    parts: Final = urlsplit(database_url)
    query: Final = "&".join(filter(None, (parts.query, "connection_limit=1")))
    monkeypatch.setenv("DATABASE_URL", urlunsplit(parts._replace(query=query)))
    async with isolated_world(monkeypatch) as world:
        monkeypatch.setenv("DATABASE_URL", database_url)
        if action == "create":
            proposal = await world.propose_create(await world.team())
        else:
            agent_id: Final = await world.admin_agent()
            change: Final = {"agent_name": f"renamed-{agent_id}"} if action == "rename" else None
            proposal = await world.propose(ProposeRequest(resource_type="agent", resource_id=agent_id, change=change))
        before: Final = (agent_rows(proposal.resource_id), versions_of(proposal.resource_id))
        await world.client.writer_db.execute_raw("SET default_transaction_read_only = on")
        result: Final = await world.deploy(proposal)
        assert result == Refusal(status_code=503, detail="The change request database is read-only")
        assert (agent_rows(proposal.resource_id), versions_of(proposal.resource_id)) == before
        await world.client.writer_db.execute_raw("RESET default_transaction_read_only")
        assert (await world.deployed(proposal)).status == "deployed"


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["create", "rename", "delete"])
async def test_a_deploy_answers_with_the_committed_version_even_if_history_is_then_locked(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    from prisma.client import TransactionManager

    database_url: Final = os.environ["DATABASE_URL"]
    parts: Final = urlsplit(database_url)
    query: Final = "&".join(filter(None, (parts.query, "connection_limit=1")))
    monkeypatch.setenv("DATABASE_URL", urlunsplit(parts._replace(query=query)))
    async with isolated_world(monkeypatch) as world:
        monkeypatch.setenv("DATABASE_URL", database_url)
        if action == "create":
            proposal = await world.propose_create(await world.team())
        else:
            agent_id: Final = await world.admin_agent()
            change: Final = {"agent_name": f"renamed-{agent_id}"} if action == "rename" else None
            proposal = await world.propose(ProposeRequest(resource_type="agent", resource_id=agent_id, change=change))
        await world.client.writer_db.execute_raw("SET lock_timeout = '200ms'")
        with psycopg.connect(database_url) as holder, monkeypatch.context() as patch:
            commit: Final = TransactionManager.commit
            _ = holder.execute("SET LOCAL lock_timeout = '5s'")

            async def commit_then_lock(tx: TransactionManager) -> None:
                await commit(tx)
                _ = holder.execute('LOCK TABLE "LiteLLM_ResourceVersion" IN ACCESS EXCLUSIVE MODE')

            patch.setattr(TransactionManager, "commit", commit_then_lock)
            answer: Final = await world.engine.deploy(ADMIN, proposal.id, BASE_URL, note="")
        stored: Final = await world.engine.get(ADMIN, proposal.id, BASE_URL)
        retry: Final = await world.deploy(proposal)
    assert isinstance(stored, Proposal) and stored.status == "deployed"
    assert (stored.version, stored.note) == (proposal.made_from + 1, "")
    assert isinstance(retry, Refusal) and retry.status_code == 409
    assert answer == stored


@pytest.mark.asyncio
async def test_a_deploy_diffs_against_the_writer_when_the_replica_still_has_the_proposed_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        async with world.client.tx() as replica:
            await replica.execute_raw("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            old: Final = await replica.litellm_agentstable.find_unique(where={"agent_id": agent_id})
            assert old is not None
            await AgentRegistry().patch_agent_in_db(
                agent_id, {"agent_name": f"other-{agent_id}", "tpm_limit": 42}, world.client, "root"
            )
            rename: Final = await world.propose_rename(agent_id, old.agent_name)
            with monkeypatch.context() as context:
                routed: Final = RoutingPrismaWrapper(world.client.writer_db, PrismaWrapper(replica))
                context.setattr(world.client, "db", routed)
                deployed: Final = await world.deployed(rename)
        written: Final = agent_rows(agent_id)
        listed: Final = agent_registry.global_agent_registry.get_agent_by_id(agent_id)
    assert (written[0]["agent_name"], written[0]["version"]) == (old.agent_name, 3)
    assert listed is not None and listed.tpm_limit == 42
    assert deployed.config is not None
    assert deployed.config["agent_name"] == old.agent_name


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [None, {"agent_name": "renamed"}], ids=["delete", "update"])
async def test_a_deploy_over_an_agent_this_release_cannot_read_is_refused_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
    change: SnapshotConfig | None,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        proposal: Final = await world.propose(
            ProposeRequest(resource_type="agent", resource_id=agent_id, change=change)
        )
        write_rows(
            'UPDATE "LiteLLM_AgentsTable" SET execution_mode = %s WHERE agent_id = %s',
            ("an-execution-mode-from-a-newer-release", agent_id),
        )
        result: Final = await world.deploy(proposal)
        written: Final = agent_rows(agent_id)
        versions: Final = versions_of(agent_id)
    assert isinstance(result, Refusal)
    assert result.status_code == 409
    assert len(written) == 1
    assert [version[:2] for version in versions] == [(1, "deployed"), (None, "proposed")]


class ReloadLock(asyncio.Lock):
    def __init__(self) -> None:
        super().__init__()
        self.ready = asyncio.Event()

    async def acquire(self) -> Literal[True]:
        if self.locked():
            self.ready.set()
        return await super().acquire()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
async def test_an_older_reload_cannot_undo_a_direct_admin_write(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    lock: Final = ReloadLock()
    monkeypatch.setattr(agent_registry, "AGENT_RECONCILE_LOCK", lock)
    registry: Final = agent_registry.global_agent_registry
    request: Final = Request({"type": "http", "method": method, "path": "/v1/agents", "headers": []})
    name: Final = f"fake-agent-{uuid.uuid4()}"
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent({"agent_name": name})
        await registry.apply_deploy(agent_id, world.client)
        new_name: Final = f"{name}-updated"

        async def write() -> str:
            if method == "POST":
                created: Final = await endpoints.create_agent({"agent_name": new_name}, request, ADMIN)
                world.track_agent(created.agent_id)
                return created.agent_id
            if method == "PUT":
                await endpoints.update_agent(agent_id, {"agent_name": new_name}, request, ADMIN)
            elif method == "PATCH":
                await endpoints.patch_agent(agent_id, {"agent_name": new_name}, request, ADMIN)
            else:
                await endpoints.delete_agent(agent_id, ADMIN)
            return agent_id

        async with lock:
            before: Final = await registry.get_all_agents_from_db(world.client)
            writing: Final = asyncio.create_task(write())
            writing.add_done_callback(lambda _: lock.ready.set())
            await asyncio.wait_for(lock.ready.wait(), timeout=20)
            registry.load_agents_from_db_and_config(db_agents=before)
        written: Final = await writing
        listed: Final = [(a.agent_id, a.agent_name) for a in registry.get_agent_list([name, new_name])]
        expected: Final = [(written, new_name)] if method != "DELETE" else []
        if method == "POST":
            expected.append((agent_id, name))
        assert sorted(listed) == sorted(expected)
        assert registry.db_agent_names.intersection((name, new_name)) == {n for _, n in expected}


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["create", "rename", "delete"])
async def test_a_reload_that_read_the_agents_before_a_deploy_committed_cannot_undo_it(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    lock: Final = ReloadLock()
    monkeypatch.setattr(agent_registry, "AGENT_RECONCILE_LOCK", lock)
    registry: Final = agent_registry.global_agent_registry
    async with isolated_world(monkeypatch) as world:
        if action == "create":
            proposal = await world.propose_create(await world.team())
        else:
            agent_id: Final = await world.admin_agent()
            change: Final = {"agent_name": f"renamed-{agent_id}"} if action == "rename" else None
            proposal = await world.propose(ProposeRequest(resource_type="agent", resource_id=agent_id, change=change))
        async with lock:
            before: Final = await registry.get_all_agents_from_db(world.client)
            deploying: Final = asyncio.create_task(world.deployed(proposal))
            deploying.add_done_callback(lambda _: lock.ready.set())
            await asyncio.wait_for(lock.ready.wait(), timeout=20)
            committed: Final = {row["agent_name"] for row in agent_rows(proposal.resource_id)}
            registry.load_agents_from_db_and_config(db_agents=before)
        await deploying
    stale: Final = {row["agent_name"] for row in before if row["agent_id"] == proposal.resource_id} - committed
    listed: Final = {agent.agent_name for agent in registry.agent_list if agent.agent_id == proposal.resource_id}
    assert listed == committed
    assert not stale & registry.db_agent_names
    assert listed <= registry.db_agent_names
    assert all(registry.get_agent_by_name(name) == registry.get_agent_by_id(proposal.resource_id) for name in listed)


class DelayFirstPublication(asyncio.Lock):
    def __init__(self) -> None:
        super().__init__()
        self.committed = asyncio.Event()
        self.resume = asyncio.Event()

    async def acquire(self) -> Literal[True]:
        if not self.committed.is_set():
            self.committed.set()
            await self.resume.wait()
        return await super().acquire()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["POST", "PATCH"])
@pytest.mark.parametrize("approved", [False, True], ids=["direct", "approved"])
async def test_a_late_uncached_write_cannot_republish_a_deleted_agent(
    monkeypatch: pytest.MonkeyPatch, approved: bool, method: str
) -> None:
    lock: Final = DelayFirstPublication()
    registry: Final = agent_registry.global_agent_registry
    request: Final = Request({"type": "http", "method": method, "path": "/v1/agents", "headers": []})
    async with isolated_world(monkeypatch) as world:
        name: Final = f"fake-cold-{uuid.uuid4()}"
        monkeypatch.setattr(agent_registry, "AGENT_RECONCILE_LOCK", lock)
        if method == "PATCH":
            patched: Final = await world.admin_agent({"agent_name": name, "agent_card_params": {}})
            delayed = asyncio.create_task(endpoints.patch_agent(patched, {"tpm_limit": 7}, request, ADMIN))
        else:
            delayed = asyncio.create_task(
                endpoints.create_agent({"agent_name": name, "agent_card_params": {}}, request, ADMIN)
            )
        try:
            await asyncio.wait_for(lock.committed.wait(), timeout=20)
            (row,) = read_rows('SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_name = %s', (name,))
            agent_id: Final = row["agent_id"]
            assert isinstance(agent_id, str)
            world.track_agent(agent_id)
            assert registry.get_agent_by_id(agent_id) is None
            if approved:
                await world.deployed(
                    await world.propose(ProposeRequest(resource_type="agent", resource_id=agent_id, change=None))
                )
            else:
                await endpoints.delete_agent(agent_id, ADMIN)
        finally:
            lock.resume.set()
            await delayed
        assert agent_rows(agent_id) == []
        assert registry.get_agent_by_id(agent_id) is None
        assert registry.get_agent_list([name]) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("delete", [False, True], ids=["rename", "delete"])
async def test_a_late_rename_cannot_undo_a_later_deploy_or_evict_the_new_owner_of_its_name(
    monkeypatch: pytest.MonkeyPatch, delete: bool
) -> None:
    lock: Final = DelayFirstPublication()
    registry: Final = agent_registry.global_agent_registry
    async with isolated_world(monkeypatch) as world:
        team: Final = await world.team()
        original: Final = await world.deployed(await world.propose_create(team))
        agent_id: Final = original.resource_id
        name: Final = f"renamed-{agent_id}"
        rename: Final = await world.propose_rename(agent_id, name)
        monkeypatch.setattr(agent_registry, "AGENT_RECONCILE_LOCK", lock)
        delayed: Final = asyncio.create_task(world.deployed(rename))
        try:
            await asyncio.wait_for(lock.committed.wait(), timeout=20)
            assert agent_rows(agent_id)[0]["agent_name"] == name
            change: Final = None if delete else {"agent_name": f"latest-{agent_id}"}
            later: Final = await world.propose(
                ProposeRequest(resource_type="agent", resource_id=agent_id, change=change)
            )
            await world.deployed(later)
            owner: Final = await world.deployed(await world.propose_create(team, name))
        finally:
            lock.resume.set()
            await delayed
        expected: Final = [] if delete else [(f"latest-{agent_id}", agent_id)]
        assert [(row["agent_name"], agent_id) for row in agent_rows(agent_id)] == expected
        assert agent_rows(owner.resource_id)[0]["agent_name"] == name
        assert [a.agent_id for a in registry.get_agent_list([name])] == [owner.resource_id]
        listed: Final = sorted((a.agent_name, a.agent_id) for a in registry.get_agent_list())
        assert listed == sorted([*expected, (name, owner.resource_id)])
        assert registry.db_agent_names == {agent_name for agent_name, _ in listed}


@pytest.mark.asyncio
async def test_two_deploys_of_one_delete_at_once_land_it_once(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        delete: Final = await world.propose(ProposeRequest(resource_type="agent", resource_id=agent_id, change=None))
        results: Final = await asyncio.gather(world.deploy(delete), world.deploy(delete))
        written: Final = agent_rows(agent_id)
        versions: Final = versions_of(agent_id)
    assert sorted(type(result).__name__ for result in results) == ["Proposal", "Refusal"]
    assert [result.status_code for result in results if isinstance(result, Refusal)] == [409]
    assert written == []
    assert [version[:2] for version in versions] == [(1, "deployed"), (2, "deployed")]


@pytest.mark.asyncio
async def test_two_deploys_of_one_create_at_once_land_it_once(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        create: Final = await world.propose_create(await world.team())
        results: Final = await asyncio.gather(world.deploy(create), world.deploy(create))
        written: Final = agent_rows(create.resource_id)
        versions: Final = versions_of(create.resource_id)
    assert sorted(type(result).__name__ for result in results) == ["Proposal", "Refusal"]
    assert [result.status_code for result in results if isinstance(result, Refusal)] == [409]
    assert [row["version"] for row in written] == [1]
    assert [version[:2] for version in versions] == [(1, "deployed")]


@pytest.mark.asyncio
async def test_a_deploy_racing_an_admin_delete_never_fails_with_anything_but_a_409(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        rename: Final = await world.propose_rename(agent_id, f"raced-{uuid.uuid4().hex}")
        deployed, _ = await asyncio.gather(
            world.deploy(rename), AgentRegistry().delete_agent_from_db(agent_id, world.client, deleted_by="other-admin")
        )
        written: Final = agent_rows(agent_id)
    assert written == []
    assert isinstance(deployed, Proposal) or (isinstance(deployed, Refusal) and deployed.status_code == 409)


@pytest.mark.asyncio
async def test_a_writer_deploying_for_an_agent_that_is_gone_answers_409_and_an_admin_write_keeps_its_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing: Final = f"cr-missing-{uuid.uuid4().hex}"
    deploy: Final = AgentDeploy(f"cr-proposal-{uuid.uuid4().hex}")
    async with isolated_world(monkeypatch) as world:
        registry: Final = AgentRegistry()
        with pytest.raises(HTTPException) as on_patch:
            await registry.patch_agent_in_db(missing, {"tpm_limit": 1}, world.client, "root", deploy)
        with pytest.raises(HTTPException) as on_delete:
            await registry.delete_agent_from_db(missing, world.client, "root", deploy)
        with pytest.raises(ValueError, match="Agent not found, passed agent_id="):
            await registry.delete_agent_from_db(missing, world.client, "root")
        with pytest.raises(Exception, match="not found") as on_admin_patch:
            await registry.patch_agent_in_db(missing, {"tpm_limit": 1}, world.client, "root")
    assert (on_patch.value.status_code, on_delete.value.status_code) == (409, 409)
    assert not isinstance(on_admin_patch.value, HTTPException)


@pytest.mark.asyncio
async def test_admin_patch_queued_behind_a_deploy_publishes_the_limit_once_under_the_new_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry: Final = agent_registry.global_agent_registry
    request: Final = Request({"type": "http", "method": "PATCH", "path": "/v1/agents", "headers": []})
    async with isolated_world(monkeypatch) as world:
        name: Final = f"fake-agent-{uuid.uuid4()}"
        agent_id: Final = await world.admin_agent({"agent_name": name, "agent_card_params": {}})
        await registry.apply_deploy(agent_id, world.client)
        renamed: Final = f"{name}-updated"
        proposal: Final = await world.propose_rename(agent_id, renamed)
        # Queue a second lock between the writes so the rename publishes before PATCH can commit.
        sql: Final = 'SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s FOR UPDATE'
        async with await psycopg.AsyncConnection.connect(os.environ["DATABASE_URL"]) as barrier:
            with psycopg.connect(os.environ["DATABASE_URL"]) as lock:
                lock.execute(sql, (agent_id,))
                deploying: Final = asyncio.create_task(world.deployed(proposal))
                deploy_pid: Final = await _until_a_query_waits_on(lock.info.backend_pid)
                holding: Final = asyncio.create_task(barrier.execute(sql, (agent_id,)))
                await _until_a_query_waits_on(deploy_pid)
                updating: Final = asyncio.create_task(endpoints.patch_agent(agent_id, {"tpm_limit": 7}, request, ADMIN))
                await _until_a_query_waits_on(barrier.info.backend_pid)
            await holding
            await deploying
            owner: Final = await world.admin_agent({"agent_name": name, "agent_card_params": {}})
            await registry.apply_deploy(owner, world.client)
        patched: Final = await updating
        assert (patched.agent_name, patched.tpm_limit) == (renamed, 7)
        assert [(r["agent_name"], r["version"], r["tpm_limit"]) for r in agent_rows(agent_id)] == [(renamed, 3, 7)]
        assert [a.agent_id for a in registry.get_agent_list([name])] == [owner]
        assert [(a.agent_id, a.tpm_limit) for a in registry.get_agent_list([renamed])] == [(agent_id, 7)]


async def _until_a_query_waits_on(writer_pid: int) -> int:
    for _ in range(200):
        waiting = read_rows(
            "SELECT pid FROM pg_stat_activity WHERE %s::integer = ANY(pg_blocking_pids(pid))",
            (str(writer_pid),),
        )
        if waiting:
            return int(str(waiting[0]["pid"]))
        await asyncio.sleep(0.05)
    raise AssertionError("no query waited on the open write")


@pytest.mark.asyncio
@pytest.mark.parametrize("delete", [False, True])
async def test_rejection_while_deploy_waits_for_the_agent_rolls_back_the_write(
    monkeypatch: pytest.MonkeyPatch, delete: bool
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        before: Final = agent_rows(agent_id)
        change: Final = None if delete else {"agent_name": f"rename-{agent_id}"}
        proposal: Final = await world.propose(
            ProposeRequest(resource_type="agent", resource_id=agent_id, change=change)
        )
        with psycopg.connect(os.environ["DATABASE_URL"]) as lock:
            lock.execute('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s FOR UPDATE', (agent_id,))
            deploying: Final = asyncio.create_task(world.deploy(proposal))
            await _until_a_query_waits_on(lock.info.backend_pid)
            rejected: Final = await world.engine.reject(ADMIN, proposal.id, "too late", BASE_URL)
        result: Final = await deploying
        assert isinstance(rejected, Proposal) and rejected.status == "rejected"
        assert isinstance(result, Refusal) and result.status_code == 409
        assert agent_rows(agent_id) == before
        assert [v[:2] for v in versions_of(agent_id)] == [(1, "deployed"), (None, "rejected")]


@pytest.mark.asyncio
@settings(max_examples=20, deadline=None)
@given(st.lists(st.sampled_from(("edit", "reject", "withdraw", "race", "deploy", "delete")), min_size=2, max_size=7))
async def test_only_winning_writes_advance_the_agent_and_its_history(actions: Sequence[str]) -> None:
    with pytest.MonkeyPatch.context() as patch:
        async with isolated_world(patch) as world:
            team: Final = await world.team()
            create: Final = await world.propose_create(team)
            await world.deployed(create)
            agent: Final = create.resource_id
            proposer: Final = UserAPIKeyAuth(user_id="ana", team_id=team)
            for step, action in enumerate(actions):
                version = 1 + sum(a not in ("reject", "withdraw") for a in actions[: step + 1])
                name = agent_rows(agent)[0]["agent_name"]
                target = f"rename-{agent}-{step}"
                proposal = await world.propose_rename(agent, target)
                if action == "edit":
                    name = f"admin-{agent}-{step}"
                    await AgentRegistry().patch_agent_in_db(agent, {"agent_name": name}, world.client, "root")
                elif action == "reject":
                    rejected = await world.engine.reject(ADMIN, proposal.id, None, BASE_URL)
                    assert isinstance(rejected, Proposal) and rejected.status == "rejected"
                elif action == "withdraw":
                    withdrawn = await world.engine.withdraw(proposer, proposal.id, BASE_URL)
                    assert isinstance(withdrawn, Proposal) and withdrawn.status == "withdrawn"
                elif action == "delete":
                    await AgentRegistry().delete_agent_from_db(agent, world.client, "root")
                elif action == "race":
                    rival = await world.propose_rename(agent, f"rival-{agent}-{step}")
                    results = await asyncio.gather(world.deploy(proposal), world.deploy(rival))
                    (winner,) = [result for result in results if isinstance(result, Proposal)]
                    assert [result.status_code for result in results if isinstance(result, Refusal)] == [409]
                    name = target if winner.id == proposal.id else f"rival-{agent}-{step}"
                else:
                    await world.deployed(proposal)
                    name = target
                retry = await world.deploy(proposal)
                assert isinstance(retry, Refusal) and retry.status_code == 409
                history = versions_of(agent)
                assert [v[0] for v in history if v[1] == "deployed"] == list(range(1, version + 1))
                if action == "delete":
                    assert agent_rows(agent) == []
                    break
                (row,) = agent_rows(agent)
                assert (row["version"], row["agent_name"]) == (version, name)
