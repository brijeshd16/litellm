import uuid
from typing import Final

import pytest
from pydantic import TypeAdapter

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from tests.integration.management._change_request_routed_world import new_agent, routed_world

MEMBERS: Final = [{"user_id": "ana", "role": "user"}]
ADMIN: Final = UserAPIKeyAuth(user_id="root", user_role=LitellmUserRoles.PROXY_ADMIN)


@pytest.mark.asyncio
async def test_each_route_answers_with_the_engines_result_or_its_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    change: Final = new_agent("cr-routes")
    proposal: Final = {"resource_type": "agent", "change": change}
    async with routed_world(monkeypatch) as world:
        team: Final = await world.team(MEMBERS)
        ana: Final = UserAPIKeyAuth(user_id="ana", team_id=team, user_role=LitellmUserRoles.INTERNAL_USER)
        async with world.signed_in(ana) as as_ana, world.signed_in(ADMIN) as as_admin:
            first: Final = await as_ana.post("/v1/change_requests", json=proposal)
            second: Final = await as_ana.post("/v1/change_requests", json=proposal)
            pending_path: Final = f"/v1/change_requests/{second.json()['id']}"
            for flag in (0, 1, 0.0, 1.0, "0", "1", "false", "true", "off", "on", None):
                invalid = await as_admin.post(f"{pending_path}/decide", json={"deploy": flag})
                assert invalid.status_code == 422, repr(flag)
                pending = await as_ana.get(pending_path)
                assert (pending.status_code, pending.json()) == (200, second.json())
            read: Final = await as_ana.get(f"/v1/change_requests/{first.json()['id']}")
            withdrawn: Final = await as_ana.post(f"/v1/change_requests/{first.json()['id']}/withdraw")
            rejected: Final = await as_admin.post(
                f"/v1/change_requests/{second.json()['id']}/decide", json={"deploy": False, "note": "not now"}
            )
            decided_twice: Final = await as_admin.post(
                f"/v1/change_requests/{second.json()['id']}/decide", json={"deploy": False}
            )
            third: Final = await as_ana.post("/v1/change_requests", json=proposal)
            deployed: Final = await as_admin.post(
                f"/v1/change_requests/{third.json()['id']}/decide", json={"deploy": True, "note": "approved"}
            )
            deployed_twice: Final = await as_admin.post(
                f"/v1/change_requests/{third.json()['id']}/decide", json={"deploy": True}
            )
            listed: Final = await as_ana.get("/v1/change_requests", params={"status": "withdrawn"})
            missing: Final = await as_ana.get(f"/v1/change_requests/{uuid.uuid4()}")

    assert (first.status_code, first.json()["status"], first.json()["created_by"]) == (200, "proposed", "ana")
    assert (read.status_code, read.json()) == (200, first.json())
    assert listed.status_code == 200
    rows: Final = TypeAdapter(list[dict[str, object]]).validate_json(listed.content)
    assert [row["id"] for row in rows if row["team_id"] == team] == [first.json()["id"]]
    assert (withdrawn.status_code, withdrawn.json()["status"]) == (200, "withdrawn")
    assert (rejected.status_code, rejected.json()["status"], rejected.json()["note"]) == (200, "rejected", "not now")
    assert decided_twice.status_code == 409
    assert (deployed.status_code, deployed.json()["status"], deployed.json()["version"]) == (200, "deployed", 1)
    assert deployed_twice.status_code == 409
    assert deployed.json()["note"] == "approved"
    assert missing.status_code == 404
