import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { Team } from "@/components/key_team_helpers/key_list";
import type { Agent } from "@/components/agents/types";
import * as networking from "@/components/networking";

import { jsonResponse, renderWithProviders as render } from "../../../../../tests/test-utils";
import AgentsPanel from "./AgentsPanel";

vi.mock("@/components/networking", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/components/networking")>()),
  getAgentsList: vi.fn(),
  getAgentInfo: vi.fn(),
  patchAgentCall: vi.fn(),
  deleteAgentCall: vi.fn(),
}));

const proposal = (id: string, resourceId: string, name: string) => ({
  id,
  resource_type: "agent",
  resource_id: resourceId,
  made_from: 1,
  is_create: false,
  out_of_date: false,
  status: "proposed",
  version: null,
  config: { agent_name: name },
  team_id: "team-1",
  created_by: "alice",
  decided_by: null,
  note: null,
  created_at: "2026-12-01T10:00:00Z",
  decided_at: null,
});

const platform = { team_id: "team-1", team_alias: "Platform" } as Team;

describe("AgentsPanel over HTTP", () => {
  const fetchMock = vi.fn();

  const renderPanel = (userRole: string, teams: Team[] = []) =>
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <AgentsPanel accessToken="tok" userRole={userRole} teams={teams} />
      </QueryClientProvider>,
    );
  const asked = () => waitFor(() => expect(fetchMock).toHaveBeenCalled());

  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", async (input: RequestInfo | URL) => {
      const url = new URL(input instanceof Request ? input.url : input.toString(), window.location.origin);
      if (url.pathname === "/v1/change_requests") return fetchMock();
      return jsonResponse([]);
    });
    vi.mocked(networking.getAgentsList).mockReset().mockResolvedValue({ agents: [] });
  });
  afterEach(() => vi.unstubAllGlobals());

  it.each([
    ["a 404", jsonResponse({ detail: "Not Found" }, 404)],
    ["a 500", jsonResponse({ detail: "boom" }, 500)],
  ])("hides the approver queue when the proxy answers %s", async (_name, response) => {
    fetchMock.mockResolvedValue(response);

    renderPanel("proxy_admin");

    await asked();
    await waitFor(() => expect(screen.queryByTestId("skeleton-row")).not.toBeInTheDocument());
    expect(screen.queryByText("Proposed agent changes")).not.toBeInTheDocument();
  });

  it("offers a team member with a team the proposal controls when the proxy lists their proposals", async () => {
    fetchMock.mockResolvedValue(jsonResponse([]));

    renderPanel("Internal User", [platform]);

    expect(await screen.findByRole("button", { name: "Propose New Agent" })).toBeInTheDocument();
  });

  it.each([
    ["a 404", jsonResponse({ detail: "Not Found" }, 404)],
    ["a 500", jsonResponse({ detail: "boom" }, 500)],
  ])("hides every proposal control from a team member when the proxy answers %s", async (_name, response) => {
    fetchMock.mockResolvedValue(response);

    renderPanel("Internal User", [platform]);

    await asked();
    await waitFor(() => expect(screen.queryByTestId("skeleton-row")).not.toBeInTheDocument());
    expect(screen.queryByRole("button", { name: "Propose New Agent" })).not.toBeInTheDocument();
  });

  it("shows the queue, but not what each change is, while the live agents fail to load", async () => {
    fetchMock.mockResolvedValue(jsonResponse([proposal("one", "agent-1", "refund-bot")]));
    vi.mocked(networking.getAgentsList).mockRejectedValue(new Error("agents are down"));
    vi.spyOn(console, "error").mockImplementation(() => undefined);

    renderPanel("proxy_admin");

    expect(await screen.findByText("refund-bot")).toBeInTheDocument();
    await waitFor(() => expect(networking.getAgentsList).toHaveBeenCalled());
    expect(screen.queryByText("New agent")).not.toBeInTheDocument();
    expect(screen.queryByText("Update")).not.toBeInTheDocument();
  });

  const live: Agent = {
    enabled: true,
    execution_mode: "autonomous",
    identity_managed: false,
    jwt_auth_configured: false,
    object_permission: null,
    agent_id: "agent-1",
    agent_name: "support-bot",
    agent_card_params: {
      name: "Support",
      description: "Support",
      url: "https://example.com",
      version: "1.0.0",
      skills: [],
    },
    litellm_params: { model: "gpt-4o" },
    spend: 0,
    keys: [],
  };

  const renderPendingEdit = async () => {
    const edit = proposal("one", "agent-1", "proposed-name");
    fetchMock
      .mockResolvedValueOnce(jsonResponse([edit]))
      .mockImplementation(() => jsonResponse([{ ...edit, out_of_date: true }]));
    vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [live] });
    renderPanel("Admin");
    expect(await screen.findByText("Update")).toBeInTheDocument();
    expect(screen.queryByText("Out of date")).not.toBeInTheDocument();
  };

  it("shows a pending edit as out of date after a direct admin delete", async () => {
    const user = userEvent.setup();
    await renderPendingEdit();
    vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [] });

    await user.click(await screen.findByTestId("agent-actions-agent-1"));
    await user.click(await screen.findByTestId("agent-action-delete"));
    await user.click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: "Delete" }));

    expect(await screen.findByText("Out of date")).toBeInTheDocument();
    expect(screen.getByText("Update")).toBeInTheDocument();
    expect(screen.queryByTestId("agent-actions-agent-1")).not.toBeInTheDocument();
  });

  it("refreshes the queue and live name after a direct admin edit", async () => {
    const user = userEvent.setup();
    vi.mocked(networking.getAgentInfo).mockResolvedValue(live);
    await renderPendingEdit();

    await user.click(await screen.findByText("agent-1"));
    await user.click(await screen.findByRole("tab", { name: "Settings" }));
    await user.click(await screen.findByRole("button", { name: "Edit Settings" }));
    fireEvent.change(await screen.findByLabelText("Agent Name"), { target: { value: "renamed-bot" } });
    vi.mocked(networking.getAgentsList).mockResolvedValue({ agents: [{ ...live, agent_name: "renamed-bot" }] });
    await user.click(screen.getByRole("button", { name: "Save Changes" }));
    await waitFor(() => expect(networking.patchAgentCall).toHaveBeenCalledOnce());
    await user.click(await screen.findByRole("button", { name: "Back to Agents" }));

    expect(await screen.findByText("Out of date")).toBeInTheDocument();
    expect(screen.getByText("renamed-bot")).toBeInTheDocument();
  });

  it("names a proposal for a live agent an update and one for an unknown agent a new agent", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse([
        proposal("one", "agent-1", "refund-bot"),
        { ...proposal("two", "agent-9", "invoice-bot"), made_from: 0, is_create: true },
      ]),
    );
    vi.mocked(networking.getAgentsList).mockResolvedValue({
      agents: [{ ...live, agent_name: "refund-bot" }],
    });

    renderPanel("proxy_admin");

    expect(await screen.findByText("Update")).toBeInTheDocument();
    expect(screen.getByText("New agent")).toBeInTheDocument();
  });
});
