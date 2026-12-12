import { useTerminology } from "@/contexts/TerminologyContext";
import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderTitle, PageHeaderDescription } from "@/components/shared/PageHeader";
import React, { useState, useEffect } from "react";
import { Bot, Info, Plus } from "lucide-react";
import { useTranslation } from "react-i18next";
import { type ChangeRequest, getAgentsList, deleteAgentCall } from "@/components/networking";
import AddAgentForm from "./add_agent_form";
import { isAdminRole, isProxyAdminRole, isProxyAdminTierRole } from "@/utils/roles";
import AgentInfoView from "./agent_info";
import AgentsTable from "./AgentsTable";
import AgentChangeQueue from "./AgentChangeQueue";
import { canProposeRole } from "./agent_change_requests";
import { useChangeRequests } from "@/app/(dashboard)/hooks/changeRequests/useChangeRequests";
import { toast } from "@/lib/toast";
import { Agent } from "@/components/agents/types";
import { Team } from "@/components/key_team_helpers/key_list";
import { Alert, AlertDescription, AlertTitle } from "@/components/shared/Alert";
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { diffProposal } from "./agent_change_requests";

interface AgentsPanelProps {
  accessToken: string | null;
  userRole?: string;
  userId?: string | null;
  isViewOnly?: boolean;
  teams?: Team[] | null;
}

const DEPLOY_RETRY_DELAYS_MS = [500, 1500, 3000, 5000];
const DEPLOY_WINDOW_MS = DEPLOY_RETRY_DELAYS_MS.reduce((sum, delay) => sum + delay, 0);

interface Deployment {
  proposal: ChangeRequest;
  attempt: number;
  retryAt: number;
  confirmed?: { agent: Agent | null; expiresAt: number };
}

interface AgentRefresh {
  healthCheck: boolean;
  deployments: Map<string, Deployment>;
  timer?: number;
}

interface AgentsResponse {
  agents: Agent[];
}

// The agent list overwrites is_public, so it cannot confirm the stored value.
const forListComparison = (config: Record<string, unknown>) => {
  const params = config.litellm_params;
  if (!params || typeof params !== "object" || !("is_public" in params)) return config;
  const { is_public: _visibility, ...rest } = params;
  return { ...config, litellm_params: rest };
};

// Different workers can confirm different deployments. Keep each confirmed row
// (or deletion) through the retry window, even if the next worker still lags.
const reconcileDeployments = (deployments: Map<string, Deployment>, agents: Agent[]) => {
  if (!deployments.size) return agents;
  const rows = new Map(agents.map((agent) => [agent.agent_id, agent]));
  const now = Date.now();
  const waiting = Array.from(deployments.values()).some((deployment) => !deployment.confirmed);
  for (const [id, deployment] of deployments) {
    const { confirmed, proposal } = deployment;
    const agent = rows.get(id);
    if (confirmed && !waiting && now >= confirmed.expiresAt) {
      deployments.delete(id);
    } else if (!awaitingDeployment(proposal, agent)) {
      deployment.confirmed ??= { agent: agent ?? null, expiresAt: now + DEPLOY_WINDOW_MS };
    } else if (confirmed) {
      if (confirmed.agent) rows.set(id, confirmed.agent);
      else rows.delete(id);
    }
  }
  return Array.from(rows.values());
};

const nextDeploymentRetry = (deployments: Map<string, Deployment>) => {
  const now = Date.now();
  let retryAt = Infinity;
  for (const [id, deployment] of deployments) {
    if (deployment.confirmed) continue;
    if (deployment.retryAt <= now) {
      const delay = DEPLOY_RETRY_DELAYS_MS[deployment.attempt++];
      if (delay === undefined) {
        deployments.delete(id);
        continue;
      }
      deployment.retryAt = now + delay;
    }
    retryAt = Math.min(retryAt, deployment.retryAt);
  }
  return retryAt - now;
};

const awaitingDeployment = (proposal: ChangeRequest, agent?: Agent): boolean => {
  if (proposal.config === null) return !!agent;
  if (!agent) return true;
  if (proposal.is_create) return false;
  return diffProposal(forListComparison(proposal.config), forListComparison(agent)).some(
    ({ field, hidden }) => !hidden && field !== "static_headers" && field !== "extra_headers",
  );
};

const AgentsPanel: React.FC<AgentsPanelProps> = ({ accessToken, userRole, userId, isViewOnly, teams }) => {
  const term = useTerminology();
  const { t } = useTranslation();
  const [agentsList, setAgentsList] = useState<Agent[] | null>(null);
  const [healthyAgents, setHealthyAgents] = useState<Agent[] | null>(null);
  const [openForm, setOpenForm] = useState<"create" | "propose" | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [isDeleting, setIsDeleting] = useState(false);
  const [isHealthCheckLoading, setIsHealthCheckLoading] = useState(false);
  const [agentToDelete, setAgentToDelete] = useState<{ id: string; name: string } | null>(null);
  const [selectedAgentId, setSelectedAgentId] = useState<string | null>(null);
  const [healthCheckEnabled, setHealthCheckEnabled] = useState(false);
  const activeRefresh = React.useRef<AgentRefresh | null>(null);

  const isAdmin = userRole ? isAdminRole(userRole) : false;
  const isAdminTier = isProxyAdminTierRole(userRole ?? "");
  const { proposals: queuedProposals, reload: reloadQueue } = useChangeRequests(accessToken, isAdminTier, "proposed");
  const { proposals: ownProposals, reload: reloadOwn } = useChangeRequests(accessToken, canProposeRole(userRole));
  const proposalTeams = teams ?? [];
  const canPropose = ownProposals !== null && proposalTeams.length > 0;

  useEffect(() => {
    let cancelled = false;
    const initial: AgentRefresh = { healthCheck: false, deployments: new Map() };
    activeRefresh.current = initial;
    const loadForToken = async () => {
      if (!accessToken) {
        setAgentsList([]);
        setIsLoading(false);
        return;
      }
      setIsLoading(true);
      try {
        const response: AgentsResponse = await getAgentsList(accessToken, false);
        if (activeRefresh.current === initial) {
          setAgentsList(response.agents || []);
        }
      } catch (error) {
        console.error("Error fetching agents:", error);
        if (activeRefresh.current === initial) {
          setAgentsList(null);
        }
      } finally {
        if (!cancelled) {
          setIsLoading(false);
        }
      }
    };
    loadForToken();
    return () => {
      cancelled = true;
      window.clearTimeout(activeRefresh.current?.timer);
      activeRefresh.current = null;
    };
  }, [accessToken]);

  const refetchAgents = async (healthCheck: boolean, deployed?: ChangeRequest) => {
    if (!accessToken || !activeRefresh.current) return;
    window.clearTimeout(activeRefresh.current.timer);
    const { deployments } = activeRefresh.current;
    if (deployed) deployments.set(deployed.resource_id, { proposal: deployed, attempt: 0, retryAt: 0 });
    const refresh: AgentRefresh = { healthCheck, deployments };
    activeRefresh.current = refresh;

    try {
      if (healthCheck && !queuedProposals && !deployments.size) {
        const healthy = await getAgentsList(accessToken, true);
        if (activeRefresh.current === refresh) setHealthyAgents(healthy.agents || []);
        return;
      }
      const live = await getAgentsList(accessToken, false).catch((error) => {
        console.error("Error fetching agents:", error);
        return null;
      });
      if (activeRefresh.current !== refresh) return;
      const agents = live && reconcileDeployments(deployments, live.agents);
      const retryIn = nextDeploymentRetry(deployments);
      if (Number.isFinite(retryIn)) {
        refresh.timer = window.setTimeout(() => refetchAgents(healthCheck), retryIn);
        return;
      }
      if (!agents) return;
      setAgentsList(agents);
      const healthy = healthCheck ? await getAgentsList(accessToken, true) : null;
      if (activeRefresh.current !== refresh) return;
      const healthyIds = healthy && new Set(healthy.agents.map((agent) => agent.agent_id));
      setHealthyAgents(healthyIds ? agents.filter((agent) => healthyIds.has(agent.agent_id)) : null);
    } catch (error) {
      console.error("Error fetching agents:", error);
    }
  };

  const handleHealthCheckToggle = async (checked: boolean) => {
    setHealthCheckEnabled(checked);
    setIsHealthCheckLoading(true);
    try {
      await refetchAgents(checked);
    } finally {
      setIsHealthCheckLoading(false);
    }
  };

  const formAllowed = openForm === "propose" ? canPropose : isAdmin;
  if (openForm && !formAllowed) {
    setOpenForm(null);
  }

  const handleAddAgent = () => {
    if (selectedAgentId) {
      setSelectedAgentId(null);
    }
    setOpenForm(canPropose ? "propose" : "create");
  };

  const handleDecision = (deployed?: ChangeRequest) => {
    if (!activeRefresh.current) return;
    reloadQueue();
    return refetchAgents(activeRefresh.current.healthCheck, deployed);
  };

  const handleSuccess = () => {
    reloadQueue();
    return refetchAgents(healthCheckEnabled);
  };

  const handleDeleteClick = (agentId: string, agentName: string) => {
    setAgentToDelete({ id: agentId, name: agentName });
  };

  const handleDeleteConfirm = async () => {
    if (!agentToDelete || !accessToken) return;

    setIsDeleting(true);
    try {
      await deleteAgentCall(accessToken, agentToDelete.id);
      activeRefresh.current?.deployments.delete(agentToDelete.id);
      toast.success(t("agents.panel.toasts.deleted", { name: agentToDelete.name }));
      await handleSuccess();
    } catch (error) {
      console.error("Error deleting agent:", error);
      toast.fromError(t("agents.panel.toasts.deleteFailed"));
    } finally {
      setIsDeleting(false);
      setAgentToDelete(null);
    }
  };

  const handleDeleteCancel = () => {
    setAgentToDelete(null);
  };

  return (
    <PageContent>
      <PageHeader>
        <PageHeaderTitle>
          <Bot />
          {t("agents.panel.title")}
        </PageHeaderTitle>
        <PageHeaderDescription>{term(t("agents.panel.description"))}</PageHeaderDescription>
      </PageHeader>

      <Alert>
        <Info />
        <AlertTitle>{t("agents.panel.authAlert.title")}</AlertTitle>
        <AlertDescription>{t("agents.panel.authAlert.description")}</AlertDescription>
      </Alert>

      {isAdmin && (
        <div>
          <Button onClick={handleAddAgent} disabled={!accessToken}>
            <Plus />
            {t("agents.panel.addAgent")}
          </Button>
        </div>
      )}

      {queuedProposals && !selectedAgentId && (
        <AgentChangeQueue
          proposals={queuedProposals}
          agents={agentsList}
          accessToken={accessToken}
          userId={userId}
          canDecide={isProxyAdminRole(userRole ?? "") && !isViewOnly}
          onDecided={handleDecision}
        />
      )}

      {canPropose && (
        <div>
          <Button onClick={handleAddAgent} disabled={!accessToken}>
            <Plus />
            {t("agents.panel.proposeAgent")}
          </Button>
        </div>
      )}

      {selectedAgentId ? (
        <AgentInfoView
          agentId={selectedAgentId}
          onUpdated={() => {
            activeRefresh.current?.deployments.delete(selectedAgentId);
            return handleSuccess();
          }}
          onClose={() => setSelectedAgentId(null)}
          accessToken={accessToken}
          isAdmin={isAdmin}
          canPropose={canPropose}
          teams={proposalTeams}
          onProposed={reloadOwn}
        />
      ) : (
        <AgentsTable
          agents={healthyAgents ?? agentsList ?? []}
          isLoading={isLoading}
          isAdmin={isAdmin}
          healthCheckEnabled={healthCheckEnabled}
          isHealthCheckLoading={isHealthCheckLoading}
          onHealthCheckToggle={handleHealthCheckToggle}
          onAgentClick={(id) => setSelectedAgentId(id)}
          onDeleteClick={handleDeleteClick}
        />
      )}

      {openForm && (
        <AddAgentForm
          visible
          onClose={() => setOpenForm(null)}
          accessToken={accessToken}
          onSuccess={handleSuccess}
          teams={teams}
          proposeMode={openForm === "propose"}
        />
      )}

      {agentToDelete && (
        <AlertDialog
          open
          onOpenChange={(open) => {
            if (!open) handleDeleteCancel();
          }}
        >
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle>{t("agents.panel.deleteDialog.title")}</AlertDialogTitle>
              <AlertDialogDescription>
                {t("agents.panel.deleteDialog.description", { name: agentToDelete.name })}
              </AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>{t("agents.panel.deleteDialog.cancel")}</AlertDialogCancel>
              <Button variant="destructive" onClick={handleDeleteConfirm} disabled={isDeleting}>
                {t("agents.panel.deleteDialog.confirm")}
              </Button>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
      )}
    </PageContent>
  );
};

export default function SessionAgentsPanel(props: AgentsPanelProps) {
  return <AgentsPanel key={props.accessToken} {...props} />;
}
