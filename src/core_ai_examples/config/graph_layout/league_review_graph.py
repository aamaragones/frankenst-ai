"""Publish a league roster using the compiled gym planner."""

from typing import Any

from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph

from core_ai_examples.components.nodes.enhancers.publish_roster import PublishRoster
from core_ai_examples.config.graph_layout.gym_team_planner_graph import (
    GymTeamPlannerLayout,
)
from core_ai_examples.config.settings import get_settings
from core_ai_examples.schemas.stategraph.gym_team_planner import (
    GymRequest,
    PlannerState,
    PlanOutput,
)
from core_ai_examples.utils.config_loader import load_node_registry
from frankstate import WorkflowBuilder
from frankstate.entity.edge import SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import NativeNode, SimpleNode


class LeagueReviewLayout(GraphLayout):
    """Share the selected plan with the parent and keep scores in the child."""

    PLANNER: Runnable[GymRequest, PlanOutput]
    CONFIG_NODES: dict[str, dict[str, Any]]

    def build_runtime(self) -> dict[str, Any]:
        return {
            "CONFIG_NODES": load_node_registry(get_settings().config_nodes_file_path),
            "PLANNER": WorkflowBuilder(
                layout=GymTeamPlannerLayout,
                workflow=StateGraph(
                    PlannerState, input_schema=GymRequest, output_schema=PlanOutput
                ),
            ).compile(),
        }

    def layout(self) -> None:
        planner = self.CONFIG_NODES["LEAGUE_PLANNER"]
        publish = self.CONFIG_NODES["LEAGUE_PUBLISH"]
        self.planner = NativeNode(
            planner["name"], self.PLANNER, metadata=planner["metadata"]
        )
        self.publish = SimpleNode(
            PublishRoster(), publish["name"], metadata=publish["metadata"]
        )
        self.start = SimpleEdge(START, self.planner.name)
        self.review = SimpleEdge(self.planner.name, self.publish.name)
        self.end = SimpleEdge(self.publish.name, END)
