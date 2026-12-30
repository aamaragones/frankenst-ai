"""Dispatch one inspection per roster slot and publish a single ordered report."""

from typing import Any

from langgraph.graph import END, START

from core_ai_examples.components.edges.evaluators.dispatch_team import DispatchTeam
from core_ai_examples.components.nodes.enhancers.inspect_member import InspectMember
from core_ai_examples.components.nodes.enhancers.report_team import ReportTeam
from core_ai_examples.config.settings import get_settings
from core_ai_examples.schemas.stategraph.team_scout import Inspection
from core_ai_examples.utils.config_loader import load_node_registry
from frankstate.entity.edge import ConditionalEdge, SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import SimpleNode


class TeamScoutLayout(GraphLayout):
    """Collect concurrent inspection results through the ScoutState reducer."""

    CONFIG_NODES: dict[str, dict[str, Any]]

    def build_runtime(self) -> dict[str, Any]:
        return {
            "CONFIG_NODES": load_node_registry(get_settings().config_nodes_file_path)
        }

    def layout(self) -> None:
        worker = self.CONFIG_NODES["TEAM_INSPECT"]
        report = self.CONFIG_NODES["TEAM_REPORT"]
        self.inspect = SimpleNode(
            InspectMember(),
            worker["name"],
            input_schema=Inspection,
            metadata=worker["metadata"],
        )
        self.report = SimpleNode(
            ReportTeam(), report["name"], metadata=report["metadata"]
        )
        self.dispatch = ConditionalEdge(
            source=START,
            evaluator=DispatchTeam(worker=self.inspect.name, empty=self.report.name),
            path_map=[self.inspect.name, self.report.name],
        )
        self.collect = SimpleEdge(self.inspect.name, self.report.name)
        self.end = SimpleEdge(self.report.name, END)
