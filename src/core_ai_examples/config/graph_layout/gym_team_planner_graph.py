"""Map candidate slots to matchup scores and publish a ranked team."""

from typing import Any

from langgraph.graph import END, START

from core_ai_examples.components.edges.evaluators.dispatch_matchups import (
    DispatchMatchups,
)
from core_ai_examples.components.nodes.enhancers.inspect_member import InspectMember
from core_ai_examples.components.nodes.enhancers.score_matchup import ScoreMatchup
from core_ai_examples.components.nodes.enhancers.select_team import SelectTeam
from core_ai_examples.config.settings import get_settings
from core_ai_examples.schemas.payloads.matchup import Matchup
from core_ai_examples.utils.config_loader import load_node_registry
from frankstate.entity.edge import ConditionalEdge, SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import SimpleNode


class GymTeamPlannerLayout(GraphLayout):
    """Score each slot independently and select once after the map round."""

    CONFIG_NODES: dict[str, dict[str, Any]]

    def build_runtime(self) -> dict[str, Any]:
        return {
            "CONFIG_NODES": load_node_registry(get_settings().config_nodes_file_path)
        }

    def layout(self) -> None:
        score = self.CONFIG_NODES["GYM_SCORE"]
        select = self.CONFIG_NODES["GYM_SELECT"]
        self.score = SimpleNode(
            ScoreMatchup(inspector=InspectMember()),
            score["name"],
            input_schema=Matchup,
            metadata=score["metadata"],
        )
        self.select = SimpleNode(
            SelectTeam(limit=3), select["name"], metadata=select["metadata"]
        )
        self.dispatch = ConditionalEdge(
            source=START,
            evaluator=DispatchMatchups(worker=self.score.name, empty=self.select.name),
            path_map=[self.score.name, self.select.name],
        )
        self.collect = SimpleEdge(self.score.name, self.select.name)
        self.end = SimpleEdge(self.select.name, END)
