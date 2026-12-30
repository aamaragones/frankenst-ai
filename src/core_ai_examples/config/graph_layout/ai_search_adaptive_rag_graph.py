"""Adaptive RAG layout backed by Azure AI Search."""

from typing import Any

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from langgraph.graph import END, START
from langgraph.types import RetryPolicy

from core_ai_examples.components.edges.evaluators.grade_rewrite_generate import (
    GradeRewriteGenerate,
)
from core_ai_examples.components.nodes.enhancers.generate_answer_ainvoke import (
    GenerateAnswerAsyncInvoke,
)
from core_ai_examples.components.nodes.enhancers.report_missing_evidence import (
    ReportMissingEvidence,
)
from core_ai_examples.components.nodes.enhancers.retrieve_context_ai_search import (
    RetrieveContextAISearch,
)
from core_ai_examples.components.nodes.enhancers.rewrite_question_ainvoke import (
    RewriteQuestionAsyncInvoke,
)
from core_ai_examples.components.retrievers.ai_search_multivector_retriever.ai_search_multivector_retriever import (
    AISearchMultiVectorRetriever,
)
from core_ai_examples.components.runnables.multimodal_generation.multimodal_generation import (
    MultimodalGeneration,
)
from core_ai_examples.components.runnables.rewrite_question.rewrite_question import (
    RewriteQuestion,
)
from core_ai_examples.components.runnables.structured_grade_document.structured_grade_document import (
    StructuredGradeDocument,
)
from core_ai_examples.config.settings import get_settings
from core_ai_examples.schemas.structured_output.grade_documents import GradeDocuments
from core_ai_examples.services.llm.llm_services import LLMServices
from core_ai_examples.utils.ai_search_retry import is_transient_search_error
from core_ai_examples.utils.config_loader import load_node_registry
from frankstate.entity.edge import ConditionalEdge, SimpleEdge
from frankstate.entity.graph_layout import GraphLayout
from frankstate.entity.node import SimpleNode


class AISearchAdaptiveRAGLayout(GraphLayout):
    """Adaptive RAG layout backed by Azure AI Search.

    State expectations:
        - Uses `RAGState` or a compatible schema with `messages`, `question`,
          `context`, `generation` and `iterations`.

    Flow:
        START -> Retriever -> (Generation | Rewrite | NoEvidence)
        Rewrite -> Retriever
        NoEvidence -> END
        Generation -> END

    Use this layout when retrieval is delegated to Azure AI Search instead of a
    local vector store.
    """

    CONFIG_NODES: dict[str, Any]
    GENERATION_CHAIN: MultimodalGeneration
    GRADE_STRUCTURED_CHAIN: StructuredGradeDocument
    REWRITE_CHAIN: RewriteQuestion
    RAW_RETRIEVER: AISearchMultiVectorRetriever

    INDEX_NAME = "demo-rag-multimodal-index"

    def build_runtime(self) -> dict[str, Any]:
        settings = get_settings()
        model, embeddings = LLMServices.launch().require("model", "embeddings")

        service_endpoint = settings.azure.search_service_endpoint
        api_key = settings.azure.search_api_key_value
        if service_endpoint is None or api_key is None:
            raise RuntimeError(
                "Azure AI Search is not configured: set AZURE_SEARCH_SERVICE_ENDPOINT "
                "and AZURE_SEARCH_API_KEY."
            )
        search_client = SearchClient(
            service_endpoint,
            self.INDEX_NAME,
            AzureKeyCredential(api_key),
            # NOTE: LangGraph owns the retry budget for this search client.
            retry_total=0,
            connection_timeout=5,
            read_timeout=15,
        )
        raw_retriever = AISearchMultiVectorRetriever(
            embeddings=embeddings,
            search_client=search_client,
        )

        return {
            "CONFIG_NODES": load_node_registry(settings.config_nodes_file_path),
            "RAW_RETRIEVER": raw_retriever,
            "GENERATION_CHAIN": MultimodalGeneration(model=model),
            "GRADE_STRUCTURED_CHAIN": StructuredGradeDocument(
                model=model,
                structured_output_schema=GradeDocuments,
            ),
            "REWRITE_CHAIN": RewriteQuestion(model=model),
        }

    def layout(self) -> None:
        self.NO_EVIDENCE_NODE = SimpleNode(
            ReportMissingEvidence(),
            self.CONFIG_NODES["NO_EVIDENCE_NODE"]["name"],
            metadata=self.CONFIG_NODES["NO_EVIDENCE_NODE"]["metadata"],
        )
        self.GENERATION_NODE = SimpleNode(
            enhancer=GenerateAnswerAsyncInvoke(self.GENERATION_CHAIN),
            name=self.CONFIG_NODES["GENERATION_NODE"]["name"],
            metadata=self.CONFIG_NODES["GENERATION_NODE"]["metadata"],
        )
        self.RETRIEVER_NODE = SimpleNode(
            enhancer=RetrieveContextAISearch(retriever=self.RAW_RETRIEVER),
            retry_policy=RetryPolicy(
                max_attempts=2,
                initial_interval=0.1,
                jitter=False,
                retry_on=is_transient_search_error,
            ),
            name=self.CONFIG_NODES["RETRIEVER_NODE"]["name"],
            metadata=self.CONFIG_NODES["RETRIEVER_NODE"]["metadata"],
        )
        self.REWRITE_NODE = SimpleNode(
            enhancer=RewriteQuestionAsyncInvoke(self.REWRITE_CHAIN),
            name=self.CONFIG_NODES["REWRITE_NODE"]["name"],
            metadata=self.CONFIG_NODES["REWRITE_NODE"]["metadata"],
        )

        self._EDGE_1 = SimpleEdge(start_key=START, end_key=self.RETRIEVER_NODE.name)
        self._EDGE_2 = ConditionalEdge(
            evaluator=GradeRewriteGenerate(self.GRADE_STRUCTURED_CHAIN),
            path_map={
                "no_evidence": self.NO_EVIDENCE_NODE.name,
                "generate": self.GENERATION_NODE.name,
                "rewrite": self.REWRITE_NODE.name,
            },
            source=self.RETRIEVER_NODE.name,
        )
        self._EDGE_3 = SimpleEdge(start_key=self.GENERATION_NODE.name, end_key=END)
        self._EDGE_4 = SimpleEdge(
            start_key=self.REWRITE_NODE.name,
            end_key=self.RETRIEVER_NODE.name,
        )
        self._EDGE_5 = SimpleEdge(start_key=self.NO_EVIDENCE_NODE.name, end_key=END)
