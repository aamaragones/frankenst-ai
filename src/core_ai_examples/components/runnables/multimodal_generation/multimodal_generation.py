import logging
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda

from core_ai_examples.schemas.stategraph.ragstategraph import RAGPromptInput
from core_ai_examples.utils.common import (
    load_and_clean_text_file,
    resolve_package_resource,
)
from frankstate.entity.runnable_builder import PromptMixin, RunnableBuilder


class MultimodalGeneration(PromptMixin, RunnableBuilder):
    logger: logging.Logger = logging.getLogger(__name__)

    def __init__(self, model: BaseChatModel):
        super().__init__(model=model)

        self.logger.info("MultimodalGeneration initialized")

    def _build_prompt(self, **kwargs: Any) -> ChatPromptTemplate:
        payload = RAGPromptInput.model_validate(kwargs)

        package = __package__ or __name__
        instructions = load_and_clean_text_file(
            resolve_package_resource(package, "prompt", "instructions.md")
        )

        format_template = load_and_clean_text_file(
            resolve_package_resource(package, "prompt", "format_template.md")
        )

        prompt_template = format_template.format(
            instructions=instructions,
            retrieved_context=payload.context["texts"],
            question=payload.question,
        )

        prompt_content: list[str | dict[str, Any]] = [
            {"type": "text", "text": prompt_template}
        ]
        prompt_content.extend(payload.context["images"])

        return ChatPromptTemplate.from_messages([HumanMessage(content=prompt_content)])

    def _configure_runnable(self) -> Runnable[Any, Any]:
        return RunnableLambda(lambda kwargs: self._build_prompt(**kwargs)) | self.model
