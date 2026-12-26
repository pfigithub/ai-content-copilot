"""Rewrite context-dependent follow-up questions into standalone search queries."""

from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from app.providers.model_router import ModelRouter, get_model_router


class ContextualizedQuery(BaseModel):
    """Structured output schema for the standalone rewritten query."""

    query: str


class QueryContextualizer:
    """Resolve conversational references without polluting unrelated new topics."""

    def __init__(
        self,
        model: Runnable | None = None,
        router: ModelRouter | None = None,
    ):
        """Allow model injection for offline unit tests, otherwise use ModelRouter."""
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "You rewrite the user's latest question "
                        "into a self-contained search query.\n\n"
                        "Use the conversation history ONLY to resolve "
                        "ambiguous references such as 'this method', 'that one', "
                        "'it', or other context-dependent expressions.\n\n"
                        "TOPIC SHIFT RULE (CRITICAL): If the latest question is "
                        "already self-contained or introduces a new, unrelated "
                        "topic, return the latest question unchanged without "
                        "injecting words or entities from earlier turns.\n\n"
                        "Do not assume that statements in the conversation history are true.\n"
                        "Preserve the user's original intent and language.\n"
                        "Do not answer the question.\n"
                        "Return only the rewritten standalone query."
                    ),
                ),
                (
                    "human",
                    (
                        "Conversation history:\n"
                        "{history}\n\n"
                        "Latest question:\n"
                        "{question}"
                    ),
                ),
            ]
        )

        if model is not None:
            structured_model = model.with_structured_output(
                ContextualizedQuery
            )
            self.chain = self.prompt | structured_model
            self.router: ModelRouter | None = None
        else:
            self.chain = None
            self.router = router or get_model_router()

    async def contextualize(
        self,
        question: str,
        history: list[BaseMessage] | None = None,
    ) -> str:
        """Rewrite a question using prior turns into a standalone search query."""
        if not question or not question.strip():
            raise ValueError(
                "Question cannot be empty."
            )

        history_text = self._format_history(
            history or []
        )
        variables = {
            "history": history_text,
            "question": question,
        }

        if self.chain is not None:
            result = await self.chain.ainvoke(variables)
        else:
            messages = self.prompt.format_messages(**variables)
            routed = await self.router.ainvoke(
                "rag_helper",
                messages,
                structured_output_schema=ContextualizedQuery,
            )
            result = routed.output

        return result.query.strip()

    @staticmethod
    def _format_history(
        messages: list[BaseMessage],
    ) -> str:
        """Format LangChain messages into a plain-text conversation transcript."""
        if not messages:
            return "No previous conversation."

        parts = []

        for message in messages:
            if message.type == "human":
                role = "User"
            elif message.type == "ai":
                role = "Assistant"
            else:
                role = message.type

            parts.append(
                f"{role}: {message.content}"
            )

        return "\n".join(parts)
