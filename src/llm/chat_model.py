from collections.abc import Sequence
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.prompt_values import PromptValue
from langchain_ollama import ChatOllama
from src.core.config import Settings, get_settings
from src.core.logging import get_logger

logger = get_logger(__name__)


class LLMService:
    """Generate responses using local Ollama chat models."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

        self.primary_model_name = self.settings.ollama_chat_model
        self.fallback_model_name = self.settings.ollama_fallback_model

        self._primary_model = self._build_model(self.primary_model_name)

        self._fallback_model = (
            self._build_model(self.fallback_model_name)
            if self.fallback_model_name != self.primary_model_name
            else None
        )

    def _build_model(self, model_name: str) -> ChatOllama:
        """Create a configured Ollama chat model."""

        return ChatOllama(
            model=model_name,
            base_url=self.settings.ollama_base_url,
            temperature=self.settings.ollama_temperature,
            num_predict=self.settings.ollama_num_predict,
            reasoning=False,
            client_kwargs={"timeout": self.settings.ollama_timeout},
        )

    @staticmethod
    def _validate_completion(response: AIMessage) -> AIMessage:
        """Reject responses terminated by the output token limit."""

        if not isinstance(response, AIMessage):
            raise LLMGenerationError(
                "The model returned an invalid response."
            )

        done_reason = response.response_metadata.get("done_reason")

        if done_reason == "length":
            raise LLMGenerationError(
                "The model reached its output token limit before completing "
                "the response."
            )

        return response

    def invoke(
        self,
        input: str | PromptValue | Sequence[BaseMessage],
    ) -> AIMessage:
        """Generate a response, retrying with the fallback model on failure."""

        try:
            response = self._primary_model.invoke(input)
            return self._validate_completion(response)

        except Exception as primary_error:
            if self._fallback_model is None:
                logger.exception(
                    "Primary Ollama model '%s' failed.",
                    self.primary_model_name,
                )
                raise LLMGenerationError(
                    f"LLM generation failed using '{self.primary_model_name}'."
                ) from primary_error

            logger.warning(
                "Primary Ollama model '%s' failed. "
                "Retrying with fallback model '%s'.",
                self.primary_model_name,
                self.fallback_model_name,
                exc_info=True,
            )

        try:
            response = self._fallback_model.invoke(input)
            return self._validate_completion(response)

        except Exception as fallback_error:
            logger.exception(
                "Fallback Ollama model '%s' also failed.",
                self.fallback_model_name,
            )
            raise LLMGenerationError(
                "LLM generation failed using both configured Ollama models."
            ) from fallback_error


class LLMGenerationError(RuntimeError):
    """Raised when all configured LLM models fail to generate a response."""
