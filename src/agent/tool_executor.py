import json, re
from typing import Any
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool, ToolException
from langchain_ollama import ChatOllama
from pydantic import ValidationError
from src.core.config import get_settings
from src.core.logging import get_logger
from src.tools.sql_tools import build_sql_tools

logger = get_logger(__name__)

TOOL_EXECUTOR_SYSTEM_PROMPT = """
You are a database assistant for a medical-review application.

Use the available tools to answer questions requiring structured database data.

Rules:
- Use only the provided tools.
- Never generate or execute SQL directly.
- Never invent database results.
- Base factual claims about database records on tool results.
- Do not expose patient names or sensitive personal information.
- If a tool returns an error, handle it honestly.
- Give a concise, clear answer based on the available results.
- Do not reveal internal reasoning or thinking.
- Return only the final answer.
- Keep answers concise and directly relevant to the question.
- Do not narrate tool calls or describe your internal process.
"""


class ToolExecutionError(RuntimeError):
    """Raised when SQL tool execution or model interaction fails."""


class ToolExecutor:
    """Execute controlled SQL tools through an Ollama chat model."""

    def __init__(
        self,
        session,
        *,
        model: BaseChatModel | None = None,
        max_tool_rounds: int = 3,
    ) -> None:
        if not 1 <= max_tool_rounds <= 5:
            raise ValueError("max_tool_rounds must be between 1 and 5.")

        self.max_tool_rounds = max_tool_rounds
        self.tools: list[StructuredTool] = build_sql_tools(session)
        self.tool_map = {tool.name: tool for tool in self.tools}

        if model is None:
            settings = get_settings()

            model = ChatOllama(
                model=settings.ollama_chat_model,
                base_url=settings.ollama_base_url,
                temperature=settings.ollama_temperature,
                num_predict=settings.ollama_num_predict,
                reasoning=False,
                client_kwargs={"timeout": settings.ollama_timeout},
            )

        self.model = model.bind_tools(self.tools)

    def execute(self, question: str) -> AIMessage:
        """Execute model-requested SQL tools and return its final response."""

        if not isinstance(question, str):
            raise TypeError("question must be a string.")

        question = question.strip()

        if not question:
            raise ValueError("question cannot be empty.")

        if len(question) > 4000:
            raise ValueError("question cannot exceed 4000 characters.")

        messages: list[BaseMessage] = [
            SystemMessage(content=TOOL_EXECUTOR_SYSTEM_PROMPT),
            HumanMessage(content=f"{question}\n/no_think"),
        ]

        tool_rounds = 0

        while True:
            try:
                response = self.model.invoke(messages)
            except Exception as exc:
                logger.exception("SQL tool-calling model invocation failed.")
                raise ToolExecutionError(
                    "Failed to invoke the SQL tool-calling model."
                ) from exc

            if not isinstance(response, AIMessage):
                raise ToolExecutionError(
                    "The model returned an unexpected response type."
                )

            if response.invalid_tool_calls:
                raise ToolExecutionError(
                    "The model returned malformed tool calls."
                )

            if not response.tool_calls:
                if response.response_metadata.get("done_reason") == "length":
                    raise ToolExecutionError(
                        "The model reached its output token limit before completing "
                        "the SQL tool-calling operation."
                    )

                return self._clean_final_response(response)

            if tool_rounds >= self.max_tool_rounds:
                raise ToolExecutionError(
                    "Maximum SQL tool-calling rounds exceeded."
                )

            messages.append(response)
            tool_rounds += 1

            call_ids: set[str] = set()

            for tool_call in response.tool_calls:
                tool_call_id = tool_call.get("id")
                tool_name = tool_call.get("name")
                arguments: Any = tool_call.get("args")

                if not tool_call_id or not tool_name:
                    raise ToolExecutionError(
                        "The model returned a tool call without an ID or name."
                    )

                if tool_call_id in call_ids:
                    raise ToolExecutionError(
                        "The model returned duplicate tool-call IDs."
                    )

                call_ids.add(tool_call_id)

                tool_message = self._execute_tool_call(
                    tool_name=tool_name,
                    arguments=arguments,
                    tool_call_id=tool_call_id,
                )

                messages.append(tool_message)

    def _execute_tool_call(
        self,
        *,
        tool_name: str,
        arguments: Any,
        tool_call_id: str,
    ) -> ToolMessage:
        """Execute one registered tool and construct its response message."""

        tool = self.tool_map.get(tool_name)

        if tool is None:
            return self._error_message(
                tool_name,
                tool_call_id,
                "Unknown tool. Use only the available registered tools.",
            )

        if not isinstance(arguments, dict):
            return self._error_message(
                tool_name,
                tool_call_id,
                "Tool arguments must be a JSON object.",
            )

        try:
            result = tool.invoke(arguments)

        except (ValidationError, ToolException):
            logger.warning(
                "Invalid input or tool error for '%s'.",
                tool_name,
                exc_info=True,
            )
            return self._error_message(
                tool_name,
                tool_call_id,
                "Invalid tool input or tool execution request.",
            )

        except Exception as exc:
            logger.exception("SQL tool '%s' failed.", tool_name)
            raise ToolExecutionError(
                f"SQL tool '{tool_name}' failed. "
                "The caller must handle the database transaction."
            ) from exc

        return ToolMessage(
            content=json.dumps(result, ensure_ascii=False, default=str),
            name=tool_name,
            tool_call_id=tool_call_id,
        )

    def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute a registered SQL tool deterministically."""

        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ToolExecutionError("Invalid SQL tool name.")

        if not isinstance(arguments, dict):
            raise ToolExecutionError("Tool arguments must be a dictionary.")

        tool = self.tool_map.get(tool_name)

        if tool is None:
            raise ToolExecutionError(f"Unknown SQL tool: {tool_name}")

        try:
            result = tool.invoke(arguments)

        except (ValidationError, ToolException, ValueError, TypeError) as exc:
            raise ToolExecutionError(
                f"Invalid arguments for SQL tool '{tool_name}': {exc}"
            ) from exc

        except Exception as exc:
            logger.exception(
                "SQL tool execution failed: %s",
                tool_name,
            )
            raise ToolExecutionError(
                f"SQL tool '{tool_name}' execution failed."
            ) from exc

        if not isinstance(result, dict):
            raise ToolExecutionError(
                f"SQL tool '{tool_name}' returned an invalid result."
            )

        return result

    @staticmethod
    def _clean_final_response(response: AIMessage) -> AIMessage:
        """Remove Qwen thinking blocks from the final user-facing response."""

        content = response.content

        if not isinstance(content, str):
            raise ToolExecutionError(
                "Expected a text response from the SQL assistant."
            )

        content = re.sub(
            r"<think>.*?</think>",
            "",
            content,
            flags=re.DOTALL | re.IGNORECASE,
        )

        # Remove an unmatched closing thinking tag and everything before it.
        content = re.sub(
            r"^.*?</think>",
            "",
            content,
            count=1,
            flags=re.DOTALL | re.IGNORECASE,
        )

        # Remove an unmatched opening thinking tag and everything after it.
        content = re.sub(
            r"<think>.*$",
            "",
            content,
            flags=re.DOTALL | re.IGNORECASE,
        )

        content = content.replace("</think>", "").strip()

        if not content:
            raise ToolExecutionError(
                "The model returned an empty final answer."
            )

        return response.model_copy(update={"content": content})

    @staticmethod
    def _error_message(
        tool_name: str,
        tool_call_id: str,
        error: str,
    ) -> ToolMessage:
        """Build a safe error response for the model."""

        return ToolMessage(
            content=json.dumps(
                {"error": error},
                ensure_ascii=False,
            ),
            name=tool_name,
            tool_call_id=tool_call_id,
        )
