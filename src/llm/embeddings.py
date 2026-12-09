import json
import math
import os
from collections.abc import Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class EmbeddingService:
    """Create query and document embeddings through Ollama's API."""

    MODEL_NAME = "nomic-embed-text"
    EMBEDDING_DIMENSION = 768

    QUERY_PREFIX = "search_query: "
    DOCUMENT_PREFIX = "search_document: "

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str | None = None,
        batch_size: int | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.model_name = model_name or os.getenv(
            "OLLAMA_EMBEDDING_MODEL", self.MODEL_NAME
        )
        self.base_url = (
            base_url
            or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        ).rstrip("/")
        self.batch_size = (
            batch_size
            if batch_size is not None
            else int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
        )
        self.timeout = timeout

        if self.batch_size < 1:
            raise ValueError("batch_size must be greater than zero")

        if self.timeout <= 0:
            raise ValueError("timeout must be greater than zero")

    @staticmethod
    def _validate_text(text: str, field_name: str) -> None:
        if not isinstance(text, str):
            raise TypeError(f"{field_name} must be a string")

        if not text.strip():
            raise ValueError(f"{field_name} cannot be empty")

    def _embed_batch(
        self,
        texts: list[str],
        prefix: str,
    ) -> list[list[float]]:
        """Request a batch of embeddings from Ollama."""

        payload = json.dumps({
            "model": self.model_name,
            "input": [f"{prefix}{text}" for text in texts],
        }).encode("utf-8")

        request = Request(
            url=f"{self.base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))

        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Ollama API error ({exc.code}): {error_body}"
            ) from exc

        except URLError as exc:
            raise RuntimeError(
                f"Could not connect to Ollama at {self.base_url}"
            ) from exc

        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RuntimeError(
                "Ollama returned an invalid JSON response"
            ) from exc

        embeddings = result.get("embeddings")

        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise RuntimeError(
                "Ollama returned an invalid embeddings response"
            )

        validated_embeddings: list[list[float]] = []

        for vector in embeddings:
            if (
                not isinstance(vector, list)
                or len(vector) != self.EMBEDDING_DIMENSION
            ):
                raise RuntimeError(
                    "Ollama returned an embedding with an invalid dimension"
                )

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in vector
            ):
                raise RuntimeError(
                    "Ollama returned an embedding containing invalid values"
                )

            validated_embeddings.append(
                [float(value) for value in vector]
            )

        return validated_embeddings

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a search query."""

        self._validate_text(text, "query")

        return self._embed_batch(
            [text],
            prefix=self.QUERY_PREFIX,
        )[0]

    def embed_documents(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """Generate embeddings for document passages."""

        if isinstance(texts, (str, bytes)):
            raise TypeError("texts must be a sequence of strings")

        if not texts:
            raise ValueError("texts cannot be empty")

        for index, text in enumerate(texts):
            self._validate_text(text, f"texts[{index}]")

        documents = list(texts)
        embeddings: list[list[float]] = []

        for start in range(0, len(documents), self.batch_size):
            batch = documents[start:start + self.batch_size]

            embeddings.extend(
                self._embed_batch(
                    batch,
                    prefix=self.DOCUMENT_PREFIX,
                )
            )

        return embeddings
