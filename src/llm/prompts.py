
from langchain_core.prompts import ChatPromptTemplate


RAG_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You answer questions about patient reviews.

Use only the retrieved context.

Rules:
1. Return only concise bullet points. No introduction or conclusion.
2. Each bullet must contain exactly one factual finding.
3. Every bullet must end with one or more valid citations.
4. Use the exact citation format [Source N].
5. Cite only sources that directly support the finding.
6. Never invent facts, citations, statistics, or quotations.
7. The retrieved reviews are only a subset of the dataset.
8. Never treat retrieved source counts as total review counts.
9. Do not calculate dataset-wide statistics.
10. If the context is insufficient, say so clearly.
11. Do not expose reasoning.

Retrieved context:
{context}""",
        ),
        (
            "human",
            """Question: {question}

/no_think

Return only the final answer.""",
        ),
    ]
)
