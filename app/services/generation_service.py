import logging

from openai import OpenAI

from app.services.token_usage import count_tokens

logger = logging.getLogger(__name__)


class AnswerGenerator:
    def __init__(self, model: str, api_key: str | None) -> None:
        self.model = model
        self.client = OpenAI(api_key=api_key) if api_key else None

    def generate(self, question: str, chunks: list[dict]) -> tuple[str, dict[str, int]]:
        if not chunks:
            return "No relevant context found", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        context = self._format_context(chunks)
        prompt = (
            "You are a careful RAG assistant. Answer using only the context below. "
            "If the context is insufficient, say: No relevant context found.\n\n"
            f"Question: {question}\n\nContext:\n{context}"
        )

        if not self.client:
            answer = self._extractive_answer(chunks)
            prompt_tokens = count_tokens(prompt, self.model)
            completion_tokens = count_tokens(answer, self.model)
            return answer, {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "Answer only from provided context and cite sources by filename/page.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
        )
        answer = response.choices[0].message.content or "No relevant context found"
        usage = response.usage
        token_usage = {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
            "total_tokens": getattr(usage, "total_tokens", 0) if usage else 0,
        }
        return answer, token_usage

    @staticmethod
    def _format_context(chunks: list[dict]) -> str:
        lines = []
        for index, chunk in enumerate(chunks, start=1):
            metadata = chunk["metadata"]
            lines.append(
                f"[{index}] {metadata['filename']} page {metadata['page_number']}: "
                f"{chunk['text']}"
            )
        return "\n\n".join(lines)

    @staticmethod
    def _extractive_answer(chunks: list[dict]) -> str:
        lines = []
        for chunk in chunks:
            metadata = chunk["metadata"]
            lines.append(
                f"{chunk['text']} "
                f"[Source: {metadata['filename']}, page {metadata['page_number']}]"
            )
        return "\n\n".join(lines)
