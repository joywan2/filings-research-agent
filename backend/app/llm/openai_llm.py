"""OpenAI implementation via langchain-openai (switching provider = one more class like this)."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.config import Settings
from app.llm.base import NODE_TIERS, LLMError, T, Usage


class OpenAILLM:
    def __init__(self, settings: Settings):
        from langchain_openai import ChatOpenAI

        self.settings = settings
        self._models: dict[str, ChatOpenAI] = {}
        self._factory = lambda name: ChatOpenAI(
            model=name, api_key=settings.openai_api_key, temperature=0, max_retries=2, timeout=120
        )

    def model_for(self, node: str) -> str:
        """NODE_MODELS={"verify": "gpt-4.1"} overrides one node; otherwise small/large tier."""
        if node in self.settings.node_models:
            return self.settings.node_models[node]
        tier = NODE_TIERS.get(node, "small")
        return self.settings.large_model if tier == "large" else self.settings.small_model

    def _chat(self, name: str):
        if name not in self._models:
            self._models[name] = self._factory(name)
        return self._models[name]

    def _usage(self, model: str, msg: AIMessage | None) -> Usage:
        meta = (msg.usage_metadata if msg is not None else None) or {}
        inp, out = meta.get("input_tokens", 0), meta.get("output_tokens", 0)
        p_in, p_out = self.settings.price_per_token(model)
        return Usage(model=model, input_tokens=inp, output_tokens=out, usd=inp * p_in + out * p_out)

    async def structured(self, node: str, schema: type[T], system: str, user: str):
        model = self.model_for(node)
        runnable = self._chat(model).with_structured_output(
            schema, method="json_schema", include_raw=True
        )
        result = await runnable.ainvoke([SystemMessage(system), HumanMessage(user)])
        if result.get("parsing_error") or result.get("parsed") is None:
            raise LLMError(
                f"{node}: could not parse structured output: {result.get('parsing_error')}"
            )
        return result["parsed"], self._usage(model, result.get("raw"))

    async def text(self, node: str, system: str, user: str):
        model = self.model_for(node)
        msg = await self._chat(model).ainvoke([SystemMessage(system), HumanMessage(user)])
        return str(msg.content), self._usage(model, msg)
