"""Graphiti (graphiti-core with its embedded Kuzu graph), as the paper ran it: one episode per exchange.

    pip install 'lsrep[paper-graphiti]'
    lsrep run lsrep_paper.systems.graphiti:Graphiti --suite lite --out runs/graphiti

Kuzu crashed now and then on long histories in the paper's runs; the same command goes on from the last checkpoint.
"""
import gc
import shutil
import sys
from pathlib import Path

from lsrep import Piece

from . import base


def wrapped_list(reply, response_model):
    """A bare JSON list where the schema is an object holding one list field, wrapped back into that
    object — the model's answer unchanged, only its envelope restored; None when it is not that case.
    gemma4:e4b on Ollama returns `[...]` for Graphiti's NodeResolutions on LoCoMo conv-26 session 1
    despite the json_schema response format (2026-11-02), and Graphiti's own code then crashes on it."""
    if not isinstance(reply, list) or response_model is None:
        return None
    fields = response_model.model_fields
    if len(fields) != 1:
        return None
    (name, field), = fields.items()
    return {name: reply} if getattr(field.annotation, "__origin__", None) is list else None


def graphiti_client(cfg):
    """Graphiti's own OpenAI-compatible client, with one counted repair: wrapped_list. Every repair is
    warned and counted (stats → done.json), never silent."""
    import sys
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient

    class Client(OpenAIGenericClient):
        repairs = {}

        async def _generate_response(self, messages, response_model=None, *args, **kwargs):
            reply = await super()._generate_response(messages, response_model, *args, **kwargs)
            fixed = wrapped_list(reply, response_model)
            if fixed is None:
                return reply
            name = response_model.__name__
            self.repairs[name] = self.repairs.get(name, 0) + 1
            print(f"WARNING: graphiti {name}: bare list wrapped into its object "
                  f"({self.repairs[name]} so far)", file=sys.stderr, flush=True)
            return fixed

    return Client(config=cfg)


def fact_text(e):
    """One Graphiti fact as the answerer reads it: the fact and its validity dates."""
    return (e.fact + (f" (valid from {e.valid_at:%Y-%m-%d})" if getattr(e, "valid_at", None) else "")
            + (f" (no longer valid from {e.invalid_at:%Y-%m-%d})" if getattr(e, "invalid_at", None) else ""))


class Graphiti:
    """The LLM also reranks, as in Graphiti's documented local set-up. A piece's turns: the episodes its fact came from."""

    def __init__(self, folder):
        base.ready()
        self.folder, self.g = Path(folder), None

    async def open(self):
        from graphiti_core import Graphiti as Library
        from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
        from graphiti_core.driver.driver import GraphProvider
        from graphiti_core.driver.kuzu_driver import KuzuDriver
        from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
        from graphiti_core.graph_queries import get_fulltext_indices
        from graphiti_core.llm_client.config import LLMConfig
        cfg = LLMConfig(api_key="local", model=base.MODEL, small_model=base.MODEL, base_url=f"{base.OLLAMA}/v1", temperature=0)
        llm = graphiti_client(cfg)
        create = llm.client.chat.completions.create

        async def no_thinking(*args, **kwargs):
            kwargs["extra_body"] = {**(kwargs.get("extra_body") or {}), "reasoning_effort": "none"}
            return await create(*args, **kwargs)
        llm.client.chat.completions.create = no_thinking
        self.g = Library(graph_driver=KuzuDriver(db=str(self.folder / "graph.kuzu")), llm_client=llm,
                         embedder=OpenAIEmbedder(config=OpenAIEmbedderConfig(api_key="local", embedding_model=base.EMBEDDER,
                                                                             base_url=f"{base.OLLAMA}/v1")),
                         cross_encoder=OpenAIRerankerClient(client=llm, config=cfg))
        # On Kuzu, Graphiti never creates its own full-text indexes, and its first keyword search then fails.
        await self.g.build_indices_and_constraints()
        rows, _, _ = await self.g.driver.execute_query("CALL SHOW_INDEXES() RETURN *")
        have = {r["index_name"] for r in rows}
        for query in get_fulltext_indices(GraphProvider.KUZU):
            if query.split("'")[3] not in have:
                await self.g.driver.execute_query(query)

    async def add(self, turn):
        from graphiti_core.nodes import EpisodeType
        if self.g is None:
            await self.open()
        await self.g.add_episode(name=f"turn-{turn.number}", episode_body="\n".join(base.named(turn)), source=EpisodeType.message,
                                 source_description="chat session", reference_time=turn.when)

    async def recall(self, question, when):
        from graphiti_core.nodes import EpisodicNode
        edges = await self.g.search(question, num_results=base.MEMORIES)
        uuids = sorted({u for e in edges for u in (e.episodes or [])})
        names = {n.uuid: n.name for n in await EpisodicNode.get_by_uuids(self.g.driver, uuids)} if uuids else {}
        turns = lambda e: sorted({int(names[u].removeprefix("turn-")) for u in e.episodes or [] if u in names})
        return [Piece("- " + fact_text(e), turns(e)) for e in edges]

    def shut(self):
        """Kuzu's own close does nothing: close its connection and database, so the files are whole before a copy."""
        if self.g is not None:
            self.g.driver.client.close()
            self.g.driver.db.close()
            self.g = None
            gc.collect()

    async def save(self, folder):
        self.shut()
        shutil.copytree(self.folder, folder, dirs_exist_ok=True)
        await self.open()

    async def load(self, folder):
        self.shut()
        shutil.rmtree(self.folder)
        shutil.copytree(folder, self.folder)
        await self.open()

    def close(self):
        self.shut()
