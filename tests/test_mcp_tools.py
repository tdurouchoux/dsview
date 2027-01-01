"""MCP tools, called through the SDK's in-memory client on a throwaway SQLite database."""

import json
import threading
import time
from datetime import date

import anyio
import duckdb
import numpy as np
import pytest
from mcp.client import Client
from mcp.shared.exceptions import MCPError
from pydantic import HttpUrl
from sqlmodel import Session
from starlette.testclient import TestClient

import dsview.db
from dsview.config import load_config
from dsview.db.query import query_utils
from dsview.db.schemas import (
    ExtractionResult,
    ExtractionTag,
    ExtractionTopic,
    InputContent,
)
from dsview.mcp import server

NAMES = ["duckdb", "polars", "pandas", "igraph"]


def embed(text: str) -> np.ndarray:
    """One axis per known name, so that each name is closest to its own rows."""
    embedding = np.zeros(1024)
    for axis, name in enumerate(NAMES):
        embedding[axis] = name in text.lower()
    return embedding


class FakeProvider:
    def embed(self, input: str) -> np.ndarray:
        return embed(input)


def clear_caches():
    for cache in (server.get_extraction_index, server.get_topics_index):
        cache.cache_clear()
    server.get_graph.cache_clear()


@pytest.fixture
def database(session, tmp_path, monkeypatch):
    """`session`'s database, filled and served to the MCP tools."""
    # DuckDB attaches the SQLite files directly
    monkeypatch.setenv("SQLITE_DIR", str(tmp_path / "db"))
    load_config.cache_clear()
    monkeypatch.setitem(vars(dsview.db), "engine", session.get_bind())
    monkeypatch.setattr(query_utils, "get_model_provider", lambda _: FakeProvider())

    for name in NAMES:
        content = InputContent(
            link=HttpUrl(f"https://example.com/{name}"), upload_date=date(2026, 1, 1)
        )
        session.add(content)
        session.commit()
        session.add(
            ExtractionResult(
                content_id=content.id,
                title=name,
                content_type="Repository",
                summary=f"About {name}",
                embedding=embed(name),
                tags=[ExtractionTag(name="data")],
                topics=[
                    ExtractionTopic(
                        type="Tool",
                        name=name,
                        description=f"{name} library",
                        embedding=embed(name),
                    )
                ],
            )
        )
        session.commit()

    clear_caches()
    yield session
    clear_caches()
    load_config.cache_clear()


@pytest.fixture
def search_database(database):
    # duckdb downloads its extensions on first use
    try:
        server.get_extraction_index()
        server.get_topics_index()
    except duckdb.IOException as error:
        pytest.skip(f"duckdb extensions unavailable: {error}")
    return database


def call_tools(*calls: tuple[str, dict]) -> list:
    """Run the tool calls concurrently and return their results in call order."""
    results = [None] * len(calls)

    async def call(client, index, name, arguments):
        results[index] = await client.call_tool(name, arguments)

    async def main():
        async with Client(server.mcp) as client, anyio.create_task_group() as group:
            for index, (name, arguments) in enumerate(calls):
                group.start_soon(call, client, index, name, arguments)

    anyio.run(main)
    return results


def call_tool(name: str, **arguments):
    return call_tools((name, arguments))[0]


def test_server_exposes_tools_and_resources():
    async def main():
        async with Client(server.mcp) as client:
            return (
                (await client.list_tools()).tools,
                (await client.list_resources()).resources,
            )

    tools, resources = anyio.run(main)

    assert {tool.name for tool in tools} == {
        "get_content",
        "query_content",
        "get_connected_contents",
        "search_content",
        "get_connected_topics",
        "search_topic",
        "explore_graph",
        "get_nodes_ranking",
    }
    assert all(tool.output_schema for tool in tools)
    assert {str(resource.uri) for resource in resources} == {
        "config://content_types",
        "config://topic_types",
        "skill://explore/SKILL.md",
        "skill://search/SKILL.md",
    }


def test_content_and_graph_tools(database):
    content = call_tool("get_content", content_id=1).structured_content
    assert (content["title"], content["tags"]) == ("duckdb", ["data"])

    listed = call_tool("query_content", limit=2).structured_content["contents"]
    assert len(listed) == 2

    topics = call_tool("get_connected_topics", content_id=1).structured_content
    assert [topic["name"] for topic in topics["topics"]] == ["duckdb"]

    contents = call_tool("get_connected_contents", topic_id=1).structured_content
    assert [content["id"] for content in contents["contents"]] == [1]

    nodes = call_tool(
        "explore_graph", node_id=1, node_kind="content", radius=1
    ).structured_content["nodes"]
    assert [(node["kind"], node["label"]) for node in nodes] == [("topic", "duckdb")]

    ranking = call_tool("get_nodes_ranking", metric="degree", limit=3)
    assert len(ranking.structured_content["nodes"]) == 3


@pytest.mark.parametrize(
    "name,arguments,message",
    [
        ("get_content", {"content_id": 99}, "Content id 99 was not found"),
        ("get_connected_contents", {"topic_id": 99}, "Topic id 99 was not found"),
        ("get_connected_topics", {"content_id": 99}, "Content id 99"),
        (
            "explore_graph",
            {"node_id": 99, "node_kind": "topic"},
            "Topic id 99 was not found",
        ),
        ("search_content", {"search_term": "a", "types": ["Nope"]}, "Unknown type"),
        ("search_topic", {"search_term": "a", "types": ["Nope"]}, "Unknown type"),
    ],
)
def test_error_message_reaches_the_client(search_database, name, arguments, message):
    result = call_tool(name, **arguments)

    assert result.is_error
    assert message in result.content[0].text


def test_search_content_returns_full_contents(search_database):
    result = call_tool("search_content", search_term="polars", limit=1)

    content = result.structured_content["contents"][0]
    assert content["title"] == "polars"
    assert content["type"] == "Repository"
    assert content["tags"] == ["data"]


def test_search_skips_rows_deleted_since_the_index_build(search_database):
    session: Session = search_database
    content = session.get(InputContent, 1)
    extraction = session.get(ExtractionResult, 1)
    for row in [*extraction.tags, *extraction.topics, extraction, content]:
        session.delete(row)
        session.flush()
    session.commit()

    contents = call_tool("search_content", search_term="duckdb")
    topics = call_tool("search_topic", search_term="duckdb")

    assert 1 not in [c["id"] for c in contents.structured_content["contents"]]
    assert "duckdb" not in [t["name"] for t in topics.structured_content["topics"]]


def test_concurrent_searches_return_correct_results(search_database):
    calls = [
        (tool, {"search_term": name, "limit": 1})
        for name in NAMES
        for tool in ("search_content", "search_topic")
    ] * 10

    results = call_tools(*calls)

    for (tool, arguments), result in zip(calls, results, strict=True):
        assert not result.is_error, result.content
        if tool == "search_content":
            [found] = result.structured_content["contents"]
            assert found["title"] == arguments["search_term"]
        else:
            [found] = result.structured_content["topics"]
            assert found["name"] == arguments["search_term"]


def test_concurrent_calls_build_the_graph_once(monkeypatch):
    builds = []

    def slow_build():
        builds.append(1)
        time.sleep(0.1)
        return object()

    get = server.ttl_cached(slow_build)
    threads = [threading.Thread(target=get) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(builds) == 1


@pytest.mark.parametrize(
    "host,status",
    [
        ("localhost:8000", 200),
        ("dsview.example.com", 200),
        ("dsview-mcp-service:8000", 200),
        ("evil.example.com", 421),
    ],
)
def test_only_allowed_hosts_are_served(host, status, monkeypatch):
    monkeypatch.setenv(
        "MCP_ALLOWED_HOSTS", "dsview.example.com, dsview-mcp-service:8000"
    )
    # The session manager of an app can only be started once
    monkeypatch.setattr(server.mcp._lowlevel_server, "_session_manager", None)

    with TestClient(server.build_app()) as client:
        response = client.post(
            "/mcp",
            headers={"host": host, "accept": "*/*"},
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )

    assert response.status_code == status


def test_every_tool_is_read_only():
    async def run():
        async with Client(server.mcp) as client:
            return (await client.list_tools()).tools

    tools = anyio.run(run)

    assert tools
    assert all(tool.annotations.read_only_hint for tool in tools)


@pytest.mark.parametrize(
    "method", ["list_tools", "list_resources", "list_resource_templates"]
)
def test_lists_carry_a_cache_hint(method):
    async def run():
        async with Client(server.mcp) as client:
            return await getattr(client, method)()

    assert anyio.run(run).ttl_ms == 3_600_000


def test_explore_graph_keeps_the_closest_and_most_connected_nodes(database):
    # A hub topic shared by the first two contents, besides their own topic
    hub = ExtractionTopic(type="Tool", name="hub", description="hub", embedding=[0.0])
    for content_id in (1, 2):
        extraction = database.get(ExtractionResult, content_id)
        extraction.topics.append(hub)
    database.commit()

    full = call_tool("explore_graph", node_id=1, node_kind="content")
    bounded = call_tool("explore_graph", node_id=1, node_kind="content", limit=1)

    assert full.structured_content["total_nodes"] == 4
    assert bounded.structured_content["total_nodes"] == 4
    [node] = bounded.structured_content["nodes"]
    assert (node["label"], node["distance"]) == ("hub", 1)


def test_explore_graph_rejects_a_limit_above_the_maximum(database):
    result = call_tool("explore_graph", node_id=1, node_kind="content", limit=201)

    assert result.is_error


def read_resource(uri):
    async def run():
        async with Client(server.mcp) as client:
            try:
                return await client.read_resource(uri)
            except MCPError as error:  # raised after the client has closed
                return error

    return anyio.run(run)


@pytest.mark.parametrize(
    "uri,key,value",
    [("content://1", "title", "duckdb"), ("topic://1", "name", "duckdb")],
)
def test_contents_and_topics_are_resources(database, uri, key, value):
    [resource] = read_resource(uri).contents

    assert json.loads(resource.text)[key] == value


@pytest.mark.parametrize("uri", ["content://999", "topic://999"])
def test_missing_resource_is_not_found(database, uri):
    error = read_resource(uri)

    assert isinstance(error, MCPError)
    assert "was not found" in error.message
