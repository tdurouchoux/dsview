import base64
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from datetime import date
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Literal, TypeVar

import igraph as ig
from mcp.extensions.skills.server import Skills
from mcp.server.caching import CacheHint
from mcp.server.mcpserver import Icon, MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ToolAnnotations
from pydantic import BaseModel, Field
from sqlmodel import Session
from starlette.applications import Starlette

from dsview import db
from dsview.config import lazy, load_extraction_config, setup_logger
from dsview.db.query import ExtractionIndex, TopicsIndex, get_filtered_content
from dsview.db.schemas import ExtractionResult, ExtractionTopic, InputContent
from dsview.graph import build_graph, get_node_neighborhood, get_ranked_nodes

INDEX_TTL = 3_600
SKILLS_DIR = Path(__file__).parent / "skills"
# Lists only change with a deployment
LIST_CACHE_HINT = CacheHint(ttl_ms=3_600_000)
READ_ONLY = ToolAnnotations(read_only_hint=True)

setup_logger(enable_logfire=True, service_name="dsview_mcp")

logger = logging.getLogger(__name__)
extraction_config = lazy(load_extraction_config)

T = TypeVar("T")


def ttl_cached(build: Callable[[], T]) -> Callable[[], T]:
    """Cache the result of `build`, and rebuild it every `INDEX_TTL` seconds.

    Tools run concurrently in worker threads: the lock prevents two of them from
    running the same build in parallel.
    """
    lock = threading.Lock()
    cached = lru_cache(maxsize=1)(lambda ttl_hash: build())

    def get() -> T:
        with lock:
            return cached(round(time.time() / INDEX_TTL))

    get.cache_clear = cached.cache_clear
    return get


@ttl_cached
def get_extraction_index() -> ExtractionIndex:
    extraction_index = ExtractionIndex()
    extraction_index.build()
    return extraction_index


@ttl_cached
def get_topics_index() -> TopicsIndex:
    topics_index = TopicsIndex()
    topics_index.build()
    return topics_index


@ttl_cached
def get_graph() -> ig.Graph:
    with Session(db.engine) as session:
        return build_graph(session)


# Inlined: clients can't load a path relative to the server
ICON_PATH = Path(__file__).parents[2] / "mini_icon.png"
icon = Icon(
    src=f"data:image/png;base64,{base64.b64encode(ICON_PATH.read_bytes()).decode()}",
    mime_type="image/png",
    sizes=["64x64"],
)

mcp = MCPServer(
    "DSview mcp server",
    version=version("dsview"),
    icons=[icon],
    instructions="""
        Search and explore the user's data science knowledge base (dsview):
        a curated vault of **contents** (research papers, online courses, blog
        posts, github repositories, ...) and **topics** extracted from them
        (machine learning concepts, development tools, libraries, ...). It is
        also a reading list, storing what has been and should be read.

        Use it to remind the user of what they know or have saved about a
        subject, or to help them during the ideation phase of a new project or
        task.

        The database is a graph linking contents to topics. Most times, first
        search contents or topics (fuzzy and semantic search) to find relevant
        nodes, then explore their neighbors.
    """,
    extensions=[Skills(SKILLS_DIR)],
    cache_hints={
        "tools/list": LIST_CACHE_HINT,
        "resources/list": LIST_CACHE_HINT,
        "resources/templates/list": LIST_CACHE_HINT,
    },
)


# @mcp.resource("stats://graph")
# def get_graph_stats() -> str:

#     return """
#         Number of contents :
#         Number of topics :
#         Total number of nodes :
#         Total number of edges :
#     """


class DsviewContent(BaseModel):
    id: int = Field(
        description="Unique id of the content, also referenced as content_id"
    )
    link: str = Field(description="Content url")
    upload_date: date = Field(description="Date of content upload by the user")
    already_read: bool = Field(
        description="Wether or not the user have already read the content"
    )
    read_priority: int = Field(
        description="If the content has not been read, gives a priority rating"
    )
    relevance: int = Field(
        description="If the content has been read, rating from the user on how relevant the content is"
    )
    source: str | None = Field(
        default=None, description="Source where the user found the content"
    )
    title: str | None = Field(
        default=None,
        description="Title automatically detected by dsview, None if extraction failed",
    )
    type: str | None = Field(
        default=None,
        description="Content type infered by dsview, None if extraction failed",
    )
    tags: list[str] | None = Field(
        default=None,
        description="Content tags infered by dsview, None if extraction failed",
    )
    summary: str | None = Field(
        default=None,
        description="Content summary generated by dsview, None if extraction failed",
    )


def build_dsview_content(
    input_content: InputContent, extraction_result: ExtractionResult | None = None
) -> DsviewContent:
    """Build a DsviewContent from an InputContent and an ExtractionResult"""
    dsview_content = DsviewContent(**input_content.model_dump())

    if extraction_result is not None:
        dsview_content.title = extraction_result.title
        dsview_content.type = extraction_result.content_type
        dsview_content.tags = [tag.name for tag in extraction_result.tags]
        dsview_content.summary = extraction_result.summary
    return dsview_content


def load_content(content_id: int) -> DsviewContent | None:
    with Session(db.engine) as db_session:
        input_content = db_session.get(InputContent, content_id)

        if input_content is None:
            return None

        extraction_result = db_session.get(ExtractionResult, content_id)

        return build_dsview_content(input_content, extraction_result)


@mcp.tool(annotations=READ_ONLY)
def get_content(content_id: int) -> DsviewContent:
    """Content (paper, blog post, repository, course, ...) details: link, title,
    summary, tags and reading status, from its id."""
    content = load_content(content_id)

    if content is None:
        raise ToolError(f"Content id {content_id} was not found in database")

    return content


@mcp.resource("content://{content_id}", mime_type="application/json")
def content_resource(content_id: int) -> DsviewContent:
    """Content of the knowledge base: paper, blog post, repository, course, ..."""
    content = load_content(content_id)

    if content is None:
        raise ResourceNotFoundError(f"Content id {content_id} was not found")

    return content


class DsviewContentList(BaseModel):
    contents: list[DsviewContent]


# @mcp.resource
# def get_sources() -> str:
#     return


@mcp.tool(annotations=READ_ONLY)
def query_content(
    already_read: bool | None = None,
    read_priority: int | None = None,
    relevance: int | None = None,
    source: str | None = None,
    date_ordering: Literal["asc", "desc"] | None = None,
    limit: int = 20,
) -> DsviewContentList:
    """
    List latest, unread, most relevant or by-source
    contents (papers, blog posts, repositories, ...) of
    the knowledge base, filtering on the metadata attached
    when a content is uploaded.

    Defaults to listing last ingested contents.
    """

    with Session(db.engine) as db_session:
        input_content_list = get_filtered_content(
            db_session,
            already_read,
            read_priority,
            relevance,
            source,
            date_ordering,
            limit,
        )

        contents = []

        for input_content in input_content_list:
            extraction_result = db_session.get(ExtractionResult, input_content.id)
            contents.append(build_dsview_content(input_content, extraction_result))

        return DsviewContentList(contents=contents)


@mcp.tool(annotations=READ_ONLY)
def get_connected_contents(topic_id: int) -> DsviewContentList:
    """
    Contents (papers, blog posts, repositories, ...)
    mentioning a topic, with in depth information.

    Also usefull to iteratively explore the knowledge graph,
    while still getting in depth information about the nodes.
    """
    with Session(db.engine) as db_session:
        topic = db_session.get(ExtractionTopic, topic_id)

        if topic is None:
            raise ToolError(f"Topic id {topic_id} was not found in database")

        contents = []
        for extraction_result in topic.extractions:
            input_content = db_session.get(InputContent, extraction_result.content_id)
            contents.append(build_dsview_content(input_content, extraction_result))

        return DsviewContentList(contents=contents)


@mcp.resource("config://content_types")
def get_content_types() -> str:
    """Retrieve all possible content types"""
    types = list(extraction_config.content_types.values())
    return json.dumps(types)


def _build_type_filter(
    column: str, types: list[str] | None, valid_types: list[str]
) -> list[str] | None:
    """
    Build a safe `column IN (...)` filter clause for the DuckDB index.

    `types` is client-supplied and gets interpolated directly into a raw SQL
    string by `DuckDBIndex`, so every value must be checked against the
    known-good set of types from config before it is allowed anywhere near
    the query string.
    """
    if types is None:
        return None

    if len(types) == 0:
        return ["1=0"]

    unknown_types = set(types) - set(valid_types)
    if unknown_types:
        raise ToolError(
            f"Unknown type(s) {sorted(unknown_types)}, expected one of {valid_types}"
        )

    quoted_types = ",".join(f"'{type_}'" for type_ in types)
    return [f"{column} IN ({quoted_types})"]


# ! I don't know if type value or keys are stored in db
@mcp.tool(annotations=READ_ONLY)
def search_content(
    search_term: str,
    limit: int = 10,
    types: Annotated[list[str] | None, "Filter content by types"] = None,
) -> DsviewContentList:
    """
    Search papers, blog posts, repositories, courses and other contents
    of the knowledge base related to the search term.
    It is performed using semantic and fuzzy search on the title and
    summary of contents within the database. This is one of the two
    entrypoints in the knowledge graph.

    Carefull the query index are updated only every hour, so it may
    not return the most fresh information, `query_content` should be
    used to get the last ingested contents.
    """

    with Session(db.engine) as db_session:
        extraction_index = get_extraction_index()

        filters = _build_type_filter(
            "content_type", types, list(extraction_config.content_types.values())
        )

        result = extraction_index.query_with_rff(search_term, limit, filters=filters)

        contents = []

        for content_id in result.index:
            input_content = db_session.get(InputContent, content_id)
            if input_content is None:  # deleted since the index was built
                continue

            extraction_result = db_session.get(ExtractionResult, content_id)
            contents.append(build_dsview_content(input_content, extraction_result))

        return DsviewContentList(contents=contents)


class DsviewTopic(BaseModel):
    id: int
    type: str
    name: str
    description: str


class DsviewTopicList(BaseModel):
    topics: list[DsviewTopic]


@mcp.resource("config://topic_types")
def get_topic_types() -> str:
    """Retrieve all possible topic types"""
    types = list(extraction_config.topic_categories.values())
    return json.dumps(types)


@mcp.resource("topic://{topic_id}", mime_type="application/json")
def topic_resource(topic_id: int) -> DsviewTopic:
    """Topic of the knowledge base: concept, tool, library, ..."""
    with Session(db.engine) as db_session:
        topic = db_session.get(ExtractionTopic, topic_id)

        if topic is None:
            raise ResourceNotFoundError(f"Topic id {topic_id} was not found")

        return DsviewTopic(**topic.model_dump(exclude=["embedding"]))


@mcp.tool(annotations=READ_ONLY)
def get_connected_topics(content_id: int) -> DsviewTopicList:
    """
    Topics (concepts, tools, libraries) mentioned in one
    content, with their description.

    Also usefull to iteratively explore the knowledge graph,
    while still getting in depth information about the nodes.
    """
    with Session(db.engine) as db_session:
        extraction_result = db_session.get(ExtractionResult, content_id)

        if extraction_result is None:
            raise ToolError(
                f"Content id {content_id} extraction result was not found in database"
            )

        topics = []

        for topic in extraction_result.topics:
            topics.append(DsviewTopic(**topic.model_dump(exclude=["embedding"])))

        return DsviewTopicList(topics=topics)


@mcp.tool(annotations=READ_ONLY)
def search_topic(
    search_term: str,
    limit: int = 10,
    types: Annotated[list[str] | None, "The type of topic to search for"] = None,
) -> DsviewTopicList:
    """
    Search topics (concepts, tools, libraries) in the
    knowledge graph. This method uses both semantic and orthographic distance to find the
    most relevant topics.

    Carefull the query index are updated only every hour, so it may
    not return the most fresh information, `query_content` should be
    used to get the last ingested contents.
    """

    with Session(db.engine) as db_session:
        topics_index = get_topics_index()

        filters = _build_type_filter(
            "type", types, list(extraction_config.topic_categories.values())
        )

        result = topics_index.query_with_rff(search_term, limit, filters=filters)

        topics = []

        for topic_id in result.index:
            topic = db_session.get(ExtractionTopic, topic_id)
            if topic is None:  # deleted since the index was built
                continue

            dsview_topic = DsviewTopic(**topic.model_dump(exclude=["embedding"]))

            topics.append(dsview_topic)

        return DsviewTopicList(topics=topics)


# Deep explore tool, only returns ids and title
# Give and understanding about structure bfs
# What about cycles (prohibit them implicitely)


class GraphNode(BaseModel):
    id: int
    kind: Literal["topic", "content"]
    label: str = Field(description="Title for a content node, name for a topic.")
    type: str


class NeighborNode(GraphNode):
    distance: int = Field(description="How far away from query node")


class Neighborhood(BaseModel):
    nodes: list[NeighborNode]
    total_nodes: int = Field(description="Neighborhood size before truncation")


@mcp.tool(annotations=READ_ONLY)
def explore_graph(
    node_id: int,
    node_kind: Literal["topic", "content"],
    radius: int = 3,
    # At most 200, to stay under the result size limit of MCP clients
    limit: Annotated[int, Field(ge=1, le=200)] = 100,
) -> Neighborhood:
    """
    Explore related topics and contents: the neighborhood
    of a node in the knowledge graph. Handle both topics
    nodes and content nodes. The output contains a list of
    nodes and their distance to the origin node, closest
    and most connected first. Beyond `limit` nodes the list
    is truncated, and `total_nodes` gives the full count.

    It is usefull to quickly deeply explore the
    neighborhood of a node and get a sense of the
    information stored in the knowledge graph.

    Because it returns few information on the content
    of the nodes in the neighborhood, it should most of the time
    be used in combinaison with more in depth exploration.
    For example using the `get_content` tool on content nodes
    or the `get_connected_contents` tool on topic nodes, to get
    detailed information on the most relevant nodes in the
    neighborhood (depending on the user query).
    """
    graph = get_graph()

    try:
        results = get_node_neighborhood(graph, node_id, node_kind, radius=radius)
    except ValueError as error:  # igraph: no such vertex
        raise ToolError(
            f"{node_kind.capitalize()} id {node_id} was not found in the graph"
        ) from error

    results.sort(key=lambda result: (result[1], -result[0].degree()))

    nodes = []

    for node, distance in results[:limit]:
        node_attributes = node.attributes()
        node_attributes["id"] = node_attributes["name"].split("_")[1]
        node_attributes["distance"] = distance

        nodes.append(NeighborNode(**node_attributes))

    return Neighborhood(nodes=nodes, total_nodes=len(results))


class RankedNode(GraphNode):
    score: float


class NodeRanking(BaseModel):
    nodes: list[RankedNode]


@mcp.tool(annotations=READ_ONLY)
def get_nodes_ranking(
    metric: Literal["betweenness", "degree", "pagerank"] = "betweenness",
    node_kind: Literal["content", "topic"] | None = None,
    limit: int = 20,
) -> NodeRanking:
    """
    Rank the most important, central or core topics and
    contents of the knowledge graph with regards to a graph metric. The default metric
    is betweenesss centrality. The output will contain a list
    of node ordered based on the score attribute.

    This can be used to identify what is the core knowledge stored
    in the graph. It can be filtered on only contents or topics.

    Betweenness centrality is the most relevant scoring metric, as the
    underlining graph is created iteratively with a focus on having
    a connected graph, this score allows to surface the core topics
    or most crucial contents. It can also be used to prioritize, when
    the author asks what they should read next (when this tool is combined
    with anoter get tool to get the full node information).

    Degree score should only be used with node_kind equal to "topic", in
    this setup it will surface the most mentionned topics, and can also
    be usefull to get an idea of important topics in the graph.
    """
    graph = get_graph()

    results = get_ranked_nodes(
        graph,
        metric,
        node_kind=node_kind,
        limit=limit,
    )

    nodes = []
    for node, score in results:
        node_attributes = node.attributes()
        node_attributes["id"] = node_attributes["name"].split("_")[1]
        node_attributes["score"] = score

        nodes.append(RankedNode(**node_attributes))

    return NodeRanking(nodes=nodes)


def build_app() -> Starlette:
    """Streamable HTTP app.

    Requests with a `Host` header other than localhost or one listed in
    `MCP_ALLOWED_HOSTS` (comma-separated) are refused.
    """
    extra_hosts = os.getenv("MCP_ALLOWED_HOSTS", "").split(",")
    allowed_hosts = ["localhost:*", "127.0.0.1:*"]
    allowed_hosts += [host.strip() for host in extra_hosts if host.strip()]

    return mcp.streamable_http_app(
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(allowed_hosts=allowed_hosts),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(build_app(), host="0.0.0.0", port=8000)
