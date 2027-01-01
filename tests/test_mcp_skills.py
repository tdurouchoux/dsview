"""Skills served by the MCP server, read as a client would."""

import re

import anyio
import pytest
from mcp.client import Client
from mcp.extensions.skills.client import SkillsClientExtension

from dsview.mcp import server

SKILL_URIS = ["skill://explore/SKILL.md", "skill://search/SKILL.md"]


def with_client(use):
    async def run():
        async with Client(server.mcp, extensions=[SkillsClientExtension()]) as client:
            return await use(client, client.extension(SkillsClientExtension))

    return anyio.run(run)


def test_server_lists_its_skills():
    skills = with_client(lambda _, skills: skills.list_skills()).skills

    assert sorted(skill.uri for skill in skills) == SKILL_URIS
    for skill in skills:
        # Limit of the Agent Skills specification
        assert 0 < len(skill.frontmatter["description"]) <= 1024


@pytest.mark.parametrize("uri", SKILL_URIS)
def test_skill_loads_and_only_names_existing_tools(uri):
    async def load(client, skills):
        skill = (await skills.get_skill(uri)).skill
        skill_md = await skills.read_file(skill, uri)
        tools = (await client.list_tools()).tools
        return skill_md.text, {tool.name for tool in tools}

    text, tools = with_client(load)

    # Calls are written as `tool_name` or `tool_name(arguments)`
    named = set(re.findall(r"`((?:get|query|search|explore)_\w+)[`(]", text))
    assert named - {"search_term"} <= tools
    assert "search_topic" in named
