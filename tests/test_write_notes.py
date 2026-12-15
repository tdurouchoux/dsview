from datetime import date

import frontmatter
import pytest
from sqlmodel import Session

from dsview.db.schemas import InputContent
from dsview.db.schemas.extraction_schema import (
    ContentTopicRelation,
    ExtractionResult,
    ExtractionTopic,
)
from dsview.extraction.topic_er import TopicMerge
from dsview.obsidian.obsidian_utils import (
    get_content_path,
    get_topic_link,
    get_topic_path,
)
from dsview.obsidian.write_notes import (
    update_content_note_metadata,
    update_topic_note,
    write_and_update_topic_list_notes,
    write_content_note,
    write_topic_note,
)


@pytest.fixture
def topic(session: Session) -> ExtractionTopic:
    """A topic with its note already on disk, as an earlier ingestion left it."""
    extraction_topic = ExtractionTopic(
        name="BigQuery", type="Platform", description="a warehouse"
    )
    session.add(extraction_topic)
    session.commit()

    write_topic_note(extraction_topic, session)

    return extraction_topic


def link_content(
    session: Session, topic: ExtractionTopic, title: str, topics: list[str]
) -> InputContent:
    """Link a content to `topic` and write its note embedding `topics`, in order."""
    content = InputContent(
        link=f"https://example.com/{title}", upload_date=date(2026, 1, 1)
    )
    session.add(content)
    session.commit()

    session.add(
        ExtractionResult(
            content_id=content.id,
            title=title,
            content_type="Blog post",
            summary="summary",
            embedding=None,
        )
    )
    session.add(ContentTopicRelation(content_id=content.id, topic_id=topic.id))
    session.commit()

    body = "## Topics\n\n" + "\n\n".join(
        get_topic_link(name, "Platform") for name in topics
    )
    note_path = get_content_path(title, "Blog post")
    note_path.parent.mkdir(parents=True, exist_ok=True)

    with open(note_path, "w") as note_file:
        frontmatter.dump(frontmatter.Post(body), note_file)

    return content


def rename(session: Session, topic: ExtractionTopic, name: str, type_: str):
    topic.name = name
    topic.type = type_
    session.commit()


# --- update_topic_note --------------------------------------------------------


def test_renamed_topic_note_moves_and_content_embeds_follow(session, vault, topic):
    # the merged topic is the *last* embed: frontmatter strips the trailing
    # newlines, so a match on "link\n\n" would silently miss it
    link_content(session, topic, "Title A", ["Pandas", "BigQuery"])
    rename(session, topic, "Google BigQuery", "Tool")

    update_topic_note(topic, "BigQuery", "Platform", session)

    assert not get_topic_path("BigQuery", "Platform").exists()
    assert get_topic_path("Google BigQuery", "Tool").exists()

    note = frontmatter.load(get_content_path("Title A", "Blog post"))
    assert get_topic_link("BigQuery", "Platform") not in note.content
    assert get_topic_link("Google BigQuery", "Tool") in note.content
    assert get_topic_link("Pandas", "Platform") in note.content


def test_merge_keeping_name_and_type_rewrites_the_note_in_place(session, vault, topic):
    # 40% of real merges keep the candidate's name, so the note deleted as "old"
    # is the one being written again
    topic.description = "a merged warehouse"
    session.commit()

    update_topic_note(topic, "BigQuery", "Platform", session)

    note_path = get_topic_path("BigQuery", "Platform")
    assert note_path.exists()
    assert frontmatter.load(note_path).content == "a merged warehouse"


def test_missing_content_note_is_skipped(session, vault, topic):
    link_content(session, topic, "Title A", ["BigQuery"])
    get_content_path("Title A", "Blog post").unlink()
    rename(session, topic, "Google BigQuery", "Tool")

    update_topic_note(topic, "BigQuery", "Platform", session)

    # the ingestion is not aborted, and the renamed topic note is still written
    assert get_topic_path("Google BigQuery", "Tool").exists()


# --- write_and_update_topic_list_notes ----------------------------------------


def test_merged_topic_is_updated_even_once_the_session_is_flushed(
    session, vault, topic
):
    link_content(session, topic, "Title A", ["BigQuery"])
    rename(session, topic, "Google BigQuery", "Tool")

    # the commit above flushed, so inspect(topic).modified is False: routing must
    # come from the merge list, not from ORM state
    write_and_update_topic_list_notes(
        [topic], [TopicMerge(topic.id, "BigQuery", "Platform")], session
    )

    assert not get_topic_path("BigQuery", "Platform").exists()
    note = frontmatter.load(get_content_path("Title A", "Blog post"))
    assert get_topic_link("Google BigQuery", "Tool") in note.content


def test_unmerged_topic_is_only_written(session, vault, topic):
    content = link_content(session, topic, "Title A", ["BigQuery"])
    note_before = get_content_path("Title A", "Blog post").read_text()

    write_and_update_topic_list_notes([topic], [], session)

    assert get_topic_path("BigQuery", "Platform").exists()
    assert get_content_path("Title A", "Blog post").read_text() == note_before
    assert content.id is not None


# --- update_content_note_metadata ----------------------------------------------


def test_update_content_note_metadata_rewrites_frontmatter_in_place(
    session, vault, topic
):
    content = link_content(session, topic, "Title A", ["BigQuery"])
    content.already_read = True
    content.read_priority = 0
    content.relevance = 4
    session.commit()

    extraction_result = ExtractionResult(
        content_id=content.id,
        title="Title A",
        content_type="Blog post",
        summary="summary",
        embedding=None,
    )

    update_content_note_metadata(content, extraction_result)

    note = frontmatter.load(get_content_path("Title A", "Blog post"))
    assert note["already_read"] is True
    assert note["relevance"] == 4
    # the topic embed written by link_content is untouched
    assert get_topic_link("BigQuery", "Platform") in note.content


def test_update_content_note_metadata_skips_missing_note(session, vault, topic):
    content = link_content(session, topic, "Title A", ["BigQuery"])
    get_content_path("Title A", "Blog post").unlink()

    extraction_result = ExtractionResult(
        content_id=content.id,
        title="Title A",
        content_type="Blog post",
        summary="summary",
        embedding=None,
    )

    # must not raise, mirroring update_topic_note's "log and continue" behavior
    update_content_note_metadata(content, extraction_result)

    assert not get_content_path("Title A", "Blog post").exists()


# --- creation dates (frontmatter `date`, read by Quartz) -----------------------


def test_content_note_date_is_its_upload_date(session, vault):
    content = InputContent(link="https://example.com/a", upload_date=date(2025, 3, 4))
    session.add(content)
    session.commit()
    extraction_result = ExtractionResult(
        content_id=content.id,
        title="Title A",
        content_type="Blog post",
        summary="summary",
        embedding=None,
    )

    write_content_note(content, extraction_result)

    note = frontmatter.load(get_content_path("Title A", "Blog post"))
    assert note["date"] == "2025-03-04"


def test_topic_note_date_is_its_earliest_content_upload_date(session, vault, topic):
    later = link_content(session, topic, "Title A", ["BigQuery"])
    earlier = link_content(session, topic, "Title B", ["BigQuery"])
    later.upload_date = date(2026, 5, 1)
    earlier.upload_date = date(2025, 2, 1)
    session.commit()

    write_topic_note(topic, session)

    note = frontmatter.load(get_topic_path("BigQuery", "Platform"))
    assert note["date"] == "2025-02-01"


def test_topic_note_date_sees_relation_not_yet_committed(session, vault, topic):
    # during ingestion the notes are written before the extraction is committed
    content = InputContent(link="https://example.com/new", upload_date=date(2025, 7, 8))
    session.add(content)
    session.commit()
    session.add(
        ExtractionResult(
            content_id=content.id,
            title="New",
            content_type="Blog post",
            summary="summary",
            embedding=None,
        )
    )
    session.add(ContentTopicRelation(content_id=content.id, topic_id=topic.id))

    write_and_update_topic_list_notes([topic], [], session)

    note = frontmatter.load(get_topic_path("BigQuery", "Platform"))
    assert note["date"] == "2025-07-08"


def test_topic_without_content_has_no_date(session, vault, topic):
    note = frontmatter.load(get_topic_path("BigQuery", "Platform"))

    assert "date" not in note.metadata
