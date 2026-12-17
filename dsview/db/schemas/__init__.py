from .content_schema import (
    INPUT_CONTENT_SCHEMA,
    FailedIngestion,
    InputContent,
    VaultCommit,
)
from .extraction_schema import (
    EXTRACTION_SCHEMA,
    ContentTopicRelation,
    ERComparison,
    ExtractionLink,
    ExtractionResult,
    ExtractionTag,
    ExtractionTopic,
)
from .labels_schema import (
    LABELS_SCHEMA,
    ContentTypeLabels,
    ERLabels,
    LabelledContent,
    LinksLabels,
    TagLabels,
    TitleLabels,
    TopicsLabels,
)
from .schema_utils import drop_tables

SCHEMAS = (INPUT_CONTENT_SCHEMA, EXTRACTION_SCHEMA, LABELS_SCHEMA)

__all__ = [
    "LABELS_SCHEMA",
    "SCHEMAS",
    "ContentTopicRelation",
    "ContentTypeLabels",
    "ERComparison",
    "ERLabels",
    "ExtractionLink",
    "ExtractionResult",
    "ExtractionTag",
    "ExtractionTopic",
    "FailedIngestion",
    "InputContent",
    "LabelledContent",
    "LinksLabels",
    "TagLabels",
    "TitleLabels",
    "TopicsLabels",
    "VaultCommit",
    "drop_tables",
]
