---
name: search
description: Search the user's dsview knowledge base for what is stored on a subject (papers, blog posts, repositories, courses, topics). Use for "/kb polars", "what do I have on X", "what have I read about X", "what do I already know about X", or any lookup in the user's own notes rather than on the web, even if "dsview" or "knowledge base" isn't said. For relationships between things ("what is connected to X"), use the explore skill instead.
---

# Search the dsview knowledge base

Surface what is already stored on a subject: actual contents, with links the user can open.
Coverage matters more than depth, this is a lookup and not a deep dive.

A single query rarely has the best recall: the right content is often filed under a slightly
different word than the one the user typed (an acronym, a library name instead of the general
concept, a narrower or broader term). Treat the first search as a starting point.

1. **First pass.** Call `search_content` and `search_topic` with the user's phrase as
   `search_term`. A few words is enough, both do semantic and fuzzy matching.
2. **Go from topic to full content list.** `search_content` only returns its best matches. For the
   topics that clearly match what the user means, call `get_connected_contents(topic_id)`: it
   returns *every* content linked to the topic.
3. **Cast a wider net.** Without waiting for an empty result, run one or two more searches with a
   variation of the term (synonym, underlying library, broader or narrower phrasing), unless the
   subject is very specific. More than that adds little.
4. **If recency matters** ("latest", "just added"), also call `query_content` with
   `date_ordering="desc"`: the search indices only refresh hourly.
5. Merge the results of all calls and remove duplicates by content id.

## Response

Lead with a short synthesis, then list the contents:

```
[2-4 sentences on what the knowledge base holds on this subject]

- [Content title](link) — [upload_date] — [one line on why it matched / what it covers]
```

Only mention a matched topic on its own if it adds something the content list doesn't, such as a
topic with no content linked.

- Never invent a title, link, id or date. Report only what a tool returned; if nothing relevant
  turns up after widening the search, say so plainly.
- Synthesize instead of dumping tool JSON.
- Answer in the language the user wrote in.
