---
name: explore
description: Explore what is connected to a concept, framework or content in the user's dsview knowledge graph, and explain how things relate. Use for "/kb explore transformers", "what's connected to X in my notes", "explore related topics to X", "where have I seen framework X used", or "what should I read next about X". For a plain list of what is stored on a subject ("what do I have on X"), use the search skill instead.
---

# Explore the dsview knowledge graph

Map the neighborhood of a concept and explain *how* things relate: the connections are the point,
not the inventory.

1. **Find a seed node.** Use `search_topic` and `search_content`, and pick the best match: usually
   a topic if X is a concept, framework or technique, a content if X names a paper or document.
2. **If nothing matches well, widen before giving up.** Try one or two variations of X (synonym,
   more general category, library implementing it). If nothing relevant turns up, say that X
   doesn't appear to be in the knowledge base: a loosely related seed gives a misleading
   exploration. You may offer the closest area found, clearly labelled as a substitute.
3. **Map the neighborhood** with `explore_graph(node_id, node_kind, radius=3)`. It returns nodes
   and their distance to the seed, but little detail: use it to decide where to look next. Only
   the closest nodes are returned when there are more than its `limit`, see `total_nodes`.
4. **Enrich what matters:**
   - where a topic is used: `get_connected_contents(topic_id)`
   - what a content is about: `get_connected_topics(content_id)`
   - full detail of one content: `get_content(content_id)`
5. **For "what is core or important"**, add `get_nodes_ranking`: `betweenness` (default) surfaces
   the most crucial connecting nodes, `degree` with `node_kind="topic"` the most mentioned topics.
   These rankings cover the whole graph, not the neighborhood of the seed.

## Response

Group by how things relate to the seed:

```
[1-2 sentences framing the neighborhood found around X]

**Directly connected**
- [Node name](link if content) — [upload_date if content] — [the relationship]

**Related via [shared topic or content Y]**
- [Node name](link if content) — [upload_date if content] — [how it connects through Y]
```

- Every item says *how* it connects, not only that it showed up nearby.
- Never invent a title, link, id, date or relationship. Report only what a tool returned.
- Synthesize instead of dumping tool JSON.
- Answer in the language the user wrote in.
