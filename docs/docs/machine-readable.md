# Reading these docs with an agent

The human pages and machine-readable pages come from the same Sphinx sources.
The build publishes `llms.txt`, `llms-full.txt`, and a Markdown version of each
page at `page.html.md`. HTML metadata links to the page's Markdown alternative
and the documentation index.

Start at `/llms.txt`, follow the relevant tutorial or API entry, and read
[sources and verification](sources.md) before relying on a signature or default.
The full-text export is available for tools that need the entire manual; most
questions need only a few pages.

## Export format

The [llms.txt proposal](https://llmstxt.org/) describes a small Markdown index and
linked Markdown pages.

The `sphinx_llm.txt` extension exports the written pages with model calls and
generated summaries disabled.

## Authority and scope

- Tutorial notes record which examples were checked and which plots show
  historical results.
- The [team wiki](knowledge.md) holds dated array state, operational decisions,
  recipe corrections and retractions. Consult it before interpreting an old plot
  as evidence about today's instrument.
- Follow the repository's contribution instructions when updating these pages.
- Deployment and hardware changes require the relevant human approval. A command
  labelled dry-run must be checked for filesystem and registry side effects too.
