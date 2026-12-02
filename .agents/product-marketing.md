# Product marketing context

**Document version:** v1
**Last updated:** 2026-12-03
**Status:** Code-backed draft for maintainer review; audience assumptions are unvalidated.

## Product overview

Enterprise RAG Boilerplate is a Python/FastAPI reference backend for inspecting document ingestion, metadata-filtered retrieval and cited answers. Local SQLite, deterministic lexical feature hashing and extractive generation let developers follow the pipeline before configuring provider services. It is a source repository, not a hosted product. Pricing and commercial licensing have not been established; no standalone LICENSE is present.

## Audience and jobs

Intended readers are Python developers and AI application engineers prototyping document assistants or debugging retrieval. They want to run a complete local path, inspect evidence, reproduce a failure and swap adapters. Company size, buying roles and market demand are not validated. Teams seeking managed operations, turnkey enterprise authorization or demonstrated semantic quality are outside the current fit.

## Problems and alternatives

The developer problem addressed is the gap between an architecture diagram and an executable ingestion/query example. Alternatives include hand-written scripts, other RAG starter repositories and managed retrieval services. No comparative benchmark, customer research or superiority evidence is available. Do not claim competitors are slower, less secure or more expensive.

## Positioning and evidence

Lead with: “Run document ingestion, filtered retrieval and cited answers on your laptop.” Explain local lexical/extractive behavior immediately. Point readers to `scripts/demo.py`, `scripts/evaluate.py`, `examples/corpus/` and the API implementation. The differentiating adoption path is an inspectable local pipeline with source filtering and executable synthetic checks, followed by explicit provider configuration. Do not claim uniqueness.

## Objections and limits

- Semantic search: local hashing measures lexical overlap; OpenAI embeddings require separate configuration and evaluation.
- Enterprise deployment: user/tenant authorization, rate limits and operational controls require additional work.
- Quality: synthetic fixture scores are regression evidence only; the verifier is heuristic.
- Licensing: owner clarification is needed before adoption/redistribution; do not imply an open-source grant.

## Language and voice

Use concrete verbs, copyable commands and named limitations. Say “reference backend,” “synthetic regression,” “source contexts,” and “extractive answers.” Avoid “production-ready,” “hallucination-free,” “secure by default,” “best,” compliance claims, fabricated testimonials, adoption numbers and client logos. There are no collected customer quotations; do not invent them.

## Goals and proof

Primary reader action: run the demo, inspect contexts, then run evaluation. No adoption/conversion metrics or customer results are established. Report only observed commands and their actual outcomes; distinguish local validation from live-provider verification.

## Learnings

No campaign or customer research findings recorded.

## Changelog

- v1 (2026-12-03) — Initial context grounded in the approved developer upgrade and repository behavior; assumptions and unsupported claims explicitly bounded.
