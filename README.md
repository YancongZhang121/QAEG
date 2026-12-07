# QAEG

Architecture design and core implementation of **QAEG: Query-Anchored Asymmetric Evidence Governance for Faithful Retrieval-Augmented Generation**.

## Overview

QAEG organizes context-faithful retrieval-augmented generation around explicit evidence roles. Its core workflow consists of query anchoring, separate context and parametric-memory views, evidence auditing, and context-bounded generation.

Retrieved context serves as answer evidence. Explicit parametric-memory triples are used only for auditing, with compact audit metadata passed to the final generator.

## Current release

This release provides the architectural design, core implementation, and accompanying data files. Certain supporting materials involve ongoing, unpublished research and are currently subject to disclosure restrictions; these materials are therefore not included in this release.

| Path | Description |
| --- | --- |
| `pipeline.py` | Main QAEG workflow |
| `modules.py` | Evidence construction, retrieval, auditing, and generation components |
| `prompts.py` | Prompt templates |
| `datas/` | Accompanying data files |

## Reproducibility and supporting materials

The original experiments were conducted using language models deployed locally in our laboratory and accessed through a local model-serving interface.

Reproducibility guidance, deployment and API-integration details, and additional supporting materials will be updated as they are organized for public release.

**Coming soon.**
