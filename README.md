# QAEG

Core implementation of **QAEG: Query-Anchored Asymmetric Evidence Governance for Faithful Retrieval-Augmented Generation**.

## Overview

QAEG studies context-faithful retrieval-augmented generation through explicit evidence roles. The framework uses query anchors to organize evidence requirements, constructs separate context and parametric-memory views, and supplies compact audit metadata to context-bounded generation.

The core workflow consists of:

1. **Query anchoring:** identify ambiguity and formulate evidence requirements.
2. **Dual-view construction:** build context-directed and independent parametric-memory views.
3. **Evidence auditing:** assess coverage, grounding, completeness, and conflict.
4. **Context-bounded generation:** generate an answer supported by the supplied context, or abstain when support is insufficient.

Explicit parametric-memory triples are used for auditing rather than passed to the final generator as answer evidence.

## Repository scope

The original experiments were conducted using language models deployed locally in our laboratory, with inference accessed through a local model-serving interface.

The current release provides the core architecture and basic guidance for configuring a reproduction environment. Experiment-specific batch runners, baseline orchestration, and the full set of analysis scripts are outside the scope of this release.

Certain implementation and deployment details relate to ongoing, unpublished research and are subject to current disclosure restrictions. These details are therefore not included in this public release.

Further details on model deployment, serving-interface integration, and reproduction workflows will be added as the deployment documentation and supporting code are organized.

## Main files

| File | Description |
| --- | --- |
| `pipeline.py` | Main QAEG workflow |
| `modules.py` | Evidence construction, retrieval, auditing, and reasoning components |
| `prompts.py` | Prompt templates |
| `evaluate.py` | Answer normalization and evaluation helpers |
| `__init__.py` | Package entry point |
| `requirements.txt` | Third-party dependency list |

## Environment configuration

Using the core modules requires a compatible LLM backend, project utility modules, an embedding model, and appropriately formatted input data. The code expects `LLMBackend`, `FormatConverter`, and `logger` through its project imports; these are separate from third-party package installation.

Configure the inference endpoint, model identifier, model access credentials where applicable, and local model/data paths for your environment. API adapters need to preserve the expected request/response format and sampling parameters.

## Evaluation notes

For comparisons with the paper, align the model checkpoint, dataset variant, supplied context, answer options, decoding configuration, and evaluation protocol. Record the inference backend and model revision as well as sampling settings.

Outputs can vary across model versions, serving configurations, numerical precision, and stochastic decoding. Meaningful comparisons require checking these conditions alongside the implementation and data configuration.

