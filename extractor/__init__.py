"""Backend package for the Enterprise Document Audit & Structured Extractor.

Modules:
    config    - secure environment loading (.env) and model settings
    schemas   - domain definitions: prompts and few-shot ExampleData templates
    loaders   - text extraction from uploaded .txt / .pdf / .docx files
    pipeline  - the langextract + OpenAI gpt-4o-mini extraction run
    audit     - source-grounding verification and result serialization
"""
