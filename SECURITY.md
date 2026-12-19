# Security

- API keys come only from the `OPENAI_API_KEY` environment variable.
- Nothing leaves the device without explicit `consent=True`.
- Handwriting datasets require writer consent (`DatasetBuilder` enforces it).
- Report issues privately to the maintainer; do not open public issues
  containing personal handwriting samples.
