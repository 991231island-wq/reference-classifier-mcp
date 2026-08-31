# API Call Accounting Policy

Reference Classifier treats model/API calls as the portable accounting unit.

Track, when available:
- reference analysis calls
- classification calls
- format repair calls
- provider retry calls
- adaptive split activity
- actual total calls
- minimum calls avoided by cache/checkpoint reuse

A policy cache hit should normally mean zero new reference-analysis calls for that classification operation.

A resume should normally avoid reprocessing successfully completed batches.

Actual total can be larger than the planned minimum because retries, format repair, or adaptive split may add calls.

Do not convert calls to provider-specific points, money, credits, or tokens unless the user explicitly asks for
a provider-specific estimate and an accepted pricing rule is available.
