# Initial open-source release — Phase 11.5

This release packages StegaLight's existing research history and the latest Phase 11.5 implementation under Apache-2.0. It is an experimental source release, not a production certification.

## Included

- Classical optical codec, StegaNet, web SDK, Windows overlay, cinema engine, forensic service and regression tests.
- Phase 11/11.5 improvements, deployment examples and the signed evidence-bundle verifier.
- Research reports, installation, architectural, evaluation, model and contributor documentation.

## Model assets

If uploaded for this release, the original frozen weights and benchmark metrics are attached separately rather than stored in Git. See [the model card](MODEL_CARD.md) for exact SHA-256 checks. The raw private capture archive, local enrollment database, credentials, executable builds and logs are excluded.

## Reported verification

The Phase 11.5 report lists 340/340 passing test IDs and 23 matched protected hashes. The reported archive replay detected 6 of 13 real captures; seven remain misses. Selected warmed 12 MP photo calls finished under 1.7 seconds, but a first request exceeded 4 seconds. Testing and reproduction details are in [the report](../PHASE115_REPORT.md).

## Known limitations

Field success varies with camera, display, signal strength, geometry, glare and compression. No universal recovery, invisibility, false-positive, anti-tampering, evidentiary or production-latency guarantee is made.
