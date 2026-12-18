# Architecture and trust boundaries

StegaLight is a layered optical attribution research system, rather than a generic endpoint security product.

## Data flow

1. An authorized operator configures an identity and, where enabled, enrolls a tenant seat.
2. The compact payload and error-correcting representation drive a periodic optical residual, served to a rendering endpoint.
3. The browser or native overlay applies the visible-light perturbation to displayed pixels. Appearance and robustness trade against each other.
4. An authorized investigator uploads a suspected capture. Geometric acquisition, display detection, scale search, folding and optional temporal recovery produce candidate optical observations.
5. Error correction, optical gating and optional tenant authentication evaluate the candidate. A failure is reported as a miss, not an attribution.
6. The registry and investigation workflow can associate recovered identifiers with enrolled devices, store an incident and export evidence. Optional signed webhook deliveries integrate with a private SOC pipeline.

## Component boundaries

| Directory | Responsibility |
| --- | --- |
| `core_crypto_ecc` | Classical codeword/payload representation, error correction and optical codec. |
| `steganet_ml` | Encoder/decoder, optical basis, synthetic backgrounds, differentiable camera simulator, alignment and calibration. |
| `decoder_api` | API, admin/session authentication, tenant authentication, image/video orchestration, registry, evidence and SIEM. |
| `desktop_agent` | Win32 layered overlay, luminance-adaptive compositor, client configuration and optional watchdog. |
| `web_sdk` | Browser rendering. |
| `cinema_engine` | Content-adaptive video experiments, registration and temporal processing. |

The desktop's server-backed build deliberately excludes the neural stack; only the server needs model inference dependencies. Offline source-based behavior differs from the packaged client.

## Trust model

- Neither the screen nor the camera is assumed to preserve a pristine signal.
- Optical detection confidence is not equivalent to cryptographic authentication. Classic public carriers and CRCs are not authentication.
- A seat or registry mapping is administrative evidence; it must be current and independently validated. The encoded machine field may collide in the classical mode, and timestamps can wrap.
- HMAC-authenticated evidence bundles verify integrity and origin with a shared secret, not public-key nonrepudiation. Anyone holding the signing key can construct a valid HMAC.
- A recovered identity is not a determination of intent or the identity of the camera operator.
- The server, enrollment process, keys, endpoint policy and physical environment all require appropriate trust controls.

See [Security](../SECURITY.md) for isolation and reporting. The chronological reports describe major implementation changes; they are not a replacement for an independent deployment-specific assessment.

