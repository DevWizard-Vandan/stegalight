# Phase 1 verification

Verified on November 12, 2026 with Windows, Python 3.11.9, NumPy 2.4.6,
SciPy 1.17.1, OpenCV 5.0.0, reedsolo 1.7.0, Pillow 13.0.0, and pytest 9.2.0.
Dependencies are recorded in `requirements-lock.txt`.

## Results at max_delta=6.0

| Scenario | PSNR of marked screen | Raw BER before ECC | Exact payload recovery |
|---|---:|---:|---:|
| Clean 1920×1080 light dashboard | 42.93 dB | 0% | Yes |
| Clean 1920×1080 dark dashboard | 41.73 dB | 0% | Yes |
| 10 damaged 960×540 crops, both themes | Same source screens | 0–1.5625% | 10/10 |
| 8 additional payloads, damaged crops | Not aggregated | 0–2.34375% | 8/8 |
| 4 scale/rotation cases | Not aggregated | Recovery checked | 4/4 |

The primary payload is user **4829**, machine **BLR-FIN-09** (CRC16 ID
**37637**), timestamp **31415**. Every successful recovery matches all three
fields, including timestamp. Post-correction payload BER is **0%** in every
recovery test. Source-screen PSNR exceeds the requested 38 dB in both themes.
PSNR here measures embedding distortion, not the additional blur/JPEG damage.

The primary crop tests retain exactly 960×540 pixels: 25% of the original area.
Five seeded random offsets are used independently in both themes:
(698,510), (566,227), (786,266), (92,344), and (425,387).
Each crop is blurred with Gaussian sigma=1.0 and then JPEG encoded at quality=60
with explicit 4:2:0 subsampling. No crop coordinates or reference bits are
given to the decoder. Raw BER is independently compared with the true encoded
128-bit block. Estimated per-bit SNR for these ten captures is **6.20–9.08 dB**.

Similarity tests cover scale/rotation pairs (0.9,4°), (1.15,-7°), (0.8,12°),
and (1.0,180°), followed by an arbitrary crop. Scale error is below 0.005 and
rotation error below 0.15° in every case. These tests do not combine geometric
distortion with JPEG compression.

## Test coverage

`python -m pytest -v`: **41 passed**.

Coverage includes serialization order and field limits; published CRC check
vectors; CRC rejection of an RS-valid malformed payload; 256 random noise
blocks; random payload roundtrips; up to four fully corrupted RS symbols;
25 random bit flips within four bytes; eight low-confidence byte erasures;
UTC/IST timestamp wrapping and boundary cases; carrier orthogonality and band
limits; tone-reservation preservation of data coefficients; residual bounds
and arbitrary dimensions; both UI themes; damaged crops; unseen payloads;
similarity acquisition; unmarked-image rejection; and malformed inputs.

## Requirement qualification

The requested guarantee for **25 arbitrary random bit flips** is incompatible
with the specified RSCodec(nsym=8). A byte-oriented RS(16,8) code guarantees
only four erroneous byte symbols. The test suite explicitly demonstrates this
limit rather than reporting a fabricated guarantee. If reliable byte erasures
are available, the bound is `2*errors + erasures <= 8`.

CRC8 reduces accidental false acceptance; it cannot make false positives
impossible and supplies no adversarial authentication. The 100% recovery rate
above describes these synthetic test cases. It is not a real-camera or live
WhatsApp success-rate claim.

Only Phase 1 was implemented. The original architecture file was preserved.
No Phase 2 models or training dependencies were introduced.

Raw per-scenario measurements are generated in `artifacts/phase1_metrics.json`;
the verbose test log is saved in `artifacts/pytest_phase1.txt`.
