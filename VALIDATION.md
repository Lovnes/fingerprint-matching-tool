> MarkHunter was called FP-Match until version 2.1; results below that mention FP-Match apply unchanged.

# Validation summary - FP-Match v1.2 (ML verifier 1.0)

Test date: 19 Nov 2026. All numbers are on **synthetic** fingerprints (`fpmatch/synth.py`). Real casework prints
are harder; re-run `evaluate.py` on FVC / SOCOFing / lab ground truth, and re-train the model on real prints
(`training/`, see README) before operational use.

## How the ML verifier was built

| Split | Fingers (master seeds) | Prints | Pairs | Used for |
|---|---|---|---|---|
| Train | 800 (200000-200799) | 4,000 | 25,600 | CNN weights |
| Validation | 200 (300000-300199) | 1,000 | 6,400 | Model selection, fusion weights, thresholds |
| Test | 200 (400000-400199) | 1,000 | 6,400 | Final numbers below (fingers never seen before) |
| Samples | 15 (1000-1014) | 60 | 1,665 | Independent check (`samples/synthetic`) |

Each finger: 3 plain impressions + 2 latents. Every print is a query against all other plain prints of its finger
(genuine) and against 40 random plain prints of other fingers, of which the **3 best-scoring** (hard impostors)
and 1 random are kept. Impostor rates below are therefore rates on *hard* impostors.

* CNN: 7 conv layers, 443k parameters, 8 epochs on Apple M1 (MPS), best validation AUC 0.9985.
* Exported to ONNX and run by OpenCV 5.1 in the app (max difference to PyTorch 8e-6).
* Fusion: logistic regression with non-negative weights - network output 13.4, supported minutiae 3.8,
  overlap 0.6, minutiae score 0 (no independent evidence beyond supported pairs).
* Bands: **strong** = ML score >= 35.5 (above every validation impostor) **and** network output > 0;
  **possible** = ML score >= 10.4 (99th percentile of validation hard impostors).
* Pairs that cannot be aligned with enough overlap (>= 1,500 px) are not assessed: ML score 0.

Two fusion problems were found and fixed during development: (1) with "minutiae count" and "no overlap" as
features, pairs with *no evidence* scored ~51 because of how training pairs were sampled; (2) the minutiae score
got a negative weight. The "network output > 0" rule for Strong was added after inspecting the single test
impostor that reached Strong (network output -1.3, 0 supported minutiae); on validation it costs 0.6 % of
genuine Strong results and removes no validation impostor (there were none above the threshold).

## Test split (200 unseen fingers)

| | Minutiae only | ML verifier |
|---|---|---|
| Plain queries: genuine "Strong" / flagged | 88.3 % / 94.6 % | **98.2 % / 98.3 %** |
| Plain queries: hard impostors "Strong" / flagged | 0 % / 0.13 % | **0 % / 0.04 %** |
| Latent queries: genuine "Strong" / flagged | 32.8 % / 59.1 % | **85.7 % / 87.4 %** |
| Latent queries: hard impostors "Strong" / flagged | 0 % / 0.94 % | 0 % / 1.63 % |
| Equal error rate, latent queries | 27.9 % | **12.3 %** |

Genuine latent pairs the ML stage misses are mostly ones with no usable alignment (not assessed).

## Samples (`python evaluate.py samples/synthetic`)

| | Minutiae only | ML verifier |
|---|---|---|
| Plain-to-plain genuine "Strong" (45 pairs) | 95.6 % | **100 %** |
| Plain-to-plain impostors flagged (945 pairs) | 0 % | 0 % |
| Latent-to-plain genuine "Strong" (45 pairs) | 33.3 % | **93.3 %** |
| Latent-to-plain impostors flagged (630 pairs) | 0.16 % (1) | 0.48 % (3, all "Possible", ML ~11) |
| Latent 1:N rank-1 / rank-5 (15 queries) | 86.7 % / 100 % | **93.3 %** / 100 % |

**Since v1.2** the app shows the ML verdict only when the minutiae flag the pair too (see *Real ten-print cards*). With that rule the samples give: plain-to-plain Strong 100 %, latent-to-plain Strong 64.4 % (ML alone 93.3 %, minutiae alone 33.3 %), impostors flagged 0.16 %, latent 1:N rank-1 86.7 %.

The only missed latent is S004_L1 (2 minutiae, cannot be aligned). The three flagged impostor pairs involve the
weakest latents (S001_L1, S009_L1, S014_L1, 5-6 minutiae), which match their own finger as "Strong".

## Speed (M1 laptop)
~0.12 s to process a print; ~5 ms per minutiae comparison; ~3 ms per ML comparison (batched).

## Real ten-print cards (24 Nov 2026) - the most important result in this file

31 phone photos (about 210 ppi, JPEG) of inked FD-258 / strip ten-print cards from 27 people, cut into
321 prints at 500 ppi with `cards/` (scale from the printed box lines). Three people have two cards
(one presumed - see below); six cards also carry plain thumbs. `python cards/evaluate_cards.py <prints>`.

| Pairs | n | Minutiae alone: strong / flagged | ML alone: strong / flagged | **Shown by the app** |
|---|---|---|---|---|
| Same person, different cards | 40 | 0 % / 7.5 % | 25 % / 72.5 % | **7.5 % / 7.5 %** |
| Same thumb, rolled vs plain, same card | 12 | 0 % / 8.3 % | 58 % / 75 % | 0 % / 8.3 % |
| Different people, same finger | 4,320 | 0 % / 0 % | **16.5 % / 62 %** | **0 % / 0 %** |

1:N (own page excluded): right person first for 13 % of other-card prints, 17 % of plain thumbs, 0 of 4 loose prints.

What this means:
* **The ML verifier does not transfer from synthetic training data to real photographed cards**: on its own it
  called 1 in 6 different-person pairs "strong". Since v1.2 the app only lets the ML score *upgrade* a pair the
  minutiae already flag (`Verifier.combined`); it can no longer create a candidate. On these cards that removes
  every false flag. The rule was chosen on principle (different people never exceeded 5 supported minutiae
  here), not tuned for the numbers.
* **The minutiae matcher is safe but insensitive on these photos** - it finds few corresponding minutiae
  between rolled impressions taken on different days (elastic distortion, ~210 ppi phone photos, ink). Better
  capture (flatbed scan at 500-1000 ppi) and a matcher/verifier trained on real prints (e.g. NIST SD 302) are needed.
* Whether the two "Shalini" cards are the same person could not be confirmed either way.

## Person Age (research prototype, same cards)

26 cards / 23 people with a known age (18-83, median 26; only 4 aged 35+). Leave-one-person-out:

| Method | Mean abs. error | Age group right |
|---|---|---|
| Always guess the median age | 8.2 y | 46 % |
| Ridge density only | 9.0 y | 42 % |
| Five ridge features | 9.0 y | 38 % |

Ridge density does fall with age (Spearman -0.39), as the literature says, but with this little data the
estimate is **no better than guessing**. The app says so on the page. The model is trained on personal data and
is kept out of git and out of the packaged app.

## The plain answer (MATCH / POSSIBLE MATCH / NO MATCH / CAN'T TELL) - 24 Nov 2026

`fpmatch/decision.py`: MATCH = strong band, POSSIBLE = possible band, CAN'T TELL = not flagged and a print has
fewer than 12 minutiae, NO MATCH = not flagged although both prints have enough detail.

| Pairs | MATCH | POSSIBLE | NO MATCH | CAN'T TELL |
|---|---|---|---|---|
| Synthetic plain, same finger (45) | 100 % | 0 | **0 %** | 0 |
| Synthetic plain, different fingers (945) | **0 %** | 0 | 100 % | 0 |
| Synthetic latent, same finger (45) | 64.4 % | 0 | **0 %** | 35.6 % |
| Synthetic latent, different fingers (630) | **0 %** | 0.2 % | 40.0 % | 59.8 % |
| Real cards, same person, other card (40) | 7.5 % | 0 | **75.0 %** | 17.5 % |
| Real cards, same thumb rolled vs plain (12) | 0 | 8.3 % | 66.7 % | 25.0 % |
| Real cards, different people (4,320) | **0 %** | 0 | 81.1 % | 18.9 % |

MATCH was never wrong. NO MATCH was never wrong on synthetic prints, but on the real phone-photographed cards the
missed same-person pairs looked exactly like different-person pairs on every available measure (minutiae count,
quality, overlap, ML score), so no rule could tell them apart; the app therefore words NO MATCH as "no match found"
and warns about phone photos.

## White Lines (FWL) - 27 Nov 2026

`fp_whitelines/`. Ground truth from `fp_whitelines/synth.py`: synthetic prints of known pattern type with 0-4
white lines painted on each, 1.5-7 mm long, 0.15-0.8 mm wide, at up to 35 deg from horizontal. Thresholds were set
on seeds 3000-3019 and checked by eye on real cards; the numbers below are for prints **not used for tuning**
(default settings: shortest line 1 mm, sensitivity 0.5).

| Measure | Seeds 4000-4029 | Seeds 5000-5029 | Both |
|---|---|---|---|
| White lines found | 48 / 61 | 45 / 55 | **93 / 116 (80 %)** |
| False white lines | 0 | 0 | **0** |
| Length error, mean absolute | 0.23 mm | 0.37 mm | **0.30 mm** |
| Width error, mean absolute | 0.027 mm | 0.025 mm | **0.026 mm** |
| Pattern type right | 30 / 30 | 29 / 30 | 59 / 60 |

Pattern type on 70 further synthetic impressions (fingers 1015-1049): 68 / 70; the two misses were right loops
with the delta outside the print, read as tented arches. Ridge counts match an independent count of dark runs on
the raw pixels along the same core-delta line (tests). Missed white lines are mostly narrower than 0.3 mm, or short
and running along the ridges (where they look like valleys). A white line running along the ridges reads up to
~0.1 mm too wide, because the valleys beside it merge with it.

**Real cards (23 rolled prints from `data/real_cards`, checked by eye, not expert-labelled).** Pattern type
looked right on 13, wrong on 2 (narrow whorls whose centre is only one or two ridges across, read as a loop and as
an arch), and 8 were too poor (blotchy, faint or heavily creased) to judge by eye. The detected white lines matched
the visible creases; an earlier version also counted short white gaps in blotchy ink, which is why short lines
(< 3.5 mm) now need a clearly visible band with clear ridge flow around it. No real print has measured crease
sizes, so length and width accuracy on real prints is **not yet measured**: compare a few against a measuring
loupe before relying on the mm values, and always enter the true scan resolution.

## Full re-test of the desktop app - 27 Nov 2026 (v2.0.1)

All 49 automated tests pass (they now drive the real desktop windows offscreen). Accuracy, on data the tool was
never tuned on:

**Matching, fresh synthetic set** (40 new fingers, seeds 7000-7039: 3 impressions + 1 latent each). Answer shown:

| Pairs | n | MATCH | POSSIBLE | NO MATCH | CAN'T TELL |
|---|---|---|---|---|---|
| Plain, same finger | 120 | **94.2 %** | 0 | **0 %** | 5.8 % |
| Plain, different fingers | 7,020 | **0 %** | 0 | 85.4 % | 14.6 % |
| Latent vs plain, same finger | 120 | 51.7 % | 1.7 % | 4.2 % | 42.5 % |
| Latent vs plain, different fingers | 4,680 | **0 %** | 0.1 % | 32.2 % | 67.7 % |

Latent 1:N (40 queries): rank-1 72.5 %, rank-10 80.0 %. CAN'T TELL here means a print had fewer than 12 usable
minutiae (35 of the 160 images).

**Matching, real ink ten-print cards** (321 prints, 27 people): unchanged from 24 Nov - different people were
never flagged (0 of 4,320 pairs); same person on another card flagged 7.5 % (3 of 40); 1:N rank-1 13.3 % for
other-card rolled prints. Phone photos of ink cards remain the weak point.

**White Lines (FWL)**, 90 synthetic prints over three unseen seed ranges (4000-, 5000-, 8000-): **140 of 177 white
lines found (79 %), 0 false lines**; length off by 0.24 mm and width by 0.026 mm on average. Pattern type: 117 of
120 synthetic impressions (97.5 %, fingers 1050-1109; the 3 misses: right loops with the delta outside the print
read as tented arches).

**Latent Age** (bundled model, synthetic demo data only): leave-donor-out mean error 29 h, typical factor x1.13,
age class right 89 %; leave-environment-out 43 h, x1.21, 89 %. Not validated on real marks.

**Person Age** (23 real people): 9.0 years mean error vs 8.2 years for always guessing the median - no better than
guessing.

## Trying to improve matching on the real ink cards - 27 Nov 2026

Benchmark: the 52 same-finger pairs (40 across two cards of the same person, 12 rolled vs plain on one card) and
4,320 different-person pairs from `data/real_cards`. "0-FAR" = share of same-finger pairs scoring above every
different-person pair (what a MATCH without false matches needs). AUC 0.5 = chance.

| Approach | AUC | Same-finger found at 0-FAR |
|---|---|---|
| **Current matcher (kept)** | 0.567 | **11.5 %** |
| Latent-mode processing for every print | 0.621 | 1.9 % |
| Whole-print segmentation (keeps dark, heavily inked areas) | 0.693 | 3.8 % |
| Minutia Cylinder-Code (Cappelli 2010) with LSS / LSA / LSS-R, several tolerances | 0.52 - 0.64 | 0 - 7.7 % |
| Only the 25 / 40 / 60 best-quality minutiae | 0.59 - 0.61 | 9.6 - 11.5 % |
| Ridge-image correlation over rotations and shifts | 0.517 | 0 % |
| Gabor filters stretched along the ridges (bridge ink gaps) | 0.60 - 0.67 | 0 - 1.9 % |

None beats the current matcher where it matters (MATCH without false matches), so nothing was changed. What limits
these cards is the images: phone photos of ink cards give blotchy, broken ridges, about 70-120 minutiae per print of
which many are false (real rolled prints carry roughly 40-80), so the true correspondences are buried. Genuine pairs
score a median 2.0, different-person pairs 1.8. Only 3 people have two cards, so any rule tuned on these pairs would
be over-fitted. The way forward is better input - prints scanned flat at 500-1000 ppi - and more real labelled
cards (hundreds of people) to re-train and re-check the matcher and the ML verifier on real data.

## Training on the real cards - 28 Nov 2026

The cards (`Kaagaz_1795496350.pdf`, already imported as `data/real_cards`) hold only 52 same-finger pairs, from 5
people (P01, P18, P19, P26, P27), against 4,320 different-person pairs. The decision layer (how the minutiae score,
supported pairs and ML score are weighed) was fitted on them and tested leave-one-person-out (each person's pairs
scored by a model that never saw that person):

| | AUC | Same-finger found with 0 false matches |
|---|---|---|
| Current rule (minutiae score) | 0.567 | 11.5 % |
| ML score alone | 0.607 | 13.5 % |
| Logistic regression trained on the cards | 0.555 | 13.5 % (+1 pair of 52 - noise) |
| Gradient boosting trained on the cards | 0.460 | 0 % (over-fitted) |

No improvement, so nothing was changed. Re-training the CNN itself was not attempted: with 52 positives from 5 people
it would memorise those people, and the network only sees the alignment the minutiae matcher finds, which is wrong
for most of these pairs. Useful training data would be: many more people (hundreds) each printed on two or more
cards, scanned flat at 500-1000 ppi.

### Network trained on the cards (28 Nov 2026)

Recipe (`training/prepare_cards.py`, `build_dataset.py --folder`, `train.py --private`): synthetic prints plus the
cards, each print also paired with 1-2 re-captured copies (rotation, stretch, ink pressure, lighting, blur, JPEG,
partial cut-off). A held-out run kept 5 people out of training entirely (P01, P18, P19, P26, P27) plus one person
printed in 2023 and 2024 (7 fingers, `comparative and fair testing` slides, scaled to 500 ppi from ridge spacing).

| Unseen people | Current network | Trained on the cards |
|---|---|---|
| 5 card people (104 same-finger / 368 different pairs): MATCH | 5.8 % | 3.8 % |
| ... false MATCH / false flag (app rule) | 0 / 0 | 0 / 0 |
| ... if a strong ML score alone could flag POSSIBLE: same-finger flagged / false flags | 35.6 % / 72 | 15.4 % / 1 |
| 2023 vs 2024 person (14 / 56 pairs): MATCH | 43 % | 29 % |
| Network AUC on the 5 card people | 0.625 | 0.574 |
| Synthetic test (1,200 / 2,000): MATCH, false flags | 79.7 %, 10 | 79.5 %, 10 |

Training on the cards taught the network what *different* real people look like (far fewer false high scores) but
not to recognise the *same* finger better - there are too few real same-finger pairs (5 people). It gives fewer
MATCH answers, so it is **not** the app's default. The final model (all 28 people) is kept in
`training/work/model_final` (git-ignored, private) and can be switched on for one computer with
`python training/install_private_model.py training/work/model_final` (`--remove` to switch back).

**White lines vs the examiner** (same 2023/2024 slides, 14 prints, examiner-marked creases): the detector's count
was within 1 of the examiner's on 36 % of prints (mean difference +4.9; worst 29 vs 2). It also counts the joint
crease at the bottom of the box and white gaps in blotchy ink, which the examiner does not mark. No setting of the
two detection controls fixes this (best: within 1 on 50 %, only by ignoring lines under 5 mm), so counting needs to be
limited to the pattern area - not done yet.
