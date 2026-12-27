# Cropping and levelling: what was tried (December 2026)

Paused on 2026-12-27. The person expects to pick it up when it is time to decide which aspect ratio suits which picture. The dated entries in [progress.md](progress.md) have the earlier detail.

## Where it ended

- **Offer crops, never apply one.** Three proposals of a shape, or the picture as taken.
- **The proposals are good enough to choose from; their order is not.** In the last round a proposal was taken on 20 of 21 questions, but the ranker's first, second and third were taken 6, 6 and 8 times.
- **Levelling is a minor extra.** The person finds auto-levelling nice but rarely needed, did not notice the level mark, and was not thinking of rotation as a creative choice when picking. No auto-level and no more work on angles.

## What their edits show

From the settings of 21,361 finished exports:

- 58 % are really cropped, 43 % turned (median 1.1 degrees), 71 % keep the sensor's shape; 1:1 and 4:3 are the next most common.
- No pull towards thirds. They trim headroom, keep edges off joints and keep the main face whole.
- Reading 197 original and finished pairs, the usual reasons to crop were clutter at the edge (78 %), tightening on the subject (58 %) and part of a person or thing at the edge (44 %). Where they did nothing, it was mostly because the surroundings were wanted (92 %). Nothing measured here captures intent of that kind.

## What was tried

| Tried | Result |
| --- | --- |
| Auto-level: the line-based estimator, a model trained on their angles, GeoCalib | No nearer their angle than not turning. GeoCalib, only where sure: 0.75 degrees of error against 1.12 |
| Ranker over (angle, box) on composition rules, faces and edge detail | Faces help most; no composition rule matters much |
| More training data and bigger models | Barely help: one of five close to theirs 81 %, first choice 65 % against 61 % for leaving as taken |
| A separate "crop it or not" rule | 0.73 (AUC), adds almost nothing to what is offered. Only used to order the page, from an optional file |
| Wide, medium and tight choices instead of the best three | Worse: 66 % against 74 % |
| Open-vocabulary detector and segmentation | Small gain (first choice 39 to 43 %); not adopted |
| Bigger YOLO, line detectors | No use |
| FrameLite (a small cropping model) | Not run: the download-and-run step was refused by a permission check |

The percentages come from different held-out sets and measures, so compare within a row only.

Rating rounds (`#/crops`) never showed the ranker's first being picked more than chance. They were also a lot of rating for little: do not run another to tune the order.

## What is live

- `#/crops`: one question a picture; the best three of a shape, or which shape; the frame as taken can be the answer for the camera's shape; an angle slider with a level mark (strata-models role `photo-level`) where the estimate is sure.
- Code: `crops.py`, `crops_round.py`, `composition.py`, `scripts/crop_round.py`.
- Private, on the server only and never committed: the study and training reports (`out/crop_study_20261226/`, `out/crop_train_20261227/`), rounds and answers (`settings.crops_dir()`).

## Rules to keep

- Train only on the person's Lightroom edits, never on picks made on the page.
- Photographs and per-picture results stay out of the repository.

## Picking it up: which shape for which picture

Not built and barely tested.

- A first version of a shape and size proposer (which shapes keep enough detail for a wanted size) was tried in the study. It protects only faces, and its smallest face size (48 px) is a guess.
- The only evidence on preferred shape is four comparisons in the last round (1:1 three times, 4:5 once), too few to use. Their own exports' shapes are the better source.
- Their Lightroom shapes mix picture and purpose, so ask first what the space to fill is, then choose among the shapes that fit it.
- Enlarging is meant to be the last export step, after the crop, so a tight crop need not be ruled out on pixel count alone.
- A natural first use in the app: on a picture's page, pick a shape and size and see three crops plus as taken.
