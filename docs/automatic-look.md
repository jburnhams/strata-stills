# The automatic look: what was tried (December 2026)

The dated entries in [progress.md](progress.md) have the earlier detail; cropping and levelling are in [cropping.md](cropping.md).

## Where it ended

auto8, a learned colour table plus a face step, is now the automatic look. Raws get it in full. JPEG, HEIC, TIFF and PNG photos get a selective blend of auto8 with the original. The work ran from 25 to 27 December 2026.

| Tried | Outcome | Deciding evidence |
| --- | --- | --- |
| Sonnet choosing brightness, warmth and tint | Dropped | Error 8.93 to about 8.5 on 36 pictures; the best possible sliders reach 5.0 |
| Bigger learned colour table (LUT) | Live in auto8 | 6.31 against auto5's 6.83 on 2,821 unseen pictures |
| Face step on top of the table | Live in auto8 | Beat auto5 10 to 2, with 13 the same, on the pairs that differ most |
| Automatic white balance rescue | Dropped | Real failures are rare; no fix cured a scene |
| Extra sharpening of JPEGs | Removed | It drew rims on hair and patterns |
| Selective blend for JPEGs and other non-raws | Live | Picked 8, original 3, even blend 3, same 15 |
| HEIC support | Live | About 1,800 iPhone files could not be opened before |
| Reading wide-colour photos correctly | Live | About 5% of camera-backup JPEGs were shown too dull |
| Enlarging as the last step of an export | Live | RealPLKSR picked on 18 of 27 |
| Enlarging on ingest | Dropped | No better than enlarging at the end, with more colour drift |
| Colour cast repair for bad JPEGs | Dropped | Alone or with brightening: picked 2, today's version 6, same 1 |
| Brightening repair for dim JPEGs | Dropped | Picked 3, today's version 15, same 7 |

Error here means the average colour difference (dE2000) from the Lightroom edit; lower is closer.

## Choosing the look

### Sonnet with the controls as tools

Sonnet could not choose useful values. It often picked the right direction but moved far too little: about 0.08 stops of brightness where the best fit used 0.50.

| 36 pictures, chosen mostly from auto5's misses | Error |
| --- | --- |
| auto5 untouched | 8.93 |
| Sonnet, one answer | 8.55 |
| Sonnet, checking its own previews | 8.49 |
| Sonnet, told to be bold | 8.36 |
| Sonnet, made to use local edits | 8.34 |
| Best three sliders, fitted to the final | 5.00 |
| Best single colour table, fitted to the final | 1.96 |

- **Prompts and tools:** examples, histograms, grids, taste notes and more controls did not beat auto5 on unselected pictures.
- **Neutralising first, then applying the look:** worse than correcting afterwards, 6.12 against 5.00 even with perfectly fitted values.
- **Sonnet as a chooser between three edits:** 7.36, where chance gives 7.53 and a perfect chooser 6.65.

The last row of the table shaped what followed: one colour table per picture can express nearly all of the difference, so the hard part is predicting it.

### Learned colour tables

A larger model (ConvNeXt, fed our neutral version and auto5) gave the first clear gain over auto5: 6.31 against 6.83 on 2,821 unseen pictures.

These added nothing on unseen pictures:

- vignette, clarity and local-grid stages after the table (auto5 already applies its own vignette and clarity)
- specialists for each kind of light
- using the rest of the shoot as context
- weighting the training towards misses
- removing the 42 wrong raw and final pairs
- a learned chooser between three candidates: 6.36, against 5.75 for a perfect one

Part of the remaining error cannot be removed. Near-identical frames that were edited separately in Lightroom differ from each other by about 4.

### Are the misses really bad?

Mostly not. Of auto5's 100 furthest misses, 87 were marked good and 13 bad, and all 13 were white balance. A second page of 60 had 2 bad.

Distance from the Lightroom edit is therefore a poor sign of a bad picture. Automatic cast checks were mostly false alarms (2 of 30 suspects were really bad), and no fix cured a scene. The warmth and tint controls cover the rare miss.

### Faces, and auto8

On 861 pictures with a face, the table with a retrained face step scored 6.39 overall against auto5's 6.89, and 7.71 against 7.95 on the face itself.

- **First blind page, 40 pairs:** 21 to 18 for the new version, 1 the same, so level.
- **Second page, the 25 pairs that differ most:** 10 to 2, with 13 the same. auto5 usually lost by looking flat or hazy.

That combination became auto8.

## Making auto8 the default

auto8 became the default by the person's decision, on evidence that leaned its way without proving it.

- **Arena:** a new round of 319 photos, later 399 with 80 predicted to be hard. It allowed "Same" and showed the most visible differences first. After 112 answers there was no winner.
- **Tricky light:** on a page of 41 hard pictures, 28 were marked. auto5 was bad on 6 and auto8 on 2, all in mixed lighting, with sun and shade the worst.
- **Correcting two areas separately:** barely better than one correction for the whole picture on auto8's two misses, so it was not built.
- **Speed:** the face step took 11.5 seconds against 2.2 for auto5. It now works only around the face, and the colour work runs on the graphics card. All 34 full-size test pictures came out identical. It has not yet been timed again on a quiet machine.

## Phone photos and other JPEGs

Full-strength auto8 overprocesses photos the camera has already processed. Three blind pages led to the selective blend.

| Page | Result |
| --- | --- |
| 1. Full auto8, 59 marked | auto8 23, original 17. Where a Lightroom edit existed: edit 12, auto8 5, original 0 |
| 2. auto8 held back by fixed limits, 61 pictures | Held back 33, original 24, edit 3, same 1 |
| 3. Blends with the original, 29 cards | Selective blend 8, even 50% blend 3, original 3, same 15 |

- **What went wrong at full strength:** too much sharpening, saturation and exposure, worst on old compacts. Night shadows were lifted, and greens, skies and reds were pushed.
- **Sharpening:** JPEGs were being sharpened on top of the phone's own sharpening. That is now off for everything that is not a raw.
- **Selective blend:** make full auto8, then hold back more where the change is strong or on faces. Nothing on page 3 was marked overprocessed.
- **How much to apply:** kind of device, year and age of phone did not predict the right amount.

Page 3's 8 against 3 is too few to be conclusive.

### Files that were read wrongly or not at all

- **HEIC:** iPhone files now list, turn the right way up and develop.
- **Wide colour:** photos saved in Display P3, nearly all from an iPhone 13 mini, were read as ordinary sRGB and looked dull. The fix is in the shared library, strata-python 1.7.4. Some pictures on the earlier pages were judged in the dull colours: 7 of 47 on one page and 5 of 29 on another.

### Guarding against getting worse

`scripts/regression.py` replays earlier judgements against any new version. In the wide-colour change, only the 11 wide-colour pictures moved.

## Enlarging

Photos are enlarged as the very last step of an export, and only when the size asked for is bigger than the picture has. The model is RealPLKSR, followed by a refine step that pulls the result back towards the original.

| Model, with refine | Face likeness, average / worst | Outcome |
| --- | --- | --- |
| RealPLKSR | 0.979 / 0.89 | Chosen |
| x2plus | 0.979 / 0.89 | Runner-up; invented a line pattern in one photo |
| General | 0.978 / 0.79 | Dropped |
| SwinIR | 0.973 / 0.73 | Dropped; 190 seconds |
| FLUX.3 klein | 0.966 / 0.83 | Dropped; 160 seconds and 9 GB |

- **Blind page, 27 marked:** RealPLKSR 18, x2plus 7, plain resize 1, same 1. It also won all 4 good modern photos.
- **Video models:** ruled out for stills by the person.
- **On ingest or at the end:** on 18 low-res photos the results looked almost identical. Enlarging at the end drifted less in colour (2.2 against 3.9), so the ingest step was dropped.
- **What decides:** pixel size. Measured detail was unreliable on JPEGs because the camera's sharpening fools it. About 41% of the archive's JPEGs are under 2,000 pixels wide or high.
- **Limits:** badly blurred faces stay blurred with every model.

On a busy machine, a 1.3 megapixel JPEG to 3,840 pixels took 27 seconds. A full-size raw enlarged to 5,528 pixels took 355 seconds.

## Repairing bad JPEGs

No repair beat the selective blend, so underexposed, faded and badly coloured JPEGs get the same treatment as the rest.

| Blind page | Repaired | Today's blend | Same | Other |
| --- | --- | --- | --- | --- |
| 1. Fix exposure and colour first, 48 marked | 15 | 13 | 9 | Full auto8 11 |
| 2. Separate gentler repairs, 26 new photos | 10 | 10 | 6 |  |
| 3. Brightening only, colour held, 25 new photos | 3 | 15 | 7 |  |

- **Page 1:** the original and the earlier Lightroom edit were never picked. The losses mostly came from colour fixes that overshot and shadows lifted too far.
- **Page 2:** brightening alone was picked 8 to 4, with 5 the same. The colour cast fix, alone or with brightening, lost 2 to 6, so it was dropped.
- **Page 3:** without the colour and contrast shifts, brightening lost clearly. It takes away depth, turns blacks grey and noisy, and makes flash-lit faces hotter. All 6 night or stage photos went to today's blend.
- **When to repair:** no simple rule held up. Size of lift, starting brightness and noise did not predict the picks. Photo size looked promising on page 1, but the pattern did not repeat on page 2.
- **Finding bad photos automatically:** a classifier was right on 49 of the 56 it picked from 2,227 new photos, and missed 18 of 67. It did not predict which version would be preferred, so it is not used.

## What to remember next time

- **Judge by eye, not by distance from the old edit.** Most of the furthest misses were good pictures.
- **Use new photos for each page.** Brightening looked promising on page 2 of the repairs and lost on page 3.
- **Less is usually better on phone photos.** Overprocessing was the main complaint throughout.
- **The samples are small.** Most pages had 25 to 60 photos and one judge, so close results are not proof.

## Still open

- **Other photo apps:** moving them to the shared reader, starting with strata-models, so wide-colour photos look right there too.
- **Tight crops:** exports have no crop step yet. When one is added, it must tell the enlarger how much of the picture is left.
- **Timing:** auto8 and raw enlarging need timing on a quiet machine.
- **Mixed light:** sun and shade in one picture is still auto8's weakest case.

## Where the detail is

- **Code:** the experiment scripts are in [#154](https://github.com/jburnhams/strata-stills/pull/154), which is not merged
- **Shipped in:** [#158](https://github.com/jburnhams/strata-stills/pull/158) (auto8), [#163](https://github.com/jburnhams/strata-stills/pull/163) (default), [#164](https://github.com/jburnhams/strata-stills/pull/164) (speed), [#166](https://github.com/jburnhams/strata-stills/pull/166) (sharpening), [#167](https://github.com/jburnhams/strata-stills/pull/167) (blend), [#168](https://github.com/jburnhams/strata-stills/pull/168) (regression set), [#170](https://github.com/jburnhams/strata-stills/pull/170) (HEIC), [#175](https://github.com/jburnhams/strata-stills/pull/175) (wide colour), [#173](https://github.com/jburnhams/strata-stills/pull/173) (enlarging)
