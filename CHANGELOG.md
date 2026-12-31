# Changelog

Newest first, grouped by day. One entry per change, in the same commit or PR as the change.

## 2026-12-31

**The site says what December found (branch `claude/project-thread-lxcjqj`)**
Asked: the project sites are out of date, bring them up to date. The site's snapshot is 2026-12-02; the automatic look work of 25 to 27 December was only in `docs/automatic-look.md`.
- `scripts/publication/export_site_data.py`: evidence `E11` (the write-up) and four experiment entries: Sonnet with the sliders as tools (rejected), the learned colour table (in auto8), the furthest misses judged by eye, auto8 as the default. Every figure is copied from `docs/automatic-look.md`.
- `publication/releases/latest/experiments/index.json`, `manifest.json`: the same entries and evidence, and the file's new checksum, written by hand in the exporter's format, because the exporter needs the private archive. No photograph changed, so `snapshot_id` and `reviewed_at` stay; the next full export reproduces these entries.
- `site/src/pages/OverviewPage.tsx`: a "Since this snapshot: December 2026" section with three of those results, saying the pictures still show auto5. `site/tests/app.test.tsx`: tests for both.

## 2026-12-29: browser faults are logged

- Takes strata-react 3.24.6 and starts its client log in the web app's `main.tsx`, so errors and slow or failed requests reach the site's collector.

## 2026-12-27

**The automatic look written up (branch `claude/auto-look-writeup`)**
Asked: write up everything tried and the results.
- `docs/automatic-look.md` (new): what was tried from 25 to 27 December, what is live, what was dropped and the numbers. `docs/progress.md`: a pointer, and the results of the bad-JPEG repairs (none kept) and of enlarging on ingest (dropped).

**A size asked for that the picture does not have is reached by enlarging, as the last step (branch `claude/auto-enlarge`)**
- Before: a size above the source was cut to the source's. Now the finished picture (after look, correction and level) is enlarged with strata-models' `upscale` role (RealPLKSR, chosen blind over x2plus and a plain resize) and a back-projection. Raws too.
- No size asked for: nothing changes, same keys and pixels. `enlarge: auto | off | <px>` is a setting of the resize stage. With the service away the picture is made as before and the record says so.

**Wide-colour photos are read in sRGB (branch `claude/srgb`)**
Asked: fix it in the shared reader so it applies everywhere.
- `images.py`: the app's own HEIC-only `to_srgb` is gone; JPEG, HEIC, PNG and TIFF are read with `strata_python.images`, so Display P3 and Adobe RGB files no longer come out dull. `browser.py` the same.
- What was cached or developed from a wide-colour file gets a new key (working pictures, renders, Browser thumbnails, stage keys). Raws and sRGB files keep theirs.
- Regression test: the 11 wide-colour judged files change (score 1.9 to 8.1), nothing else does.

**Cropping and levelling written up (branch `claude/project-thread-xb5mbk`)**
- `docs/cropping.md` (new), with a pointer in `docs/progress.md`: what was tried, where it ended and how to pick it up.

**The frame as taken can be the answer for the camera's shape (branch `claude/project-thread-xb5mbk`)**
Asked: on "The best crop in the camera's shape?" choose the uncropped picture. It was shown for reference only.

- `web/src/components/CropsPage.tsx`: the frame is a choice there (tap, "Leave as is", key 0); beside another shape it stays for reference.
- `src/stratastills/crops_round.py`: a camera's-shape question takes `leave`.

**A crop tile shows only its crop (branch `claude/project-thread-xb5mbk`)**
Reported: rotated suggestions showed white space either side of the crop. The tile's height is capped, so a tall crop's element was wider than its `viewBox`, and an svg does not clip to that: the picture beside the crop, and a turned picture's blank corners, showed.

- `web/src/components/CropsPage.tsx`: the element takes the crop's own shape.

## 2026-12-26

**A test of the look against past judgements (branch `claude/regression-test`)**
- `scripts/regression.py`: renders every judged picture with the code checked out and compares it with what was picked; fails if a judgement that was fine moves visibly away. The judgements, pictures and renders stay in a private folder.

**`best` on a JPEG, TIFF or PNG is blended with the original (branch `claude/jpeg-guards`)**
Asked: old pictures often fail on too much processing; blend auto8 with the original, or only where it does no harm.

- `look/blend.py`: about half effect where safe; black stays black at night, little added colour on colourful pictures, none on black and white, skin keeps its colour, a clear cast is still corrected. The record says what it did.
- Only when `best` is asked for. A version by name is left whole. Raws keep their pixels and keys; a non-raw's `best` gets a new key.

**A JPEG, TIFF or PNG is no longer sharpened again (branch `claude/gentle-sharpen`)**
Found on the other-sources page: phone pictures were sharpened like a raw on top of the phone's own sharpening (grain in skies, rims round hair). On 47 non-raw pictures, no look: with the stage off, fine detail in textured parts stays at the original's level (ratio 0.95 to 1.07, scaled-down pictures included); at amount 2 it was 1.03 to 1.97, most on soft pictures.

- Sharpen `amount` is now `auto` by default: 2 on a raw or DNG, nothing on an already processed source. A number asked for is still applied to anything.
- Raws keep their keys and pixels. Non-raw sources get new keys, so a rule or "Generate" makes a new picture beside the old one.
- The `web` preset (2048 px, amount 1) is unchanged.

**Crop picking: one question a picture (branch `claude/project-thread-xb5mbk`)**
Asked: every shape for every picture is a lot of rating.

- `#/crops` asks one thing of each picture, turning round the shapes and a comparison of the ranker's firsts; "Other shapes" asks them all. Answers say which question it was; those already given still count.

**Crop proposals: angle and crop together, best of each shape (branch `claude/project-thread-xb5mbk`)**
Asked: many proposals were not level, and crop and level cannot be decided one after the other; for a wanted shape what is the best crop, and which shape is best.

- One ranker orders (angle, box) candidates; angles tried are none, what GeoCalib and the straight lines say, and half of GeoCalib's. No blank corners.
- `composition.py`: thirds, centring, headroom, eye line, gaze space, joint cuts, people and objects cut off, diagonals and leading lines, level horizon and verticals, edge clutter, what is thrown away, balance, face size; each tested, each reported on held-out shoots.
- `#/crops`: for each shape (camera's, 1:1, 4:5, 4:3, 16:9) five proposals or none, with an angle slider; then the preferred of those and the frame as taken. "Why" is hidden until asked.
- A new round (`round2.json`, `answers.jsonl`); round 1 and its answers are left as they are. Nothing trains on answers.

**HEIC photos are read (branch `claude/heic`)**
iPhones save HEIC, which the app skipped. It is now a still like a JPEG (pillow-heif, through `strata-python[images]`).

- Upright, 10-bit files brought to 8 bit, Display P3 converted to sRGB, camera and date read, EXIF carried into exports.
- With a JPEG or other picture of the same name, that one is used. A Live Photo is a still. Raw + HEIC pairs as raw + JPEG does.
- Originals are only read.
- Not changed: Display P3 *JPEGs* are still not converted to sRGB (as before).

**Pick a crop: a page of proposed crops (branch `claude/project-thread-xb5mbk`)**
From the study of the person's own crops (docs/progress.md): one proposed crop is often wrong, one of five is usually close, so the person picks.

- `#/crops`: the frame as taken and five proposals; tap one, or leave it, none right, skip, undo. Works on a phone; keys 1-5, 0, n, s, z.
- `crops.py` (candidate boxes, what each keeps, five different ones) and `crops_round.py` (round and answers in private files under `settings.crops_dir()`, default `out/crops`; no database).
- `scripts/crop_round.py` trains a ranker on the person's Lightroom crops and makes a round from shoots it did not train on; pictures the nudity filter holds back are left out.
- Answers train nothing.

**The face step is several times quicker (branch `claude/face-step-speed`)**
Asked: with auto8 the default, make it faster. auto8 and auto7 spent their extra seconds on a face moving the whole frame through CIELAB twice and blurring a mask the size of the picture.

- `look/face_first.py`: the face is measured, and its mask made and blurred, only on its surroundings (`around`); the same pixels as before.
- `look/gpu.py`: `face_first`, the same step with the whole picture's colour work on the card, used when the look runs there.

**`best` is auto8 (branch `claude/auto8-default`)**
Asked: go with auto8 as the default. A decision by the person, not a proven result: the arena round was level at 112 answers with no significant winner; on a page of hard-light pictures they marked auto5 bad on 6 and auto8 on 2 (28 answered); held out, auto8's table is nearer their edits than auto5 (mean dE2000 6.31 against 6.83 overall, 6.39 against 6.89 on 861 pictures with a face).

- `look/__init__.py`: `BEST = "auto8"`; `best()` replaces `winner()`, so votes and rounds no longer choose; unreadable weights count as missing.
- `pipeline.py`: auto5 stands in when auto8 cannot be made or its weights fail to load, and the record says so; a look chosen over a preset keeps nothing of the one it replaces (an auto8 stage's weights id used to fail a later check).
- The Generate panel says which version `best` is.
- Pictures already generated are untouched. Their keys name auto5, so asking for `best` again makes a new picture beside the old one. The arena round and its votes are untouched.

**Arena rounds: biggest differences first, and close-ups (branch `claude/arena-crops`)**
Asked: most pairs were very hard to tell apart (42 of the first 62 answers "Same"); weight those with bigger differences and show enlarged crops of faces and of the areas that differ most.

- `scripts/arena_round_crops.py`: renders each round picture at half size, scores every pair (largest of the whole-frame difference, 0.8 x a face's, 0.5 x an area's), cuts the same boxes from both versions, and writes `<arena>/crops-<round>.json`. Votes, pictures and `round.json` are not touched.
- `arena_round.py`: with that file the scores replace `differs` (cut-off 3.0); the picture shown is the biggest difference left, scenes spread among near equals. The pair on screen is not fetched again as the next one.
- Arena page: close-ups under each picture, in the same places on both sides, several to a row on a wide screen; pointing at one marks its box, pressing it opens the two larger. The answer bar stays at the bottom of the window.

## 2026-12-25

**The arena page counts the round, not everything (branch `claude/arena-round-counts`)**
Found on the live app: a new round's header read "1,010 votes, 911 pictures".

- `server/app.py`: the counts of `/api/arena/next`, `vote` and `undo` are the round's while there is one.

**Arena rounds that choose their pairs and stop when the answer is known (branch `claude/arena-rounds`)**
Asked: reset the arena with new photos and have it choose pairs as it goes, to reach a conclusion as soon as possible.

- **new** `src/stratastills/arena_round.py`: a round (`<arena>/round.json`) of new pictures and candidates, raced by `strata_python.versus` (needs strata-python 1.4). While it exists the pair choice and the ratings read only its votes, and 'best' stays auto5 until the round finishes with a winner the app offers; it stops at 500 answers and says what was settled; older votes, flags and pictures stay (`/api/arena/ratings?all=true`). No database change.
- `server/app.py`, `arena_store.py`, `db/store.py`, `look/__init__.py`, the Arena page: progress in plain words, Same in place of Equal, pictures retried when they fail to load.
- **new** `scripts/arena_round_choose.py`, `arena_round_render.py`, `arena_new_round.py`: choose the photos before any version is looked at, render auto5, auto7, auto8 and auto8's table without its face step ("lut", arena only), and start the round (adds rows only).

**auto8: a lookup table predicted for the picture, then the face treatment (branch `claude/lut-look-auto8`)**
Asked: the larger colour model tried in PR #154 as its own auto version beside auto5, to be judged by arena votes; after the blind face pages, with a face step on top.

- **new** `src/stratastills/look/lut.py`: ConvNeXt-Tiny (our neutral and auto5-without-faces at 128 px, plus the look's features) giving weights of 12 basis tables, 17 points a side, applied at full size. A picture with a real face then gets auto5's face anchor and face first with a skin target trained on this model's output; one without is the table alone.
- `look/__init__.py`, `pipeline.py`, `server/app.py`, `arena.py`, `scripts/arena_variants.py`, `scripts/build_arena.py`: auto8, offered only where the bundle has `lut-net.pt` and `lut-skin.pkl`; its pictures' keys name the weights; no other key changes. Replaced weights are picked up without a restart; asking for auto8 without them is refused. `best` cannot take it without 60 votes.
- `scripts/export_look_bundle.py --add-lut`: puts the weights and the skin step (private, not in git) into a bundle.
- On the person's 13 bad white balance pictures the table is no better than auto5 (20.5 against 19.9 dE2000).
- Editing `look/*.py` changes the arena build's code key, so the next build makes the auto versions again (same pixels, votes kept).

## 2026-12-25: white balance failures (experiment only, PR #154)

Asked: the person rated auto5's 100 furthest held-out misses "nearly all good, its just a few where white balance is off", so find and fix those, not the distance to their edit. **new** `scripts/adjust_wb.py`, `scripts/adjust_wbfix.py`, `scripts/adjust_data_render.py`, `scripts/adjust_face.py`; `scripts/adjust_misses.py` (Good / Bad buttons), `scripts/adjust_lutnet.py`. Nothing in the app changed. Results: `docs/progress.md`.

## 2026-12-25

**Experiment: can a language model choose the brightness, warmth and tint?**
Asked: try Sonnet through strata-agent with the new controls as tools. It cannot, usefully: `docs/progress.md` 2026-12-25 has the numbers.

- Then a larger LUT model, a study of the worst misses, wrong raw/final pairs and several-answer tests (`adjust_lutnet.py`, `adjust_misses.py`, `adjust_pairs.py`, `adjust_choose.py`, `adjust_pick.py`, `adjust_heads.py`).
- **new** `scripts/adjust_experiment.py`, `adjust_data.py`, `adjust_mcp.py`, `adjust_runs.py`: the sample and renders, the MCP tools, the runs, the fitted ceilings and the scoring. Experiment code; no pipeline or app change.

## 2026-12-24

**Brightness, warmth and tint after the automatic look, shown live and copied to other pictures (branch `claude/project-thread-db74z0`)**
Asked: a critical look at why the automatic pictures are not consistent; then, of the ways forward, to repair the app and add quick controls. The review found misses in brightness and colour, not the raw developing; `docs/progress.md` 2026-12-24 has the numbers.

- **new** `src/stratastills/adjust.py`: the correction, one curve per channel.
- `src/stratastills/pipeline.py`: stage `adjust` between the look and the encoding, left out (same key) when all three are 0; `copy_correction`.
- `src/stratastills/server/app.py`, `jobs.py`, `projects.py`: `POST /api/project/correction/copy`; a generated picture's record says when its correction was copied, and its label names the correction.
- `src/stratastills/cli.py`: `doctor` fails for a look bundle without torch and for denoise weights without spandrel. It said ok while every `best` picture failed.
- **new** `web/src/correction.ts`, `web/src/components/CorrectionPanel.tsx`: the sliders on the item page, the live preview and the copying. `ItemPage.tsx` shows them; ← and → belong to the sliders while the focus is in the panel. A generated picture opens as it was made, not levelled a second time.
- Tests for each; the Python and web suites hold the two copies of the curve to the same numbers.

## 2026-12-24: Python 3.13 or later

- `requires-python`, `uv.lock` and the lint and type-check targets now say 3.13, the version CI and the deployments already run.

## 2026-12-24: one CI job per PR

- `.github/workflows/ci.yml`: one Linux job with parallel steps replaces the separate jobs a PR waited for.
- `.github/workflows/extended.yml`: other platforms and older Pythons, which nothing waits for.

## 2026-12-23

**macOS CI runs in its own workflow, so nothing waits for it**
Asked: still see real macOS failures, without waiting for runners that are slow to start.

- **new** `.github/workflows/macos.yml`: the macOS jobs, moved as they were.
- The other workflows no longer have macOS in their matrices; docs that describe CI say so.

## 2026-12-04

**Rewrite the site's prose in plainer, understated wording (branch `claude/project-thread-x0rh6e`)**
The Overview's opening, its finding bodies and the intros of the Learning, Development and Arena pages were drafted with strata-voice's writer from the facts already on the page (create mode, strict on, the writer's own wording kept where it stayed within those facts). Every number is unchanged. Headings, the privacy footer and the page's data are unchanged.
- `site/src/pages/OverviewPage.tsx`: opening paragraph; bodies of the three findings.
- `site/src/pages/LearningPage.tsx`, `DevelopPage.tsx`, `ArenaPage.tsx`: the intro paragraph of each.

## 2026-11-28

**Take strata-python 0.2.28's bounded Postgres pool (branch `claude/project-thread-vxhse0`)**
strata-python 0.2.28 (PR #97) bounds every Postgres pool (2 idle, 30 at most, a 10 s wait) and has the shared server end a session left idle in a transaction for 2 min, after the reels People tab ran the server out of connections. Jonathan asked for every app on the shared database to take the same pool and the same database-free file links. Audited: no transaction is held across the develop, the models or ffmpeg. The thumbnail and picture routes look a picture up in the database only when `db_reads` includes `projects`, which is off by default, so they were left as they are; if that read is turned on, those routes are the ones to move to `strata_python.links`.

- `pyproject.toml`, `uv.lock`: `strata-python[db]>=0.2.28,<0.3` (locked at 0.2.29).

## 2026-11-25

**Arena: our pictures line up with the Lightroom finals at the edges (branch `arena-alignment`)**
Jonathan asked why nine wide pictures did not line up: their perspective was changed in Lightroom (361 of the 21,367 catalogue pictures have a perspective, Upright, manual distortion or profile scale edit). 23 others were 0.5-1.5 % off because the registration fitted the middle of the frame.

- `scripts/build_lr_report.py`: `to_final` is one move from the sensor's frame (`sensor_to_crop` composed with the registration), so pixels Lightroom shows from outside its nominal crop are ours too, and the missing ones are known from that move; `register_even` draws the matches evenly over the frame and tries again with the local contrast evened out (dark pictures); `reshaped` pictures get a homography; `turn_code` (was `turn_to_ref`) returns the turn.
- `scripts/build_arena.py`: framing 6, the new functions are part of every version's key.
- `tests/unit/test_lr_report_framing.py`: **new**.

**`best` stays the default until the default has enough votes (branch `best-keeps-default`)**
The arena rebuild after the lens fix left auto5 with 1 current vote and auto1 with 56; four more votes would have made auto1 `best` with nothing to compare it with.

- `src/stratastills/look/__init__.py`: `winner` returns `FALLBACK` while it has fewer than `MIN_VOTES` votes itself. `tests/unit/test_look.py`, `AGENTS.md`.
- `scripts/build_arena.py`: every version's key carries the develop's code hash, as the neutral cache's does. The finals were not made again when the lens fix changed the cut, and lay 1.5 % off the other versions at the edges.

**Retiring a version keeps its votes in the ratings (branch `retired-votes-count`)**
Retiring four versions dropped every vote against them, half of auto5's (the ones it won), and auto1 became `best`. Retired now means hidden: the ratings are fitted over all votes and the retired versions left out of the result.

- `src/stratastills/arena.py`: `shown`; `elo`, `bradley_terry`, `bootstrap`, `head_to_head` use it; `as_votes` and `side_advantage` no longer take `retired`.
- `src/stratastills/look/__init__.py`, `src/stratastills/server/app.py`: a version's vote count includes the votes against retired ones, as its rating does.
- `tests/unit/test_arena.py`, `test_look.py`.

**The kit zoom gets its lens correction; auto2, auto3, auto4 and auto6 retired (branch `kit-zoom-lens`)**
Jonathan asked for both after the review of the auto modes (2026-11-25). The measurements are in docs/progress.md.

- `src/stratastills/lensfundb.py`: `find` ignores the editions a database name lists ("... OSS I/II", `EDITIONS`), so the E PZ 16-50mm (half the catalogue) is found; the shading gain of a profile is bounded (`MAX_GAIN` 1.5).
- `src/stratastills/develop.py`: VERSION 20.
- `src/stratastills/look/__init__.py`: VARIANTS is auto1, auto5, auto7; `RETIRED` names the other four and the pipeline reads them as `best`; `winner` only takes a version with `MIN_VOTES` (60) votes. The camera-trained colour model (`tmodel.pkl`) and the typical edit leave the bundle and the code (only retired versions used them).
- `src/stratastills/pipeline.py`, `src/stratastills/arena.py`, `src/stratastills/server/app.py`, `scripts/arena_variants.py`, `scripts/arena_passes.py`, `scripts/export_look_bundle.py`, `scripts/lr_neutral_model.py`, `scripts/build_lr_report.py` (its columns are now auto1 and auto5), `AGENTS.md`: follow.
- `tests/unit/test_lensfundb.py`, `test_look.py`, `test_arena.py`: the editions, the bound, the vote minimum, retired names.

## 2026-11-14

**The photos schema on strata_python.db instead of omarchy-db (branch `claude/project-thread-k3276m-db`, issue #102)**
Jonathan chose to move the database code to strata-python now, as a second PR after #101. Same names and behaviour (strata_python.db is the omarchy-db code, released on PyPI); the environment variables are renamed.

- `pyproject.toml`, `uv.lock`: `strata-python[db]` and `pgvector` are app dependencies (were omarchy-db from a git source, pgvector and psycopg in the dev group: the service uses the database at run time, so they belong to the app); `[tool.omarchy-db]` renamed `[tool.strata-db]` (same keys); the `-p no:strata_python_db` stopgap of #101 removed.
- `src/stratastills/db/*.py`, `src/stratastills/*_store.py`, `scripts/*.py`, `tests/unit/db/*.py`: imports from `strata_python.db` (`connect`, `session`, `make_base`, `strata_python.db.testing`); `OMARCHY_DB_LIVE` / `OMARCHY_DB_URL` in docstrings are `STRATA_DB_LIVE` / `STRATA_DB_URL`. `migrations/`: one comment only; the revisions are unchanged (the naming convention is byte-identical, so the live schema does not drift).
- `.github/workflows/database.yml`: its own job instead of jburnhams/database's reusable workflow (which installs omarchy-db): a pgvector PostgreSQL 18 service, `strata-db check`, then `tests/unit/db` on SQLite and with `--pg`.
- `AGENTS.md`: `strata-db` in place of `dbtool`, and the service's new variables (`STRATA_DB_LIVE=1`, `STRATA_DB_DATABASE`).
- `src/stratastills/db/models.py`: `Base` is written as the class `make_base()` builds (same naming convention and dataclass models), because ty cannot use the `type[DataclassBase]` it returns as a base class.
- Checked here: `strata-db check` ok on SQLite and PostgreSQL 16 with pgvector; `pytest tests/unit/db --pg` 99 passed.

**strata-python 0.2.1 from PyPI, and its web, CLI, OS and test pieces adopted (branch `claude/project-thread-k3276m`, PR #101)**
Jonathan asked to upgrade to the latest strata-python, through PyPI, and use its features fully. The PR started on 0.2.0 (0.2.1's release had failed on its token); once Jonathan fixed the token and 0.2.1 reached PyPI, its test helpers and extras were adopted too. `strata_python.db` is left for issue #102 (it changes the service environment).

- `pyproject.toml`, `uv.lock`: `strata-python>=0.2.1,<0.3` from PyPI (was a git source tracking main); `fastapi`, `uvicorn`, `pydantic` and `pytest` dropped from the app's own list, and the dev group's ruff, pyright, ty, httpx and pytest plugins replaced by `strata-python[dev]` (strata-python brings them at the gate's versions). The plugin is configured with `strata_env_prefix = "STRATASTILLS"`, `strata_tuning_vars` and `strata_env` (projects folder, NSFW, lease and AI off). `-p no:strata_python_db` in `addopts`: its database plugin turns itself on when SQLAlchemy is installed (omarchy-db brings it) and adds a second `--pg`, so it stays off until #102.
- `tests/conftest.py`: the hand-written `isolated_env`, `no_network` and `pytest_collection_modifyitems` removed in favour of the plugin's (the `integration` marker entry in `markers` too). The plugin's app home is `<env>/app-home` (was `<env>/stratastills-home`).
- `tests/integration/conftest.py`: `cli` and `cli_subprocess` are `strata_python.testing.run_cli` and `run_module` (its `Result` class removed; `CliResult` has the same `stdout`, `stderr`, `code`, `out`).
- `src/stratastills/server/app.py`: `web.base_app` (adds `GET /api/health`), `web.add_web` replaces the `/` route and the `/assets` mount (the page is now served at every non-API path with a relative `<base href>`, and files beside `index.html` at their name), and `web.serve` replaces the uvicorn wrapper. The settings routes stay: strata-python's `Settings` holds strings only and `source_roots` is a list (strata-python#10).
- `src/stratastills/cli.py`: `serve` through `cli.add_serve`. `doctor` stays our own (it checks the GPU, cuDNN and ffmpeg; strata-python#15).
- `scripts/hash_new.py`: CPU priority through `strata_python.oslib.lower_priority`; ionice stays local (strata-python#12). `scripts/read_meta.py` and `hash_to_jsonl.py` keep their copies: they run on the standard library alone.
- `tests/unit/test_server.py`: **new** test of the health route and the page at a screen path; the report traversal check now asserts the secret is not served (the client normalises `/report/../secret.txt` to `/secret.txt`, which the page answers).
- `.github/workflows/upgrade-strata-python.yml`: **removed**; dependabot's uv entry moves a PyPI dependency within its cap. `AGENTS.md`, `tests/README.md`: what comes from strata-python and what is not adopted yet, and why.

## 2026-11-09

**Move the Python side to uv, ruff, pyright and the shared strata-python gate (branch `claude/project-thread-iw7199`)**
Jonathan asked for every Python project to use the same tooling as [python-app-template](https://github.com/jburnhams/python-app-template): uv, ruff with `ruff format`, pyright and ty, one `scripts/check` gate, and dependencies kept current. Behaviour of the program is unchanged.

- `pyproject.toml`, `uv.lock`: **new** `[project]`, a `dev` group (test tooling, plus the database packages, so `tests/unit/db` runs everywhere instead of skipping), `vision` and `research` groups, git sources for `strata-python`, `omarchy-db` and `strata-models-client`, tool configuration (ruff `E,F,I,B,UP,SIM,RUF,C4,PT,S,TID` with `pytest.importorskip` banned, pyright strict ratchet starting at `__init__.py`, ty). `requirements*.txt`: **removed**. torch is deliberately **not locked**: the right build depends on the card (`scripts/setup_torch.py`), so CI installs the CPU build after `uv sync` (`.github/actions/torch-cpu`, **new**) and the lock holds no CUDA wheel.
- ruff: line length 120 (was 400) and `ruff format` over `src`, `tests` and `scripts` (a mechanical, behaviour-free rewrite of 181 files), import sorting, and the rule set above. B904, B905, RUF059, B023, B007, F841, C416 and a few S rules are ignored for the existing code with a reason in `pyproject.toml`; B023 and F841 are the ones to clean first, they can hide bugs.
- `pyproject.toml` coverage floor 89 -> 88 (correction to the "only ratchets up" rule, with no test removed): `ruff format` splits the one-line `if x: return y` of the old dense style into two lines, and coverage counts lines, so the same unexecuted branches count twice (3490 -> 5485 statements; 90.9% -> 88.8% on the same 480 tests). Ratchet it up from here.
- `tests/**`: `pytest.importorskip("torch" | "spandrel" | "omarchy_db" | "pgvector")` replaced by plain imports, so a missing dependency fails the test instead of skipping it (CI installs them). Still skipped, deliberately visible in `-ra`: the CUDA and MPS tests (no such device on a runner) and the denoise tests that need downloaded weights; making those explicit switches is a follow-up.
- `tests/unit/db/test_mapping.py`, `test_nsfw_store.py`: with the database packages now installed, these tests ran on Windows for the first time (before, CI skipped the whole folder) and 5 failed there: the fixtures are POSIX paths (`/data/raw/...`) and the code normalises with `os.path`. They are skipped on Windows with a reason (`skipif`), to be rewritten with `tmp_path`; they pass on Linux and macOS.
- `.github/workflows/unit.yml`, `integration.yml`, `database.yml`: uv; `strata-check --fast` once on Linux 3.13; current action versions. `upgrade-strata-python.yml`: **new**, weekly PR that moves the library pin after the gate. `.github/dependabot.yml`: **new**, daily, minor and patch grouped, no ignores, for Actions, npm (`/web`) and uv.
- `scripts/check`: **new**. `scripts/setup_env.sh`, `setup_env.ps1`: build the environment with uv (`uv venv --seed`, `uv sync --locked --no-dev --inexact`, then `setup_torch.py`); `--inexact` keeps pip and the torch build that was just installed.
- `README.md`, `AGENTS.md`, `tests/README.md`, `tests/unit/README.md`, messages in `cli.py` and the store modules: commands for uv.
- Not done: `strata_python`'s settings, server skeleton and `oslib` are not adopted here (this app has its own settings with source roots and no `oslib`), and the strata-python pytest plugin is not enabled because `tests/conftest.py` already isolates the home, projects folder and network; both are follow-ups.
