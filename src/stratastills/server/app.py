"""The stratastills server: `./stratastills serve` opens on the list of projects to choose from.

    ./stratastills serve [--host 127.0.0.1] [--port 8361]

API (JSON): GET /api/report (is there a visual report) and GET /report/ (the report's own pages, from settings.report_dir()); GET /api/settings, PUT /api/settings {key: value | null} (strata-python's, from settings.SETTINGS); GET /api/system; GET /api/projects; POST /api/projects {name, sources?, group?};
GET /api/project?id=; GET /api/project/sources?id=; GET /api/project/items?id=&source=; GET /api/project/item?id=&item=; PUT /api/project/primary?id=&item= {variant}; GET /api/project/image?id=&item=&variant=&transform=&px=; GET /api/project/thumb?id=&item=&variant=&px= (the grid's thumbnail: the primary variant, a raw's embedded preview, cached with the Browser's); GET /api/project/crop?id=&item=&variant=&transform=&x=&y=&size=&zoom= (the loupe: the same scene area of any variant and transform at full resolution; 202 while the variant's full-size copy is being made); GET /api/project/fullres?id=&item=&variant= (starts making it and reports {state: ready|running|failed|idle, text}); GET /api/project/transform?id=&item=&variant=&transform=; GET /api/project/detail?id=&item=&variant=; GET /api/pipelines, PUT/DELETE /api/pipeline?name= (presets); POST /api/project/generate/check?id=&item= and POST /api/project/generate?id=&item= {variant, preset, options, stages} (a new generated variant; runs in the background), GET /api/project/generate?id=&item= (progress), GET /api/project/generated/file?id=&item=&variant=; GET/PUT /api/project/rules?id=, POST (optional &workers=: how many pictures at once, default by machine) /GET/DELETE /api/project/apply?id= (apply the rules to the sources); GET /api/project/shots?id=; POST /api/project/sources?id= {path}; DELETE /api/project/sources?id=&path=;
the Browser (browser.py): GET /api/browse/folders?folder= (sub-folders of a folder key `<root label>/<path>`, the roots without one), GET /api/browse/pictures?folder=, GET /api/browse/thumb?folder=&stem=&source=&px= (cached), POST /api/browse/add {project | name, group, folders, subfolders, pictures}.
Project ids contain slashes, so they are query parameters. The page at / is a plain single-file stand-in until the React app (web/) exists. Binds to 127.0.0.1 by default: the person using it can name any folder as a source (read-only)."""

import asyncio
import contextlib
import hashlib
import os
import random
import re
import secrets
import threading
import time
from typing import cast

from fastapi import HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel
from strata_python import client, web
from strata_python.clients import models
from strata_python.tasks.web import add_jobs

from stratastills import (
    __version__,
    arena_round,
    arena_store,
    browser,
    crops_round,
    flags_store,
    ingest,
    nsfw,
    preview,
    settings,
)
from stratastills import (
    arena as AR,
)
from stratastills import (
    export as X,
)
from stratastills import (
    jobs as J,
)
from stratastills import (
    pipeline as PL,
)
from stratastills import (
    projects as P,
)

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
LANDING = os.path.join(os.path.dirname(os.path.abspath(__file__)), "landing.html")


def app_page(route: str, title: str) -> str:
    """A page that moved into the React app (web/src/routes.tsx): send the browser to its route there, keeping the query (the arena's ?set= and ?want=).
    Relative, so it works at the server's root and behind Caddy at /strata-stills/ alike; without a build, it says how to make one."""
    if not os.path.exists(os.path.join(STATIC, "index.html")):
        return f"<!doctype html><meta charset=utf-8><title>{title}</title><p>{title} is part of the web app, which is not built: <code>cd web; npm run build</code>.</p>"
    return f"<!doctype html><meta charset=utf-8><title>{title}</title><script>location.replace('../#/{route}'+location.search)</script><p><a href='../#/{route}'>{title}</a></p>"


class NewProject(BaseModel):
    name: str
    sources: list[str] = []
    group: str | None = None


class SourcePath(BaseModel):
    path: str


class PrimaryIn(BaseModel):
    variant: str


class CopyCorrectionIn(BaseModel):
    variant: str  # the generated picture whose correction (and other settings) the items get
    items: list[str]


class GenerateIn(BaseModel):
    """What to make: a preset (default 'best') with the Advanced panel's flat options laid over it, or the full `stages` of a custom pipeline."""

    variant: str | None = None  # the source variant to start from (default: the item's primary)
    preset: str | None = None
    options: dict | None = (
        None  # brightness, warmth, tint, size, format, quality, level, sharpen, sharpen_amount, highlight_contrast
    )
    stages: list[dict] | None = None


class PresetIn(BaseModel):
    label: str | None = None
    stages: list[dict]


class RulesIn(BaseModel):
    rules: list[dict]


class FlagIn(BaseModel):
    flag: bool = True
    rating: str = ""  # worst | bad | medium | good | perfect | '' (not rated)
    reasons: list[str] = []
    note: str = ""
    status: str = "open"  # open | fixable | deferred | fixed


class VoteIn(BaseModel):
    token: str
    choice: str  # left | right | tie | skip
    ms: int = 0


class FlaggedIn(BaseModel):
    path: str
    allow: bool = True


class FlaggedScanIn(BaseModel):
    folder: str


class AlertIn(BaseModel):
    token: str
    side: str  # left | right: the picture with something wrong
    note: str = ""
    ms: int = 0


class AlertStatusIn(BaseModel):
    id: str
    resolved: bool | None = None  # older clients: True = fixed, False = open
    status: str | None = None  # open | investigating | fixed | wontfix
    note: str | None = None  # the reason, written afterwards


class BrowseAddIn(BaseModel):
    """What the Browser adds: to `project`, or to a new project called `name` (in `group`); whole `folders` (and every folder below that holds pictures when `subfolders`) and single `pictures` ({folder key: [stems]})."""

    project: str | None = None
    name: str | None = None
    group: str | None = None
    folders: list[str] = []
    subfolders: bool = False
    pictures: dict[str, list[str]] = {}


class CropIn(BaseModel):
    round: str
    id: str
    ratio: str | None = None  # a shape's answer; without it, the preference between the shapes' winners
    choice: int | str
    ms: int = 0
    angle: float | None = None
    box: list[float] | None = None


ON_SCREEN = 600  # seconds an unanswered arena pair is taken to be on somebody's screen


def create_app():
    # strata-python's skeleton: /api/docs, GET /api/health ({ok, version, commit}) and GET/PUT /api/settings (settings.SETTINGS: a bad key or value is a 400 and changes nothing).
    commit = web.source_commit(__file__)
    app = web.base_app("strata-stills", __version__, settings.SETTINGS, commit=commit)
    # The app's exceptions as {detail, payload} answers: ProjectError and BrowseError are ValueErrors (400), a missing file 404, a running job (tasks.Conflict) 409.
    web.add_error_handlers(app)
    add_jobs(
        app, J.queue
    )  # GET /api/jobs (newest first, cursor paged), /api/jobs/counts, /api/jobs/{id}, POST .../cancel, .../retry

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        """The queue's worker runs while the server does: it first takes back the jobs a previous server left running, then runs the queue; at shutdown the
        running jobs are asked to stop and go back to the queue."""
        w = J.worker().start()
        try:
            yield
        finally:
            await asyncio.to_thread(w.stop)

    app.router.lifespan_context = lifespan
    # GET /api/system: version, commit, the folders the app writes to with their disks' free space, and whether strata-models answers.
    web.add_system(
        app,
        __version__,
        commit=commit,
        folders=dict(
            projects=settings.projects_dir,
            thumbnails=settings.thumbs_dir,
            arena=settings.arena_dir,
            report=settings.report_dir,
        ),
        services={"strata-models": client.ServiceClient(models.url, app="strata-stills")},
    )

    @app.get("/flagged")
    def flagged_slash():
        return RedirectResponse("/flagged/")

    @app.get("/flagged/", response_class=HTMLResponse)
    def flagged_page():
        return app_page("flagged", "Flagged pictures")

    @app.get("/api/flagged")
    def flagged_list():
        return dict(threshold=nsfw.threshold(), enabled=nsfw.enabled(), items=nsfw.review())

    def flagged_known(path):
        if path not in {r["path"] for r in nsfw.review()}:
            raise HTTPException(
                404, "not a flagged picture"
            )  # only what the filter has flagged is served: no way to read other files through here

    @app.get("/api/flagged/image")
    def flagged_image(path: str, px: int = 900):
        flagged_known(path)
        import cv2

        from stratastills import images

        ok, buf = cv2.imencode(".jpg", images.load(path, max(100, min(px, 3000))), [cv2.IMWRITE_JPEG_QUALITY, 85])
        return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/flagged/decide")
    def flagged_decide(body: FlaggedIn):
        flagged_known(body.path)
        nsfw.allow(body.path, body.allow)
        return dict(ok=True)

    @app.post("/api/flagged/scan")
    def flagged_scan(body: FlaggedScanIn):
        """Look at every picture of a folder (and below) so that it shows up here when flagged; the filter's skip is applied by ingest.scan itself."""
        if not os.path.isdir(body.folder):
            raise HTTPException(400, f"not a folder: {body.folder}")
        n = len(ingest.scan(body.folder, recursive=True))
        return dict(kept=n, flagged=len(nsfw.review()))

    @app.get("/api/report")
    def report_info():
        root = settings.report_dir()
        f = os.path.join(
            root, "index.html"
        )  # the visual reports (scripts/build_report.py -> neutral/, scripts/build_lr_report.py -> auto/): static files, looked up per request so one built after the server started shows up
        peers = {d: os.path.exists(os.path.join(root, d, "index.html")) for d in ("neutral", "auto")}
        return dict(available=os.path.exists(f), built=os.path.getmtime(f) if os.path.exists(f) else None, **peers)

    pending, arena_lock = {}, threading.Lock()
    skipped = set()  # (picture, a, b) a person passed over: not asked again while the server runs

    def arena_rnd():
        return arena_round.load(settings.arena_dir())

    def arena_pool():
        return arena_store.get().pool()

    def arena_retired():
        return arena_store.get().retired()

    def arena_votes():
        return arena_store.get().votes()

    def arena_counts():
        """What the page's header says: the current round's answers and pictures, else everything."""
        rnd = arena_rnd()
        if not rnd:
            return dict(pool=len(arena_pool()), votes=len(arena_votes()))
        current = AR.current_votes(arena_votes(), arena_pool())
        return dict(pool=len(rnd["items"]), votes=len(arena_round.votes_of(rnd, current)))

    def arena_alert_events():
        return arena_store.get().alert_events()  # files or the database (arena_store.py)

    @app.get("/crops")
    def crops_slash():
        return RedirectResponse("/crops/")

    @app.get("/crops/", response_class=HTMLResponse)
    def crops_page():
        return app_page("crops", "Pick a crop")

    @app.get("/api/crops/next")
    def crops_next():
        return crops_round.state(settings.crops_dir())

    @app.get("/api/crops/level/{item}")
    def crops_level(item: str):
        try:
            return {"level": crops_round.level(settings.crops_dir(), item)}
        except KeyError as e:
            raise HTTPException(404, e.args[0])

    @app.get("/api/crops/image/{item}")
    def crops_image(item: str):
        f = crops_round.picture(settings.crops_dir(), item)
        if not f:
            raise HTTPException(404, "no picture")
        return FileResponse(f, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.post("/api/crops/pick")
    def crops_pick(body: CropIn):
        try:
            crops_round.pick(
                settings.crops_dir(), body.round, body.id, body.ratio, body.choice, body.ms, body.angle, body.box
            )
        except KeyError as e:
            raise HTTPException(404, e.args[0])
        return crops_round.state(settings.crops_dir())

    @app.post("/api/crops/undo")
    def crops_undo():
        if not crops_round.undo(settings.crops_dir()):
            raise HTTPException(404, "nothing to undo")
        return crops_round.state(settings.crops_dir())

    @app.get("/arena")
    def arena_slash():
        return RedirectResponse("/arena/")

    @app.get("/arena/", response_class=HTMLResponse)
    def arena_page():
        return app_page("arena", "Rating arena")

    @app.get("/api/arena/next")
    def arena_next(want: str = "", set_name: str = Query("", alias="set")):
        try:
            only = AR.load_set(settings.arena_dir(), set_name)
        except ValueError as e:
            raise HTTPException(404, str(e))
        pool, retired = arena_pool(), arena_retired()
        rnd = arena_rnd()
        current = AR.current_votes(arena_votes(), pool)
        if rnd and not (want or set_name):  # ?set= and ?want= ask for particular pictures: the plain picker
            blocked = AR.open_alerts(arena_alert_events())
            with (
                arena_lock
            ):  # a pair on a screen (this one, or another device) is not handed out again while it may be judged
                since = time.time() - ON_SCREEN
                asked = {(q["pic"], *sorted((q["a"], q["b"]))) for q in pending.values() if q["t0"] > since}
            pick = arena_round.next_pair(rnd, pool, current, random.Random(), blocked, skipped | asked)
            if not pick:
                pick = arena_round.next_pair(rnd, pool, current, random.Random(), blocked, skipped)
            if not pick:
                done = arena_round.progress(rnd, pool, current)
                raise HTTPException(404, " ".join(map(str, cast(list, done["lines"]))))
        else:
            pick = AR.pick_pair(
                pool,
                current,
                random.Random(),
                retired,
                {w for w in want.split(",") if w} or None,
                AR.open_alerts(arena_alert_events()),
                only,
                AR.load_priorities(settings.arena_dir()),
            )
        if not pick:
            raise HTTPException(404, "nothing to rate yet: make the pictures with scripts/build_arena.py")
        pic, a, b = pick
        token = secrets.token_urlsafe(9)
        close = arena_round.crops(rnd, pic, a, b) if rnd else []
        with arena_lock:
            pending[token] = dict(
                pic=pic, a=a, b=b, t0=time.time(), ha=pool[pic][a].get("hash"), hb=pool[pic][b].get("hash"), crops=close
            )  # the pictures shown: a vote counts for them, and for a remake only while it is judged the same (arena.current_votes)
            while len(pending) > 300:
                pending.pop(next(iter(pending)))
        views = [
            dict(kind=c["kind"], box=c["box"], left=f"img/{token}/left/{i}", right=f"img/{token}/right/{i}")
            for i, c in enumerate(close)
        ]
        return dict(token=token, left=f"img/{token}/left", right=f"img/{token}/right", crops=views, **arena_counts())

    @app.get("/arena/img/{token}/{side}")
    def arena_img(token: str, side: str):
        q = pending.get(token)
        if not q or side not in ("left", "right"):
            raise HTTPException(404, "unknown pair")
        rel = arena_pool()[q["pic"]][q["a"] if side == "left" else q["b"]]["file"]
        root = os.path.realpath(settings.arena_dir())
        f = os.path.realpath(os.path.join(root, rel))
        if os.path.commonpath([root, f]) != root or not os.path.isfile(f):
            raise HTTPException(404, "no picture")
        data = open(f, "rb").read()
        with arena_lock:  # the vote is for the bytes served, whatever the pool said at /next (a remake in between, or a database pool not yet re-imported)
            q["ha" if side == "left" else "hb"] = hashlib.sha1(data).hexdigest()[:16]
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/arena/img/{token}/{side}/{n}")
    def arena_crop(token: str, side: str, n: int):
        q = pending.get(token)
        if not q or side not in ("left", "right") or not 0 <= n < len(q["crops"]):
            raise HTTPException(404, "unknown pair")
        rel = q["crops"][n]["files"][q["a"] if side == "left" else q["b"]]
        root = os.path.realpath(settings.arena_dir())
        f = os.path.realpath(os.path.join(root, rel))
        if os.path.commonpath([root, f]) != root or not os.path.isfile(f):
            raise HTTPException(404, "no picture")
        return FileResponse(f, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.post("/api/arena/vote")
    def arena_vote(body: VoteIn):
        with arena_lock:
            q = pending.pop(body.token, None)
        if not q:
            raise HTTPException(404, "unknown pair (already answered?)")
        if body.choice == "skip":
            skipped.add((q["pic"], *sorted((q["a"], q["b"]))))
            return dict(ok=True, skipped=True)
        if any(a.get("token") == body.token and not a["resolved"] for a in AR.alerts(arena_alert_events())):
            return dict(
                ok=True, skipped=True, alerted=True
            )  # a pair with an open alert is not a vote: one of its pictures is wrong
        if body.choice not in ("left", "right", "tie"):
            raise HTTPException(400, "choice is left, right, tie or skip")
        with arena_lock:  # checked and recorded in one step
            rnd = arena_rnd()
            if rnd and arena_round.answered(
                rnd, AR.current_votes(arena_votes(), arena_pool()), q["pic"], q["a"], q["b"]
            ):
                return dict(
                    ok=True, skipped=True, votes=arena_counts()["votes"]
                )  # answered on another screen: once only
            arena_store.get().add_vote(
                dict(
                    pic=q["pic"],
                    a=q["a"],
                    b=q["b"],
                    winner={"left": "a", "right": "b", "tie": "tie"}[body.choice],
                    t=round(time.time(), 1),
                    ms=body.ms,
                    ha=q["ha"],
                    hb=q["hb"],
                )
            )
        return dict(ok=True, votes=arena_counts()["votes"])

    @app.post("/api/arena/alert")
    def arena_alert(body: AlertIn):
        """Something is wrong with one picture of the pair on screen (the vote is not recorded; the picture's variant is no longer offered until the alert is resolved)."""
        if body.side not in ("left", "right"):
            raise HTTPException(400, "side is left or right")
        q = pending.get(body.token)  # the pair stays on screen: the alert button turns red and a second press undoes it
        if not q:
            raise HTTPException(404, "unknown pair (already answered?)")
        mine = [
            a
            for a in AR.alerts(arena_alert_events())
            if a.get("token") == body.token and a["side"] == body.side and not a["resolved"]
        ]
        if mine:
            return dict(ok=True, id=mine[0]["id"])
        var, other = (q["a"], q["b"]) if body.side == "left" else (q["b"], q["a"])
        votes = arena_votes()
        ev = dict(
            id=secrets.token_hex(5),
            token=body.token,
            pic=q["pic"],
            variant=var,
            other=other,
            side=body.side,
            note=body.note.strip()[:500],
            t=round(time.time(), 1),
            ms=body.ms,
            votes_on_pic=sum(v["pic"] == q["pic"] for v in votes),
            votes_on_variant=sum(v["pic"] == q["pic"] and var in (v["a"], v["b"]) for v in votes),
        )
        arena_store.get().add_alert_event(ev)
        return dict(ok=True, id=ev["id"])

    @app.post("/api/arena/alert/clear")
    def arena_alert_clear(body: AlertIn):
        """Undo the alert on one side of the pair on screen (the button was pressed again)."""
        mine = [
            a
            for a in AR.alerts(arena_alert_events())
            if a.get("token") == body.token and a["side"] == body.side and not a["resolved"]
        ]
        for a in mine:
            arena_store.get().add_alert_event(dict(id=a["id"], resolved=True, t=round(time.time(), 1)))
        return dict(ok=True, cleared=len(mine))

    @app.get("/alerts")
    def alerts_slash():
        return RedirectResponse("/alerts/")

    @app.get("/alerts/", response_class=HTMLResponse)
    def alerts_page():
        return app_page("alerts", "Arena flags")

    @app.get("/api/alerts")
    def alerts_list():
        return dict(alerts=list(reversed(AR.alerts(arena_alert_events(), arena_pool()))))

    @app.get("/api/alerts/image/{aid}")
    def alerts_image(aid: str, variant: str | None = None):
        """The newest picture of the flagged version (as in the pool now, so after a rebuild the new one), or with ?variant=lightroom the same picture's other version to compare with."""
        pool = arena_pool()
        a = next((x for x in AR.alerts(arena_alert_events(), pool) if x["id"] == aid), None)
        ent = a and ((pool.get(a["pic"]) or {}).get(variant) if variant else a["pool"])
        if not ent:
            raise HTTPException(404, "no picture")
        root = os.path.realpath(settings.arena_dir())
        f = os.path.realpath(os.path.join(root, ent["file"]))
        if os.path.commonpath([root, f]) != root or not os.path.isfile(f):
            raise HTTPException(404, "no picture")
        return FileResponse(f, headers={"Cache-Control": "no-cache"})

    @app.post("/api/alerts/status")
    def alerts_status(body: AlertStatusIn):
        if body.id not in {a["id"] for a in AR.alerts(arena_alert_events())}:
            raise HTTPException(404, "unknown alert")
        if body.status is not None and body.status not in AR.STATUSES:
            raise HTTPException(400, "status is " + ", ".join(AR.STATUSES))
        ev = dict(id=body.id, t=round(time.time(), 1))
        if body.note is not None:
            ev["note"] = body.note.strip()[:500]
        if body.status is not None:
            ev["status"] = body.status
        elif body.resolved is not None:
            ev["resolved"] = body.resolved
        arena_store.get().add_alert_event(ev)
        return dict(ok=True)

    @app.post("/api/arena/undo")
    def arena_undo():
        with arena_lock:
            r = arena_store.get().undo()
        if r is None:
            raise HTTPException(404, "no vote to undo")
        return dict(undone=r[0], votes=arena_counts()["votes"])

    @app.get("/api/arena/round")
    def arena_round_state():
        rnd = arena_rnd()
        if not rnd:
            return dict(round=None)
        pool = arena_pool()
        return dict(round=arena_round.progress(rnd, pool, AR.current_votes(arena_votes(), pool)))

    @app.get("/api/arena/ratings")
    def arena_ratings(every_round: bool = Query(False, alias="all")):
        every, retired = arena_votes(), arena_retired()
        pool = arena_pool()
        rnd = None if every_round else arena_rnd()
        votes = AR.current_votes(every, pool)  # only the votes on pictures still shown, or remade with a small change
        superseded = len(every) - len(votes)
        if rnd:
            votes = arena_round.votes_of(rnd, votes)
        bt = AR.bradley_terry(votes, retired)
        ci = AR.bootstrap(votes, retired, n=100)
        e = AR.elo(votes, retired)
        n = {}
        for v in votes:
            for k in (v["a"], v["b"]):
                n[k] = n.get(k, 0) + 1
        names = sorted(set(bt) | {k for vs in pool.values() for k in vs} - retired, key=lambda k: -bt.get(k, 0))
        return dict(
            votes=len(votes),
            superseded_votes=superseded,
            round=rnd["name"] if rnd else None,
            pictures=len(pool),
            voted_pictures=len({v["pic"] for v in votes}),
            retired=sorted(retired),
            left_odds=round(
                AR.side_advantage(votes), 3
            ),  # >1: the left picture wins more often between equals (already taken out of the ratings)
            variants=[
                dict(
                    name=k,
                    bt=round(bt[k]) if k in bt else None,
                    elo=round(e[k]) if k in e else None,
                    lo=round(ci[k][0]) if k in ci else None,
                    hi=round(ci[k][1]) if k in ci else None,
                    votes=n.get(k, 0),
                )
                for k in names
            ],
            head_to_head=[
                dict(a=a, b=b, a_wins=w[0], b_wins=w[1], ties=w[2])
                for (a, b), w in sorted(AR.head_to_head(votes, retired).items())
            ],
        )

    FLAG_REPORTS = ("neutral", "auto")
    FLAG_PIC = re.compile(r"^[A-Za-z0-9_.\- ]{1,120}$")
    flag_lock = threading.Lock()

    def flag_report(report):
        if report not in FLAG_REPORTS:
            raise HTTPException(404, "no such report")
        return report

    @app.get("/api/report-flags/{report}")
    def get_flags(report: str):
        return flags_store.get().read(flag_report(report))

    @app.put("/api/report-flags/{report}/{pic}")
    def put_flag(report: str, pic: str, body: FlagIn):
        report = flag_report(report)
        if not FLAG_PIC.match(pic):
            raise HTTPException(400, "bad picture id")
        with (
            flag_lock
        ):  # the flags of a report are one small file: read, change one picture, write whole (through a temporary file)
            st = flags_store.get()
            cur = st.read(report)
            rating = body.rating if body.rating in ("worst", "bad", "medium", "good", "perfect") else ""
            entry = None
            if rating or body.reasons or body.note:
                now = time.strftime("%Y-%m-%dT%H:%M:%S")
                entry = dict(
                    flag=True,
                    rating=rating,
                    reasons=body.reasons[:20],
                    note=body.note[:2000],
                    status=body.status if body.status in ("open", "fixable", "deferred", "fixed") else "open",
                    at=now,
                    first=cur.get(pic, {}).get("first", now),
                )  # `at` is the last change, `first` when it was first flagged: to see which to revisit
            return st.write(report, pic, entry)

    @app.get("/report")
    def report_slash():
        return RedirectResponse("/report/")

    @app.get("/report/{path:path}")
    def report_file(path: str = ""):
        root = os.path.realpath(settings.report_dir())
        f = os.path.realpath(os.path.join(root, path or "index.html"))
        if os.path.isdir(f):
            f = os.path.join(f, "index.html")
        if os.path.commonpath([root, f]) != root or not os.path.isfile(f):
            raise HTTPException(
                404,
                "no report here: build it with scripts/build_report.py (see the README), or set STRATASTILLS_REPORT to its folder",
            )
        return FileResponse(f, headers={"Cache-Control": "no-cache"})

    # ---- the Browser: folders of the source roots, their pictures as cached thumbnails, adding them to a project (browser.py) --------------------------------------------------
    @app.get("/api/browse/folders")
    def browse_folders(folder: str | None = None):
        return browser.folders(folder)

    @app.get("/api/browse/pictures")
    def browse_pictures(folder: str):
        return browser.pictures(folder)

    @app.get("/api/browse/thumb")
    def browse_thumb(folder: str, stem: str, source: str = "embedded", px: int = 320):
        path = browser.thumb(folder, stem, source, px)
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/project/thumb")
    def project_thumb(id: str, item: str, variant: str | None = None, px: int = 320):
        path = browser.item_thumb(id, item, px, variant)
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    @app.post("/api/browse/add")
    def browse_add(b: BrowseAddIn):
        return browser.add(b.project, b.name, b.group, b.folders, b.subfolders, b.pictures)

    @app.get("/api/projects")
    def list_projects():
        return P.list_projects()

    @app.post("/api/projects")
    def new_project(b: NewProject):
        return P.create(b.name, b.sources, b.group)

    @app.get("/api/project")
    def get_project(id: str):
        return P.load(id)

    @app.get("/api/project/shots")
    def get_shots(id: str):
        out = []
        for src, sh in P.shots(id):
            out.append(dict(source=src, unreachable=True) if sh is None else dict(sh.to_json(), source=src))
        return out

    @app.get("/api/project/sources")
    def get_sources(id: str):
        return P.source_summaries(id)

    @app.get("/api/project/items")
    def get_items(id: str, source: str):
        return P.source_items(id, source)

    @app.get("/api/project/item")
    def get_item(id: str, item: str):
        return P.get_item(id, item)

    @app.put("/api/project/primary")
    def put_primary(id: str, item: str, b: PrimaryIn):
        return P.set_primary(id, item, b.variant)

    @app.get("/api/project/image")
    def get_image(id: str, item: str, variant: str | None = None, transform: str = "original", px: int = 1600):
        path, _ = preview.render(id, item, variant, transform, px)
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/project/crop")
    def get_crop(
        id: str,
        item: str,
        variant: str | None = None,
        transform: str = "original",
        x: float = 0.5,
        y: float = 0.5,
        size: int = 200,
        zoom: int = 2,
    ):
        try:
            return Response(preview.crop(id, item, variant, transform, x, y, size, zoom), media_type="image/jpeg")
        except preview.NotReady as e:
            return JSONResponse(
                dict(e.status, detail="the full-resolution copy of this picture is still being made"), status_code=202
            )

    @app.get("/api/project/fullres")
    def get_fullres(id: str, item: str, variant: str | None = None):
        return preview.fullres_status(id, item, variant)

    @app.get("/api/project/transform")
    def get_transform(id: str, item: str, variant: str | None = None, transform: str = "original"):
        _, info = preview.render(id, item, variant, transform, 1600)
        return info

    @app.get("/api/project/detail")
    def get_detail(id: str, item: str, variant: str | None = None):
        it = P.get_item(id, item)
        v = next((x for x in it["variants"] if x["id"] == (variant or it["primary"])), None)
        if v is None:
            raise HTTPException(400, "no such variant")
        try:
            return X.measure_detail(id, v["path"])
        except Exception as e:
            raise HTTPException(400, str(e))

    # ---- pipelines: presets, generating a variant, rules for a whole source -------------------------------------------------------------------------------------------------------------------------------------
    @app.get("/api/pipelines")
    def get_pipelines():
        return PL.list_presets()

    @app.put("/api/pipeline")
    def put_pipeline(name: str, b: PresetIn):
        return PL.save_preset(name, b.label, b.stages)

    @app.delete("/api/pipeline")
    def delete_pipeline(name: str):
        PL.delete_preset(name)
        return PL.list_presets()

    @app.get("/api/look")
    def look_versions():
        """The look's versions with their arena rating, and which one 'best' is (the Generate panel's Look list)."""
        from stratastills import look

        r = look.ratings()
        return dict(
            best=look.best(),
            versions=[
                dict(name=v, rating=r.get(v, {}).get("rating"), votes=r.get(v, {}).get("votes", 0))
                for v in look.versions()
            ],
        )

    @app.post("/api/project/generate/check")
    def check_generate(id: str, item: str, b: GenerateIn):
        key, have = PL.find_existing(id, item, b.variant, b.stages, b.preset, b.options)
        st = PL.resolve(b.preset, b.options, b.stages)
        return dict(
            key=key,
            exists=have is not None,
            variant=have["id"] if have else None,
            stages=st,
            summary=PL.summary_for(id, item, b.variant, st),
        )

    # Generating and applying the rules are jobs of the durable queue (jobs.py); /api/jobs lists, cancels and runs them again (strata-python's routes).
    @app.post("/api/project/generate")
    def start_generate(id: str, item: str, b: GenerateIn):
        """The job that makes this picture (the one already running for the same settings, if any), or {state: exists, variant} when it was made before."""
        _, have = PL.find_existing(id, item, b.variant, b.stages, b.preset, b.options)
        if have is not None:
            return dict(state="exists", variant=have["id"])
        return J.queue().get(J.enqueue_generate(id, item, b.variant, b.preset, b.options, b.stages)).to_task()

    @app.post("/api/project/correction/copy")
    def copy_correction(id: str, item: str, b: CopyCorrectionIn):
        """Queue the same settings, correction included, for other pictures: {queued, existing}: how many will be made, how many had been made before."""
        todo = PL.copy_correction(id, item, b.variant, b.items)
        for iid, v, stages, origin, made in todo:
            if made is None:
                J.enqueue_generate(id, iid, v, None, None, stages, copied_from=origin)
        have = sum(made is not None for *_, made in todo)
        return dict(queued=len(todo) - have, existing=have)

    @app.get("/api/project/generate")
    def generate_status(id: str, item: str):
        """The item's newest generate job, or {state: idle}."""
        return J.latest(J.GENERATE, J.item_domain(id, item)) or dict(state="idle")

    @app.get("/api/project/generated/file")
    def generated_file(id: str, item: str, variant: str):
        v = next(
            (x for x in P.get_item(id, item)["variants"] if x["id"] == variant and x["kind"] == "generated"),
            None,
        )
        if v is None or not os.path.isfile(v["path"]):
            raise HTTPException(404, "no such generated picture")
        return FileResponse(v["path"], filename=f"{item.split('~')[-1]}-{v['output'][0]}x{v['output'][1]}{v['ext']}")

    @app.get("/api/project/rules")
    def get_rules(id: str):
        return dict(rules=PL.rules(id), pending=len(PL.pending(id)))

    @app.put("/api/project/rules")
    def put_rules(id: str, b: RulesIn):
        PL.set_rules(id, b.rules)
        return dict(rules=PL.rules(id), pending=len(PL.pending(id)))

    @app.post("/api/project/apply")
    def start_apply(id: str, workers: int | None = None):
        """The job that makes what the project's rules ask for (the running one, if any)."""
        PL.rules(id)
        return J.queue().get(J.enqueue_apply(id, workers)).to_task()

    @app.get("/api/project/apply")
    def apply_status(id: str):
        """The project's newest apply job, or {state: idle}."""
        return J.latest(J.APPLY, id) or dict(state="idle")

    @app.delete("/api/project/apply")
    def stop_apply(id: str):
        """Stop the project's apply job before its next picture (the pictures being made finish)."""
        t = J.latest(J.APPLY, id)
        if t is None:
            return dict(state="idle")
        J.queue().cancel(int(t.id))
        return J.latest(J.APPLY, id)

    @app.post("/api/project/sources")
    def add_source(id: str, b: SourcePath):
        return P.add_source(id, b.path)

    @app.delete("/api/project/sources")
    def remove_source(id: str, path: str):
        return P.remove_source(id, path)

    # Last: /assets, the files beside index.html, and the React app (else the plain stand-in page) at every other path outside /api, each with a relative <base href>
    # so a reload or a shared link opens that screen, at the server's root and behind Caddy at /strata-stills/ alike.
    web.add_web(app, STATIC, LANDING)
    return app


def main(argv=None):
    """`--host` (default 127.0.0.1) and `--port` (default 8361), through strata-python's runner."""
    web.serve(create_app(), argv, default_port=8361, banner=f"projects folder: {settings.projects_dir()}")
