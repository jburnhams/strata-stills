"""Projects. A project is a folder inside the projects directory (settings.projects_dir) holding `project.json`, the analysis and the output. It is separate from the photos:
a project has any number of SOURCE FOLDERS (a shoot on a drone card, a phone dump, a folder on the NAS ...), added and removed at any time. Source folders are only ever read.

  <projects_dir>/<id>/project.json   {schema, id, name, created, sources: [{path, added, rel?, stems?}]}  (`stems`: the source holds only those pictures)
  <projects_dir>/<id>/...            everything the pipeline makes for the project

Projects may be grouped in plain sub-folders of the projects directory (`<projects_dir>/2025/hazelmere/`): `list_projects` looks `MAX_DEPTH` levels down. A project's id is its path relative to the projects directory, with forward slashes."""

import datetime as dt
import os
import re

from stratastills import adjust, ingest, settings

SCHEMA = 1
FILE = "project.json"
MAX_DEPTH = 3


class ProjectError(ValueError):
    pass


def slugify(name):
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not s:
        raise ProjectError("a project needs a name")
    return s


def folder(pid, root=None):
    """The project's folder; refuses an id that would leave the projects directory."""
    root = root or settings.projects_dir()
    p = os.path.abspath(os.path.join(root, *pid.split("/")))
    if os.path.commonpath([root, p]) != root or p == root:
        raise ProjectError(f"bad project id {pid!r}")
    return p


def _store():
    from stratastills import projects_store

    return projects_store.get()  # the files (default) or, switched on in settings, schema `photos` (projects_store.py)


def load(pid, root=None):
    d = _store().read_doc(pid, folder(pid, root))
    if not isinstance(d, dict):
        raise ProjectError(f"no project {pid!r}")
    d.setdefault("sources", [])
    d["id"] = pid
    return d


def _save(doc, root=None):
    _store().write_doc(doc["id"], folder(doc["id"], root), {k: v for k, v in doc.items() if k != "id"})
    return doc


def create(name, sources=(), group=None, root=None):
    """A new project called `name` (its folder is the name slugified, inside `group` if given). Raises ProjectError if that folder already holds a project."""
    pid = "/".join([slugify(g) for g in (group or "").split("/") if g] + [slugify(name)])
    d = folder(pid, root)
    if os.path.exists(os.path.join(d, FILE)):
        raise ProjectError(f"project {pid!r} already exists")
    os.makedirs(d, exist_ok=True)
    doc = dict(
        schema=SCHEMA,
        id=pid,
        name=name.strip(),
        created=dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        sources=[],
    )
    _save(doc, root)
    for s in sources:
        doc = add_source(pid, s, root)
    return doc


def list_projects(root=None):
    """Every project under the projects directory, newest first: [{id, name, created, sources, n_sources}]. A folder that has a project.json is a project and is not searched further."""
    root = root or settings.projects_dir()
    out = []

    def walk(d, depth):
        for n in sorted(os.listdir(d)):
            p = os.path.join(d, n)
            if not os.path.isdir(p):
                continue
            if os.path.exists(os.path.join(p, FILE)):
                pid = os.path.relpath(p, root).replace(os.sep, "/")
                try:
                    doc = load(pid, root)
                except ProjectError:
                    continue
                out.append(
                    dict(
                        id=pid,
                        name=doc.get("name", n),
                        created=doc.get("created"),
                        sources=doc["sources"],
                        n_sources=len(doc["sources"]),
                    )
                )
            elif depth < MAX_DEPTH:
                walk(p, depth + 1)

    walk(root, 1)
    return sorted(out, key=lambda p: p["created"] or "", reverse=True)


def _rel_of(path):
    """`path` relative to the first source root that contains it (forward slashes), else None. A Windows UNC path (\\\\server\\share\\a\\b) that is not under a root counts as relative to its share ('a/b'), so projects made on Windows open on Linux."""
    ap = os.path.normcase(os.path.normpath(path))
    for r in settings.source_roots():
        nr = os.path.normcase(os.path.normpath(r))
        if ap == nr:
            return ""
        if ap.startswith(nr.rstrip("\\/") + os.sep) or ap.startswith(nr.rstrip("\\/") + "/"):
            return os.path.normpath(path)[len(os.path.normpath(r)) :].strip("\\/").replace("\\", "/")
    if path.startswith("\\\\"):
        parts = [x for x in path.split("\\") if x]
        if len(parts) > 2:
            return "/".join(parts[2:])
    return None


def resolve(source):
    """Where a source folder is on THIS machine: its path relative to a source root (`rel`, tried in each root in turn), else the stored path. A project made elsewhere (Windows UNC path, another mount point) therefore opens wherever one of the roots has the folder."""
    rel = source.get("rel")
    if rel is None:
        rel = _rel_of(source["path"])
    if rel:
        for r in settings.source_roots():
            c = os.path.join(r, *rel.split("/"))
            if os.path.isdir(c):
                return c
    return source["path"]


def add_source(pid, path, root=None, stems=None):
    """Add a source folder (it must exist and not already be one of the project's), whole or, with `stems`, for those pictures only. Paths are stored absolute; UNC paths (\\\\Server\\share) are kept as they are."""
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(path):
        raise ProjectError(f"not a folder: {path}")
    doc = load(pid, root)
    if any(os.path.normcase(s["path"]) == os.path.normcase(path) for s in doc["sources"]):
        raise ProjectError("that folder is already a source of this project")
    rel = _rel_of(path)
    src = dict(path=path, added=dt.datetime.now().astimezone().isoformat(timespec="seconds"))
    if rel:
        src["rel"] = rel
    if stems is not None:
        src["stems"] = sorted(set(stems))
    doc["sources"].append(src)
    return _save(doc, root)


def include(pid, path, stems=None, root=None):
    """Make `path` a source of the project, whole (`stems` None) or for those pictures only (a source's `stems`: the stems of the items it holds; absent = every picture in the folder). Idempotent: returns how much was added (1 for a folder made whole or newly added whole, the number of new stems otherwise; 0 when it was all there)."""
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(path):
        raise ProjectError(f"not a folder: {path}")
    doc = load(pid, root)
    s = next((x for x in doc["sources"] if os.path.normcase(x["path"]) == os.path.normcase(path)), None)
    if s is None:
        add_source(pid, path, root, stems)
        return 1 if stems is None else len(set(stems))
    have = s.get("stems")
    if have is None:
        return 0  # the whole folder is in already
    if stems is None:
        s.pop("stems")
        _save(doc, root)
        return 1
    new = set(stems) - set(have)
    if new:
        s["stems"] = sorted(set(have) | new)
        _save(doc, root)
    return len(new)


def _held(source, shots):
    """The shots of a source that it holds: all of them, or those named in its `stems`."""
    only = source.get("stems")
    return shots if only is None else [sh for sh in shots if sh.stem in set(only)]


def remove_source(pid, path, root=None):
    doc = load(pid, root)
    n = len(doc["sources"])
    doc["sources"] = [
        s for s in doc["sources"] if os.path.normcase(s["path"]) != os.path.normcase(os.path.abspath(path))
    ]
    if len(doc["sources"]) == n:
        raise ProjectError("not a source of this project")
    return _save(doc, root)


def shots(pid, root=None, recursive=False):
    """The shots of all the project's sources: [(source_path, Shot)] in source order, then by name. A source that is not reachable (a share that is off) is reported as a (path, None) entry rather than failing the rest."""
    out = []
    for s in load(pid, root)["sources"]:
        try:
            out += [(s["path"], sh) for sh in _held(s, ingest.scan(resolve(s), recursive=recursive))]
        except OSError:
            out.append((s["path"], None))
    return out


# ---- sources, items and the choices made on them ---------------------------------------------------------------------------------------------------------------------------------------------------------------------

STATE = "items.json"  # {item_id: {primary: variant_id}}: what the person chose, per item
GENERATED = "generated"  # <project>/generated/<item id>/<key>.jpg|.tif + <key>.json: the variants made by the app (export.py); a variant is identified by the key of the settings it was made with


def generated_dir(pid, iid, root=None):
    return os.path.join(folder(pid, root), GENERATED, iid.replace("/", "_"))


def read_sidecar(pid, iid, key, root=None):
    """The record of a generated picture (the sidecar JSON), or None."""
    return _store().read_sidecar(pid, folder(pid, root), iid, key, [x["path"] for x in load(pid, root)["sources"]])


def save_sidecar(pid, iid, key, rec, root=None):
    """Keep the record of a generated picture (the picture itself is already a file in generated_dir)."""
    _store().write_sidecar(pid, folder(pid, root), iid, key, rec)


def generated_variants(pid, iid, root=None):
    """The variants the app has made for an item, oldest first, in the same shape as a source file's: {id: 'gen-<key>', label, path, kind: 'generated', ext, key, preset, stages, summary, created, output, bytes, quality, source_variant (the file it was made from), copied_from (the {item, key} its correction was copied from, or None)}. Only those whose picture file still exists."""
    out = []
    for r in _store().generated(pid, folder(pid, root), iid, [x["path"] for x in load(pid, root)["sources"]]):
        w, h = r["output"]
        ext = os.path.splitext(r["file"])[1].lower()
        c = next((x for x in r.get("stages") or [] if x.get("stage") == "adjust"), {})
        fix = adjust.words(**{k: c.get(k, 0) for k in adjust.LIMITS})  # tells apart pictures that differ only in it
        out.append(
            dict(
                id="gen-" + r["key"],
                label=f"Generated {w}×{h}" + (f" ({fix})" if fix else ""),
                path=r["file"],
                kind="generated",
                ext=ext,
                key=r["key"],
                preset=r.get("preset"),
                stages=r.get("stages"),
                summary=r.get("summary"),
                created=r.get("created"),
                output=r["output"],
                bytes=r.get("bytes"),
                quality=r.get("quality"),
                source_variant=r.get("source_variant"),
                copied_from=r.get("copied_from"),
            )
        )
    return sorted(out, key=lambda v: v["created"] or "")


def source_id(path):
    """A short stable id of a source folder (the same folder is the same id whatever the case or slashes)."""
    import hashlib

    return hashlib.sha1(os.path.normcase(os.path.abspath(path)).encode()).hexdigest()[:8]


def item_id(sid, stem):
    return f"{sid}~{stem}"


def _source(pid, sid, root=None):
    for s in load(pid, root)["sources"]:
        if source_id(s["path"]) == sid:
            return s
    raise ProjectError(f"no source {sid!r} in project {pid!r}")


def load_state(pid, root=None):
    d = _store().read_state(pid, folder(pid, root))
    return d if isinstance(d, dict) else {}


def _save_state(pid, d, root=None):
    _store().write_state(pid, folder(pid, root), d)


def default_primary(shot):
    """The variant shown and processed unless the person picks another: the raw (a panorama's is a linear DNG, read by lineardng.py and developed in tiles when it is big: it has more than the JPEG), else the camera JPEG, else the first derived file."""
    v = {x["id"]: x for x in shot.variants()}
    for k in ("raw", "jpeg"):
        if k in v:
            return k
    return next(iter(v), None)


def source_summaries(pid, root=None):
    """Each source folder with what is in it: [{id, path, reachable, stills, panos, videos}]. An unreachable folder (a share that is off) is reported, not an error."""
    out = []
    for s in load(pid, root)["sources"]:
        d = dict(
            id=source_id(s["path"]),
            path=resolve(s),
            added=s.get("added"),
            reachable=True,
            stills=0,
            panos=0,
            videos=0,
            picked=None if s.get("stems") is None else len(s["stems"]),
        )
        try:
            for sh in _held(s, ingest.scan(resolve(s))):
                k = sh.kind
                d["stills" if k == "still" else "panos" if k == "pano" else "videos"] += 1
        except OSError:
            d["reachable"] = False
        out.append(d)
    return out


def source_items(pid, sid, root=None):
    """The items of one source: [{id, stem, kind, parent, primary, variants: [...]}] (videos included, marked by kind)."""
    s = _source(pid, sid, root)
    st = load_state(pid, root)
    out = []
    for sh in _held(s, ingest.scan(resolve(s))):
        iid = item_id(sid, sh.stem)
        vs = sh.variants() + generated_variants(pid, iid, root)
        prim = st.get(iid, {}).get("primary")
        if prim not in {v["id"] for v in vs}:
            prim = default_primary(sh)
        out.append(
            dict(
                id=iid,
                stem=sh.stem,
                kind=sh.kind,
                parent=sh.parent,
                primary=prim,
                chosen=iid in st,
                variants=vs,
                n_sidecars=len(sh.sidecars),
                video=sh.video,
            )
        )
    return out


def get_item(pid, iid, root=None):
    sid, _, stem = iid.partition("~")
    for it in source_items(pid, sid, root):
        if it["id"] == iid:
            return it
    raise ProjectError(f"no item {iid!r}")


def set_primary(pid, iid, variant, root=None):
    it = get_item(pid, iid, root)
    if variant not in {v["id"] for v in it["variants"]}:
        raise ProjectError(f"item {iid!r} has no variant {variant!r}")
    st = load_state(pid, root)
    st.setdefault(iid, {})["primary"] = variant
    _save_state(pid, st, root)
    return get_item(pid, iid, root)
