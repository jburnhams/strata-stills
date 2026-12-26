import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from stratastills.server.app import create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATASTILLS_PROJECTS", str(tmp_path / "projects"))
    monkeypatch.setenv("STRATASTILLS_HOME", str(tmp_path / "home"))
    with TestClient(create_app()) as c:  # the lifespan runs the job worker
        yield c


def wait(client, url, **params):
    for _ in range(300):
        j = client.get(url, params=params).json()
        if j["state"] not in ("queued", "running"):
            return j
        time.sleep(0.1)
    raise AssertionError("still running")


def test_pipelines_generate_check_rules_and_download(client, tmp_path):
    src = tmp_path / "s"
    src.mkdir()
    rng = np.random.default_rng(0)
    Image.fromarray((rng.random((600, 800, 3)) * 255).astype("uint8")).save(src / "Y_1.JPG")
    client.post("/api/projects", json=dict(name="Demo", sources=[str(src)]))
    (s_,) = client.get("/api/project/sources", params=dict(id="demo")).json()
    iid = client.get("/api/project/items", params=dict(id="demo", source=s_["id"])).json()[0]["id"]
    q = dict(id="demo", item=iid)

    lk = client.get("/api/look").json()
    assert (
        lk["best"] == "auto5" and [v["name"] for v in lk["versions"]][-1] == "auto7"
    )  # no auto8 weights here: the fallback
    names = [p["name"] for p in client.get("/api/pipelines").json()]
    assert names[:3] == ["best", "archive", "web"]
    assert (
        client.put(
            "/api/pipeline",
            params=dict(name="mine"),
            json=dict(label="Mine", stages=[dict(stage="develop"), dict(stage="encode", quality=92)]),
        ).json()["label"]
        == "Mine"
    )
    assert (
        client.put(
            "/api/pipeline", params=dict(name="best"), json=dict(stages=[dict(stage="develop"), dict(stage="encode")])
        ).status_code
        == 400
    )
    assert [p["name"] for p in client.delete("/api/pipeline", params=dict(name="mine")).json()] == names

    assert client.get("/api/project/generate", params=q).json()["state"] == "idle"
    assert (
        "ok" in client.get("/api/project/detail", params=q).json()
        and client.get("/api/project/detail", params=dict(q, variant="raw")).status_code == 400
    )
    body = dict(options=dict(size="native", level=False, sharpen=False, quality=90))
    c = client.post("/api/project/generate/check", params=q, json=body).json()
    assert c["exists"] is False and c["summary"].startswith("JPEG q90") and c["stages"][0]["stage"] == "develop"
    assert (
        client.post("/api/project/generate/check", params=q, json=dict(options=dict(format="bmp"))).status_code == 400
    )
    assert client.post("/api/project/generate", params=q, json=body).json()["state"] in ("queued", "running", "done")
    j = wait(client, "/api/project/generate", **q)
    assert j["state"] == "done", j

    c2 = client.post("/api/project/generate/check", params=q, json=body).json()
    assert (
        c2["exists"]
        and c2["variant"] == "gen-" + c["key"]
        and client.post("/api/project/generate", params=q, json=body).json()
        == dict(state="exists", variant="gen-" + c["key"])
    )
    item = client.get("/api/project/item", params=q).json()
    gen = [v for v in item["variants"] if v["kind"] == "generated"]
    assert len(gen) == 1 and gen[0]["output"] == [800, 600]
    f = client.get("/api/project/generated/file", params=dict(q, variant=gen[0]["id"]))
    assert f.status_code == 200 and f.content[:2] == b"\xff\xd8"
    assert client.get("/api/project/generated/file", params=dict(q, variant="jpeg")).status_code == 404

    assert client.get("/api/project/rules", params=dict(id="demo")).json() == dict(rules=[], pending=0)
    assert (
        client.put(
            "/api/project/rules", params=dict(id="demo"), json=dict(rules=[dict(source=s_["id"], pipeline="web")])
        ).json()["pending"]
        == 1
    )
    assert (
        client.put(
            "/api/project/rules", params=dict(id="demo"), json=dict(rules=[dict(source=s_["id"], pipeline="nope")])
        ).status_code
        == 400
    )
    assert client.get("/api/project/apply", params=dict(id="demo")).json()["state"] == "idle" and client.post(
        "/api/project/apply", params=dict(id="demo")
    ).json()["state"] in ("queued", "running", "done")
    j = wait(client, "/api/project/apply", id="demo")
    assert (
        j["state"] == "done"
        and j["result"]["done"] == 1
        and j["result"]["failed"] == []
        and client.get("/api/project/rules", params=dict(id="demo")).json()["pending"] == 0
    )
    assert client.delete("/api/project/apply", params=dict(id="demo")).json()["state"] == "done"


def test_a_correction_is_copied_to_other_pictures(client, tmp_path):
    src = tmp_path / "s"
    src.mkdir()
    for n in (1, 2, 3):
        Image.fromarray(np.full((300, 400, 3), 60 + 20 * n, "uint8")).save(src / f"Y_{n}.JPG")
    client.post("/api/projects", json=dict(name="Demo", sources=[str(src)]))
    (s_,) = client.get("/api/project/sources", params=dict(id="demo")).json()
    a, b, c = (i["id"] for i in client.get("/api/project/items", params=dict(id="demo", source=s_["id"])).json())
    q = dict(id="demo", item=a)
    o = dict(size="native", level=False, sharpen=False, look="none", brightness=0.4)
    client.post("/api/project/generate", params=q, json=dict(options=o))
    r = wait(client, "/api/project/generate", **q)
    v = "gen-" + r["result"]["key"]
    url = "/api/project/correction/copy"
    assert client.post(url, params=q, json=dict(variant=v, items=[a, b, c])).json() == dict(queued=2, existing=0)
    for i in (b, c):
        assert wait(client, "/api/project/generate", id="demo", item=i)["state"] == "done"
        (g,) = [
            x
            for x in client.get("/api/project/item", params=dict(id="demo", item=i)).json()["variants"]
            if x["kind"] == "generated"
        ]
        assert g["copied_from"]["item"] == a and "brightness +0.4" in g["summary"]
    assert client.post(url, params=q, json=dict(variant=v, items=[b, c])).json() == dict(queued=0, existing=2)
    assert client.post(url, params=q, json=dict(variant="gen-x", items=[b])).status_code == 400
