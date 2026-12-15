import pytest
from fastapi.testclient import TestClient

from finguard.api.app import create_app
from finguard.fraud.synthetic import make_fake
from finguard.fraud.train import run


@pytest.fixture(scope="module")
def fake():
    return make_fake(n=6000, fraud_rate=0.02)


@pytest.fixture(scope="module")
def client(tmp_path_factory, fake):
    out = tmp_path_factory.mktemp("model")
    run(fake, out, models=["xgboost"], strategies=["class_weight"], n_jobs=1, n_boot=20)
    with TestClient(create_app(out / "artifacts" / "fraud_model.joblib")) as c:
        yield c


@pytest.fixture
def no_model_client(tmp_path):
    with TestClient(create_app(tmp_path / "missing.joblib")) as c:
        yield c


def _txns(df, n):
    return df.drop(columns="Class").head(n).to_dict(orient="records")


def test_health(client):
    body = client.get("/health").json()
    assert body["fraud_model_loaded"] is True
    assert body["fraud_model"] == "xgboost+class_weight"


def test_score_with_reasons(client, fake):
    r = client.post("/fraud/score", json={"transactions": _txns(fake, 25)})
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 25
    for res in body["results"]:
        assert 0 <= res["fraud_probability"] <= 1
        assert (res["reasons"] is not None) == res["flagged"]  # default: flagged only
    everything = client.post("/fraud/score", json={"transactions": _txns(fake, 5),
                                                   "explain": "all"}).json()
    assert all(isinstance(r["reasons"], list) for r in everything["results"])
    assert body["flagged_count"] == sum(x["flagged"] for x in body["results"])


def test_score_flags_frauds_more_than_legit(client, fake):
    frauds = fake[fake.Class == 1].drop(columns="Class").head(20).to_dict(orient="records")
    legit = fake[fake.Class == 0].drop(columns="Class").head(20).to_dict(orient="records")
    pf = [x["fraud_probability"] for x in client.post(
        "/fraud/score", json={"transactions": frauds, "explain": "none"}).json()["results"]]
    pl = [x["fraud_probability"] for x in client.post(
        "/fraud/score", json={"transactions": legit, "explain": "none"}).json()["results"]]
    assert sum(pf) / len(pf) > sum(pl) / len(pl)


def test_score_rejects_bad_input(client, fake):
    txn = _txns(fake, 1)[0]
    assert client.post("/fraud/score", json={"transactions": []}).status_code == 422
    assert client.post("/fraud/score", json={"transactions": [{**txn, "Amount": -5}]}
                       ).status_code == 422
    missing = {k: v for k, v in txn.items() if k != "V14"}
    assert client.post("/fraud/score", json={"transactions": [missing]}).status_code == 422
    assert client.post("/fraud/score", json={"transactions": [{**txn, "extra": 1}]}
                       ).status_code == 422


def test_score_without_model_is_503(no_model_client):
    assert no_model_client.get("/health").json()["fraud_model_loaded"] is False
    txn = {"Time": 0, "Amount": 1, **{f"V{i}": 0 for i in range(1, 29)}}
    assert no_model_client.post("/fraud/score", json={"transactions": [txn]}).status_code == 503


def test_tax_compute(no_model_client):
    r = no_model_client.post("/tax/compute", json={"profile": {"gross_salary": 1_300_000}})
    body = r.json()
    assert body["new"]["total_tax"] == pytest.approx(26_000)  # rebate marginal relief
    assert body["cheaper"] == "new"


def test_tax_plan(no_model_client):
    r = no_model_client.post("/tax/plan", json={
        "profile": {"gross_salary": 2_000_000, "sec_80c": 100_000,
                    "home_loan_interest": 200_000, "health_self": 25_000,
                    "health_parents": 50_000, "parents_senior": True,
                    "hra_exemption": 250_000},
        "preferences": {"budget": 150_000, "max_lock_in_years": 40},
    })
    body = r.json()
    assert body["recommended_regime"] == "old"
    assert body["tax_after"] == pytest.approx(187_200)
    assert [a["section_1961"] for a in body["actions"]] == ["80C", "80CCD(1B)"]


def test_tax_validation_and_unknown_fy(no_model_client):
    assert no_model_client.post("/tax/compute", json={"profile": {"gross_salary": -1}}
                                ).status_code == 422
    assert no_model_client.post("/tax/compute", json={
        "profile": {"gross_salary": 1}, "fy": "../../etc"}).status_code == 422
    assert no_model_client.post("/tax/compute", json={
        "profile": {"gross_salary": 1}, "fy": "1999-00"}).status_code == 404
    assert no_model_client.get("/tax/rules/2026-27").json()["financial_year"] == "2026-27"
    assert no_model_client.get("/tax/rules/2030-31").status_code == 404
