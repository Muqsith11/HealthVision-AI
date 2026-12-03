import secrets
from pathlib import Path

from app import app
from services import auth, history

ROOT = Path(__file__).resolve().parent.parent
IMAGE = ROOT / "datasets" / "pneumonia" / "chest_xray" / "test" / "NORMAL" / "IM-0001-0001.jpeg"
PASSWORD = "correct-horse-battery"

client = app.test_client()
checks, emails = [], ["test@example.com"]  # the throwaway account from the curl test is cleaned up too


def check(label, condition):
    checks.append(bool(condition))
    print(("PASS  " if condition else "FAIL  ") + label)


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def register(name):
    email = f"test-{secrets.token_hex(4)}@example.com"
    emails.append(email)
    response = client.post("/api/register", json={"name": name, "email": email, "password": PASSWORD})
    return email, response


def analyse(token):
    with open(IMAGE, "rb") as f:
        return client.post("/api/predict", data={"module": "pneumonia", "image": (f, "scan.jpeg")},
                           headers=bearer(token), content_type="multipart/form-data")


try:
    alice_email, r = register("Alice")
    alice = r.get_json()
    check("register creates a 'user' account", r.status_code == 201 and alice["user"]["role"] == "user")
    bob_email, r = register("Bob")
    bob = r.get_json()

    check("wrong password gives 401",
          client.post("/api/login", json={"email": alice_email, "password": "nope-nope"}).status_code == 401)
    r = client.post("/api/login", json={"email": alice_email, "password": PASSWORD})
    check("correct password logs in", r.status_code == 200 and "token" in r.get_json())
    check("/api/me returns the account",
          client.get("/api/me", headers=bearer(alice["token"])).get_json()["email"] == alice_email)

    check("predict without a token gives 401", client.post("/api/predict").status_code == 401)
    r = analyse(alice["token"])
    check("signed-in user can run an analysis and it is saved",
          r.status_code == 200 and r.get_json()["saved_to_history"] is True)
    check("second user can run an analysis", analyse(bob["token"]).status_code == 200)

    alice_history = client.get("/api/history", headers=bearer(alice["token"])).get_json()
    check("a regular user sees only their own history",
          len(alice_history) == 1 and alice_history[0]["user_name"] == "Alice")
    check("history without a token gives 401", client.get("/api/history").status_code == 401)
    check("a regular user gets 403 on the admin list",
          client.get("/api/admin/users", headers=bearer(bob["token"])).status_code == 403)

    admin_email = f"test-admin-{secrets.token_hex(4)}@example.com"
    emails.append(admin_email)
    admin_token = auth.make_token(auth.create_user("Admin", admin_email, PASSWORD, role="admin"))
    r = client.get("/api/admin/users", headers=bearer(admin_token))
    check("admin can list users", r.status_code == 200 and any(u["email"] == alice_email for u in r.get_json()))
    check("admin can change a role",
          client.patch(f"/api/admin/users/{alice['user']['id']}/role", json={"role": "professional"},
                       headers=bearer(admin_token)).status_code == 200)
    check("an invalid role is refused",
          client.patch(f"/api/admin/users/{alice['user']['id']}/role", json={"role": "boss"},
                       headers=bearer(admin_token)).status_code == 400)

    pro_history = client.get("/api/history", headers=bearer(alice["token"])).get_json()
    check("a professional sees other people's results, with names",
          {"Alice", "Bob"} <= {h["user_name"] for h in pro_history})
    bob_history = client.get("/api/history", headers=bearer(bob["token"])).get_json()
    check("a regular user still sees only their own history",
          len(bob_history) == 1 and bob_history[0]["user_name"] == "Bob")
finally:
    ids = [str(u["_id"]) for u in auth._users().find({"email": {"$in": emails}})]
    history._collection().delete_many({"user_id": {"$in": ids}})
    auth._users().delete_many({"email": {"$in": emails}})
    print(f"\n{sum(checks)} of {len(checks)} checks passed (test accounts removed)")