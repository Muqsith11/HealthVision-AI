import secrets

from services import auth

email = f"test-{secrets.token_hex(4)}@example.com"
checks = []


def check(label, condition):
    checks.append(condition)
    print(("PASS  " if condition else "FAIL  ") + label)


user = auth.create_user("Test User", email, "correct-horse-battery")
check("user created with role 'user'", user["role"] == "user")

check("correct password accepted", auth.authenticate(email.upper(), "correct-horse-battery")["id"] == user["id"])

for label, args in [("wrong password rejected", (email, "wrong-password")),
                    ("unknown email rejected", ("nobody@example.com", "x" * 10))]:
    try:
        auth.authenticate(*args)
        check(label, False)
    except auth.AuthError as error:
        check(label, error.status == 401)

try:
    auth.create_user("Dup", email, "another-password")
    check("duplicate email rejected", False)
except auth.AuthError as error:
    check("duplicate email rejected", error.status == 409)

try:
    auth.create_user("Short", "short@example.com", "abc")
    check("short password rejected", False)
except auth.AuthError:
    check("short password rejected", True)

token = auth.make_token(user)
check("token gives the same user back", (auth.user_from_token(token) or {}).get("id") == user["id"])
check("tampered token rejected", auth.user_from_token(token[:-2] + "xx") is None)
check("expired token rejected", auth.user_from_token(token, max_age=-1) is None)
check("garbage token rejected", auth.user_from_token("not-a-token") is None)

raw = auth._users().find_one({"email": email})
check("password is stored only as a hash", "correct-horse-battery" not in str(raw))

auth._users().delete_one({"email": email})
print(f"\n{sum(checks)} of {len(checks)} checks passed")