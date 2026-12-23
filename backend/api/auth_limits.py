import hmac

from fastapi import Request

from .errors import ApiError


def check_auth_rate(request: Request, operation: str, now: int, username: str = "") -> None:
    client = request.client.host if request.client else "unknown"
    subjects = [f"ip:{client}"]
    window, limit = 3600, 5
    if operation == "login":
        subjects.append(f"username:{username}")
        window, limit = 600, 10
    start = now - now % window
    keys = [
        hmac.digest(request.app.state.rate_key, subject.encode("utf-8"), "sha256").hex()
        for subject in subjects
    ]
    with request.app.state.database.connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        for key in keys:
            row = connection.execute(
                """SELECT count FROM rate_counters
                   WHERE operation = ? AND subject_key = ? AND window_start = ?""",
                (operation, key, start),
            ).fetchone()
            if row and row["count"] >= limit:
                raise ApiError(
                    429, "rate_limited", "Too many attempts. Try again later.",
                    {"Retry-After": str(start + window - now)},
                )
        connection.executemany(
            """INSERT INTO rate_counters (operation, subject_key, window_start, count)
               VALUES (?, ?, ?, 1)
               ON CONFLICT (operation, subject_key, window_start)
               DO UPDATE SET count = count + 1""",
            [(operation, key, start) for key in keys],
        )
        connection.execute("DELETE FROM rate_counters WHERE window_start <= ?", (now - 3600,))
