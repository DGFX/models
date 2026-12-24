import re
from datetime import datetime, timedelta
from hashlib import sha256
from secrets import token_urlsafe

from server.problem import Problem
from server.records import EVERYONE, now, records

SESSION_COOKIE = "__Host-session"
OWNER = "owner"
COMMAND_LINK_LIFETIME = timedelta(days=7)
DEVICE_LINK_LIFETIME = timedelta(minutes=15)
SESSION_LIFETIME = timedelta(days=90)


def key_of(kind: str, token: str) -> str:
    return f"{kind}:{sha256(token.encode()).hexdigest()}"


def new_link_token(person: str, lifetime: timedelta) -> tuple[str, datetime]:
    if not re.fullmatch(r"[a-z0-9-]{1,40}", person) or person == EVERYONE:
        raise Problem("A name has small letters, digits and dashes only.")
    token = token_urlsafe(32)
    expires_at = now() + lifetime
    records[key_of("link", token)] = {"person": person, "expires_at": expires_at}
    return token, expires_at


def sign_in(link_token: str) -> str:
    link = records.pop(key_of("link", link_token), None)
    if link is None or link["expires_at"] <= now():
        raise Problem(
            "This sign-in link is used up or too old. Please make a new one.", 401
        )
    session_token = token_urlsafe(32)
    records[key_of("session", session_token)] = {
        "person": link["person"],
        "expires_at": now() + SESSION_LIFETIME,
    }
    return session_token


def sign_out(session_token: str) -> None:
    records.pop(key_of("session", session_token), None)


def person_of(session_token: str | None) -> str | None:
    if session_token is None:
        return None
    session = records.get(key_of("session", session_token))
    if session is None or session["expires_at"] <= now():
        return None
    return session["person"]
