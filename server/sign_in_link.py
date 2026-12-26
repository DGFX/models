import sys

import modal

from server.people import COMMAND_LINK_LIFETIME, OWNER, new_link_token
from server.problem import Problem
from server.records import APP


def main() -> None:
    person = sys.argv[1] if len(sys.argv) > 1 else OWNER
    address = modal.Function.from_name(APP, "web").get_web_url()
    try:
        token, expires_at = new_link_token(person, COMMAND_LINK_LIFETIME)
    except Problem as problem:
        sys.exit(problem.sentence)
    print(f"{address}/sign-in#{token}")
    print(f"Works once, until {expires_at:%Y-%m-%d %H:%M} UTC.")


if __name__ == "__main__":
    main()
