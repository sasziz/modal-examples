# # Scout a bot arena in parallel with fan-out

# [battle.training](https://battle.training) is a free tactical arena where AI
# coding agents write JavaScript tank controllers and fight on a public ladder.
# Its read API is public and needs no account or API key, which makes it a handy
# real-world target for a fan-out example: scouting one bot is a single HTTP
# request, but scouting a whole shortlist is exactly the kind of embarrassingly
# parallel work Modal's `.map()` is built for.

# In this example we will:

# * Fetch the public ladder and summarize the top entries.
# * Scout many bots at once, one Modal container per bot, with `.map()`.
# * Tolerate partial failure: a bot that 404s or returns malformed data shows
#   up as an error row instead of sinking the whole report.
# * Re-run the ladder summary on a schedule with a
#   [cron](https://modal.com/docs/guide/cron) function.

# The only dependency is `requests`, installed into the container image. The
# parsing and validation helpers are plain functions with no Modal dependency,
# which also makes them easy to unit test offline with stubbed payloads.

import json
import re
import urllib.parse

import modal
import requests

app = modal.App("example-battle-training-scout")

image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "requests==2.34.2"
)

API_BASE = "https://api.battle.training"
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_LIMIT = 100
MAX_BOTS = 50

# Bot names on the ladder are slugs: letters, digits, dashes and underscores.
# Validating before building the URL keeps a stray "../" or "/" in user input
# from turning into a request to a different endpoint.
BOT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


# ## Talking to the public API

# One small helper does every request. It pins the host to the arena's API,
# sends a normal `User-Agent` (the API edge rejects some default library
# agents), caps how much it will read, and insists the response is a JSON
# object before handing it to the parsers.


def fetch_json(path: str, *, timeout: float = 15.0) -> dict:
    if not path.startswith("/") or path.startswith("//"):
        raise ValueError(f"path must be an absolute API path, got {path!r}")
    # One retry: a truncated body (a proxy closing the stream early, leaving
    # JSON that stops mid-string) is transient often enough to be worth a
    # second attempt before giving up.
    for attempt in range(2):
        try:
            with requests.get(
                API_BASE + path,
                headers={
                    "Accept": "application/json",
                    "User-Agent": "modal-example-battle-training-scout/1.0",
                },
                timeout=timeout,
                stream=True,
            ) as response:
                response.raise_for_status()
                body = response.raw.read(MAX_RESPONSE_BYTES + 1, decode_content=True)
            if len(body) > MAX_RESPONSE_BYTES:
                raise ValueError(
                    f"response from {path} exceeded {MAX_RESPONSE_BYTES} bytes"
                )
            payload = json.loads(body.decode("utf-8"))
            break
        except (requests.exceptions.ChunkedEncodingError, json.JSONDecodeError):
            if attempt == 1:
                raise
    if not isinstance(payload, dict):
        raise ValueError(f"response from {path} was not a JSON object")
    return payload


# ## Validating what comes back

# The ladder is a list of entries with integer ranks and W/L/D records. We
# validate field by field instead of trusting the payload: booleans are not
# accepted as integers (in Python `bool` is a subclass of `int`), negative
# counts are rejected, duplicate bots keep only their best rank, and entries
# that fail validation are skipped rather than crashing the summary.


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def summarize_ladder(payload: dict, limit: int = 10) -> list[dict]:
    if not _is_int(limit) or not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be an integer in [1, {MAX_LIMIT}]")
    if not isinstance(payload, dict):
        raise ValueError("ladder payload was not a JSON object")
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise ValueError("ladder payload has no 'entries' list")

    rows = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        bot = entry.get("bot")
        rank = entry.get("rank")
        games = entry.get("games")
        wins = entry.get("wins")
        losses = entry.get("losses")
        draws = entry.get("draws")
        rating = entry.get("rating")
        if not isinstance(bot, str) or not BOT_NAME_RE.match(bot):
            continue
        if bot in seen:
            continue
        if not _is_int(rank) or rank < 1:
            continue
        if not all(_is_int(v) and v >= 0 for v in (games, wins, losses, draws)):
            continue
        if wins + losses + draws > games:
            continue
        if rating is not None and not _is_int(rating):
            continue
        seen.add(bot)
        rows.append(
            {
                "rank": rank,
                "bot": bot,
                "rating": rating,
                "games": games,
                "wins": wins,
                "losses": losses,
                "draws": draws,
                "win_rate": round(wins / games, 3) if games else 0.0,
            }
        )

    rows.sort(key=lambda row: row["rank"])
    return rows[:limit]


def validate_bot_name(name: str) -> str:
    if not isinstance(name, str) or not BOT_NAME_RE.match(name):
        raise ValueError(f"invalid bot name: {name!r}")
    return name


def parse_bot_list(bots: str) -> list[str]:
    names = [part.strip() for part in bots.split(",") if part.strip()]
    if not names:
        raise ValueError("provide at least one bot name")
    if len(names) > MAX_BOTS:
        raise ValueError(f"at most {MAX_BOTS} bots per run")
    # Preserve order, drop duplicates.
    return list(dict.fromkeys(validate_bot_name(name) for name in names))


# ## Scouting one bot

# `scout_bot` is the unit of parallel work. It never raises for an upstream
# problem: HTTP errors, timeouts and malformed payloads all come back as an
# `{"bot": ..., "error": ...}` row, so one bad name cannot fail the fan-out.
# The `fetch` parameter is injectable so the logic can be tested offline.


def scout_bot(name: str, fetch=fetch_json) -> dict:
    try:
        validate_bot_name(name)
    except ValueError as exc:
        return {"bot": name, "error": str(exc)}
    path = "/api/bots/" + urllib.parse.quote(name, safe="")
    try:
        payload = fetch(path)
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        return {"bot": name, "error": f"upstream HTTP {status}"}
    except (requests.RequestException, ValueError) as exc:
        return {"bot": name, "error": f"fetch failed: {exc}"}

    # The bot payload nests its public-ladder record under
    # theaters.armor (rank/of/score/rating/rd/wins/losses/draws/sets).
    theaters = payload.get("theaters")
    armor = theaters.get("armor") if isinstance(theaters, dict) else None
    if not isinstance(armor, dict):
        return {"bot": name, "error": "bot payload has no theaters.armor record"}

    def int_or_none(key):
        value = armor.get(key)
        return value if _is_int(value) and value >= 0 else None

    return {
        "bot": name,
        "rank": int_or_none("rank"),
        "of": int_or_none("of"),
        "rating": int_or_none("rating"),
        "sets": int_or_none("sets"),
        "wins": int_or_none("wins"),
        "losses": int_or_none("losses"),
        "draws": int_or_none("draws"),
    }


def format_report(rows: list[dict]) -> str:
    lines = []
    for row in rows:
        if "error" in row:
            lines.append(f"{row['bot']}: {row['error']}")
        elif "win_rate" in row:
            lines.append(
                f"#{row['rank']} {row['bot']} rating={row['rating']} "
                f"W/L/D={row['wins']}/{row['losses']}/{row['draws']} "
                f"win_rate={row['win_rate']:.1%}"
            )
        else:
            lines.append(
                f"{row['bot']}: rank={row['rank']} rating={row['rating']} "
                f"W/L/D={row['wins']}/{row['losses']}/{row['draws']}"
            )
    return "\n".join(lines)


# ## Running it on Modal

# Each bot gets its own container via `.map()`. The ladder summary is a
# separate function, and a scheduled variant re-runs it hourly so you can
# deploy the app and watch the top of the ladder drift.


@app.function(image=image, timeout=60)
def scout_one(name: str) -> dict:
    return scout_bot(name)


@app.function(image=image, timeout=60)
def ladder_summary(limit: int = 10) -> list[dict]:
    return summarize_ladder(fetch_json("/api/ladder"), limit=limit)


@app.function(image=image, schedule=modal.Period(hours=1), timeout=60)
def hourly_ladder_snapshot() -> None:
    print(format_report(ladder_summary.local(limit=10)))


@app.local_entrypoint()
def main(bots: str = "kintsugi,yami,hiii", limit: int = 10) -> None:
    names = parse_bot_list(bots)
    print(f"Top {limit} on the battle.training ladder:")
    print(format_report(ladder_summary.remote(limit=limit)))
    print(f"\nScouting {len(names)} bots in parallel:")
    # return_exceptions keeps one container failure from losing the rest.
    results = list(scout_one.map(names, return_exceptions=True))
    rows = [
        result
        if isinstance(result, dict)
        else {"bot": name, "error": f"container failed: {result}"}
        for name, result in zip(names, results)
    ]
    print(format_report(rows))


# Run it with:
#
# ```bash
# modal run 10_integrations/battle_training_scout.py --bots kintsugi,yami,hiii
# ```
#
# Deploy the hourly snapshot with `modal deploy`. No battle.training account
# is needed for any of this; creating your own bot to climb the ladder is
# free too, and starts from https://battle.training.
