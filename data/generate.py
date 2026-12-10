"""Generate a fully synthetic, Intervals.icu-shaped training history.

The output mimics the JSON you would export from Intervals.icu (activities,
wellness, gear) plus two small hand-rolled collections (goals, coach notes).
Nothing here is real athlete data: every value comes from a seeded RNG, so
the dataset is identical on every machine.

Usage:
    python data/generate.py                 # writes data/synthetic/
    python data/generate.py --out /tmp/x    # custom output folder
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import date, datetime, timedelta
from pathlib import Path

SEED = 42
START = date(2026, 8, 3)  # a Monday
END = date(2026, 11, 30)  # a Monday; "today" for the demo

SHOES = [
    {
        "id": "g1",
        "name": "Cloudline Trainer",
        "type": "Shoes",
        "initial_km": 140.0,
        "purchased": "2026-06-20",
        "use": "daily trainer for easy, recovery and long runs",
    },
    {
        "id": "g2",
        "name": "Velox Racer",
        "type": "Shoes",
        "initial_km": 60.0,
        "purchased": "2026-07-15",
        "use": "carbon-plated shoe for tempo and interval sessions",
    },
    {
        "id": "g3",
        "name": "Trailmark GTX",
        "type": "Shoes",
        "initial_km": 90.0,
        "purchased": "2026-05-02",
        "use": "trail shoe for off-road Saturday runs",
    },
    {
        "id": "g4",
        "name": "Aero Daily 2",
        "type": "Shoes",
        "initial_km": 610.0,
        "purchased": "2025-09-01",
        "use": "old daily trainer, rotated out in September",
    },
]

EASY_COMMENTS = [
    "felt relaxed",
    "legs a bit heavy",
    "nice and easy",
    "windy along the river",
    "warm and humid",
    "chatty pace with a friend",
    "kept it conversational",
]
HARD_COMMENTS = [
    "felt strong",
    "struggled on the last rep",
    "hit all splits",
    "breathing under control",
    "hot, faded at the end",
    "smooth and controlled",
]


def pace_str(sec_per_km: float) -> str:
    """Format seconds per km as m:ss."""
    m, s = divmod(round(sec_per_km), 60)
    return f"{m}:{s:02d}"


def plan_for(day: date, week: int, rng: random.Random) -> tuple[str, str] | None:
    """Return (name, kind) of the planned session for a day, or None for rest."""
    wd = day.weekday()
    if date(2026, 10, 12) <= day <= date(2026, 10, 16):  # sick week
        return None
    if wd == 0:
        return None
    if wd == 1:
        return rng.choice(
            [
                ("Track 6x800m", "intervals"),
                ("Intervals 5x1km", "intervals"),
                ("Hill repeats 8x90s", "intervals"),
            ]
        )
    if wd == 2:
        return ("Easy run", "easy")
    if wd == 3:
        return rng.choice(
            [
                ("Tempo 3x10min", "tempo"),
                ("Tempo 2x15min", "tempo"),
                ("Threshold tempo 25min", "tempo"),
            ]
        )
    if wd == 4:
        return ("Recovery jog", "recovery") if rng.random() < 0.5 else None
    if wd == 5:
        return ("Trail easy", "trail") if week % 3 == 2 else ("Easy run", "easy")
    return ("Long run with MP finish", "long") if week % 4 == 3 else ("Long run", "long")


def make_activity(n: int, day: date, week: int, name: str, kind: str, rng: random.Random) -> dict:
    """Build one Intervals.icu-like activity dict."""
    fitness = week / 17  # 0 -> 1 over the block: paces get a little faster
    if kind == "easy":
        km, pace, hr = (
            rng.uniform(8, 12),
            rng.uniform(325, 345) - 8 * fitness,
            rng.uniform(138, 148),
        )
    elif kind == "recovery":
        km, pace, hr = rng.uniform(5, 7), rng.uniform(355, 370), rng.uniform(126, 134)
    elif kind == "trail":
        km, pace, hr = rng.uniform(10, 14), rng.uniform(380, 420), rng.uniform(140, 150)
    elif kind == "tempo":
        km, pace, hr = (
            rng.uniform(10, 14),
            rng.uniform(288, 298) - 10 * fitness,
            rng.uniform(158, 166),
        )
    elif kind == "intervals":
        km, pace, hr = (
            rng.uniform(9, 11),
            rng.uniform(292, 305) - 8 * fitness,
            rng.uniform(154, 162),
        )
    else:  # long
        km = min(18 + week * 0.8 + rng.uniform(-1, 1), 32)
        pace, hr = rng.uniform(315, 335) - 6 * fitness, rng.uniform(144, 152)
    km = round(km, 2)
    moving = int(km * pace)
    intensity = {
        "recovery": 0.62,
        "easy": 0.7,
        "trail": 0.74,
        "long": 0.76,
        "intervals": 0.9,
        "tempo": 0.88,
    }[kind]
    load = round(moving / 3600 * intensity**2 * 100)
    gear = {
        "easy": "g1",
        "recovery": "g1",
        "long": "g1",
        "trail": "g3",
        "tempo": "g2",
        "intervals": "g2",
    }[kind]
    if gear == "g1" and day < date(2026, 9, 1) and rng.random() < 0.5:
        gear = "g4"
    hour = rng.choice([6, 7, 7, 18, 19]) if day.weekday() < 5 else rng.choice([8, 9])
    start = datetime(day.year, day.month, day.day, hour, rng.randint(0, 59))
    comments = HARD_COMMENTS if kind in ("tempo", "intervals") else EASY_COMMENTS
    return {
        "id": f"i{100000 + n}",
        "start_date_local": start.isoformat(),
        "type": "Run",
        "name": name,
        "description": rng.choice(comments),
        "distance": round(km * 1000),
        "moving_time": moving,
        "average_speed": round(1000 / pace, 3),
        "pace": pace_str(pace),
        "average_heartrate": round(hr),
        "max_heartrate": round(hr + rng.uniform(10, 22)),
        "icu_training_load": load,
        "icu_intensity": round(intensity * 100, 1),
        "gear": {"id": gear, "name": next(s["name"] for s in SHOES if s["id"] == gear)},
    }


def generate(out: Path, seed: int = SEED) -> dict[str, int]:
    """Generate all collections into ``out`` and return record counts."""
    rng = random.Random(seed)
    activities: list[dict] = []
    wellness: list[dict] = []
    ctl = atl = 42.0
    ctl_hist: list[float] = []
    weight, vo2 = 71.8, 53.0
    day, n = START, 0
    while day <= END:
        week = (day - START).days // 7
        planned = plan_for(day, week, rng)
        load = 0
        if planned and rng.random() > 0.04:  # occasional skipped session
            act = make_activity(n, day, week, *planned, rng)
            activities.append(act)
            load = act["icu_training_load"]
            n += 1
        ctl += (load - ctl) / 42
        atl += (load - atl) / 7
        ctl_hist.append(ctl)
        sick = date(2026, 10, 11) <= day <= date(2026, 10, 17)
        weight += rng.uniform(-0.15, 0.12)
        vo2 += rng.uniform(-0.05, 0.09)
        hrv = rng.gauss(62, 4) - (atl - ctl) * 0.35 - (14 if sick else 0)
        sleep_h = max(5.2, min(9.0, rng.gauss(7.4, 0.6) - (0.8 if sick else 0)))
        wellness.append(
            {
                "id": day.isoformat(),
                "sleepSecs": int(sleep_h * 3600),
                "sleepScore": int(max(40, min(98, 60 + (sleep_h - 6) * 12 + rng.uniform(-6, 6)))),
                "hrv": round(hrv, 1),
                "restingHR": round(
                    47 + rng.uniform(-1.5, 1.5) + (6 if sick else 0) + max(0, atl - ctl) * 0.1
                ),
                "weight": round(weight, 1),
                "vo2max": round(vo2, 1),
                "ctl": round(ctl, 1),
                "atl": round(atl, 1),
                "rampRate": round(ctl - (ctl_hist[-8] if len(ctl_hist) > 7 else ctl_hist[0]), 2),
                "fatigue": min(
                    5,
                    max(
                        1, round(2 + (atl - ctl) / 12 + rng.uniform(-0.6, 0.6) + (2 if sick else 0))
                    ),
                ),
                "soreness": min(5, max(1, round(2 + (atl - ctl) / 15 + rng.uniform(-0.6, 0.6)))),
                "comments": "sick, head cold" if sick else "",
            }
        )
        day += timedelta(days=1)

    gear = []
    for shoe in SHOES:
        km = (
            shoe["initial_km"]
            + sum(a["distance"] for a in activities if a["gear"]["id"] == shoe["id"]) / 1000
        )
        gear.append(
            {
                "id": shoe["id"],
                "name": shoe["name"],
                "type": shoe["type"],
                "distance": round(km * 1000),
                "purchased": shoe["purchased"],
                "retired": "2026-09-01" if shoe["id"] == "g4" else None,
                "notes": shoe["use"],
            }
        )

    goals = [
        {
            "id": "race-a",
            "name": "Spring City Marathon",
            "category": "RACE_A",
            "start_date_local": "2027-04-11",
            "distance": 42195,
            "target_time": "3:05:00",
            "description": "A race: marathon goal, target 3:05 (about 4:23 /km).",
        },
        {
            "id": "race-b",
            "name": "Winter Half Marathon",
            "category": "RACE_B",
            "start_date_local": "2027-01-24",
            "distance": 21097,
            "target_time": "1:27:30",
            "description": "B race: half marathon as a fitness check on the way to the spring marathon.",
        },
        {
            "id": "goal-vol",
            "name": "Weekly volume",
            "category": "GOAL",
            "start_date_local": None,
            "distance": None,
            "target_time": None,
            "description": "Build to 75-80 km per week by January without injury.",
        },
    ]

    notes = [
        (
            "n01",
            "2026-08-09",
            ["easy", "hr"],
            "Base phase: keep easy runs truly easy, heart rate under 148 bpm.",
        ),
        (
            "n02",
            "2026-08-23",
            ["long", "pace"],
            "Long run pace looks good; do not chase pace on hot days, run by effort.",
        ),
        (
            "n03",
            "2026-09-06",
            ["calf", "injury"],
            "Calf niggle reported after the track session. Skip strides this week and foam roll the calf daily.",
        ),
        (
            "n04",
            "2026-09-13",
            ["calf", "injury", "tempo"],
            "Calf feels better. Return to tempo work gradually, no hills until next week.",
        ),
        (
            "n05",
            "2026-09-20",
            ["tempo", "pace"],
            "Tempo pace is improving: aim for 4:45 /km on the 3x10min reps.",
        ),
        (
            "n06",
            "2026-10-04",
            ["long", "pace"],
            "Long runs: slow the first half to 5:30 /km and finish the last 5 km at marathon pace.",
        ),
        (
            "n07",
            "2026-10-11",
            ["illness", "fatigue"],
            "Head cold: full rest until symptoms are gone, then two easy days before any intensity.",
        ),
        (
            "n08",
            "2026-10-19",
            ["illness", "hrv", "fatigue"],
            "Back from illness. HRV is still below baseline; replace Tuesday intervals with easy running.",
        ),
        (
            "n09",
            "2026-11-01",
            ["ramp", "load"],
            "November block: two quality sessions per week plus the long run. Watch the ramp rate, keep it under 6.",
        ),
        (
            "n10",
            "2026-11-15",
            ["shoes"],
            "Velox Racer is for quality days only, keep easy mileage on the Cloudline Trainer.",
        ),
        (
            "n11",
            "2026-11-22",
            ["sleep"],
            "Sleep has been short on weekdays; aim for 7.5 hours before tempo days.",
        ),
        (
            "n12",
            "2026-11-29",
            ["taper"],
            "Taper for the half starts in early January: volume down 30 percent, keep some intensity.",
        ),
    ]
    notes_json = [
        {"id": i, "date": d, "author": "coach", "text": t, "tags": tags} for i, d, tags, t in notes
    ]

    out.mkdir(parents=True, exist_ok=True)
    payloads = {
        "activities.json": activities,
        "wellness.json": wellness,
        "gear.json": gear,
        "goals.json": goals,
        "notes.json": notes_json,
    }
    for fname, payload in payloads.items():
        (out / fname).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return {k: len(v) for k, v in payloads.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "synthetic")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    counts = generate(args.out, args.seed)
    print(f"wrote {args.out}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
