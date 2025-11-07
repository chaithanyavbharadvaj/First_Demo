# Sign to Speech Demo

Convert basic hand signs captured from a webcam into on-screen text and optional speech output.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python -m sign_speech --camera-index 0
```

- Press `q` to quit the window.
- Add `--no-audio` while debugging to silence speech.

## Project Structure

- `sign_speech/` – package with configuration, gesture classifier, video loop, and speech helper.
- `cli.py` – command line entry point (`python cli.py --help`).
- `tests/` – unit tests for the rule-based classifier.

## Future ideas

- Replace `simple_rule_based_label` with a custom trained model.
- Log gesture history to disk for dataset building.
- Add more UI overlays or multiple camera support.

## Supported signs (rule-based)

- HELLO: Open palm (all five fingers extended)
- GOOD: Thumbs up (others folded)
- YES: Fist (no fingers extended)
- PEACE: Index + middle up (V sign)
- ONE: Only index up
- OK: Thumb tip touching index tip (forming an "O")
- ILY: Thumb + index + pinky up; middle + ring folded (ASL "I love you")
- CALL_ME: Thumb + pinky up; others folded (🤙)
- ROCK: Index + pinky up; middle + ring folded (🤘)
- THREE: Index + middle + ring up; thumb + pinky folded
- FOUR: Index + middle + ring + pinky up; thumb folded

