import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "core"))

from jester_actions import DCSActionExecutor


def collect_menu_states(menu_directory):
    states = defaultdict(set)

    def visit(value):
        if isinstance(value, dict):
            variants = value.get("state_variants")
            state_key = value.get("state_key")
            if state_key and isinstance(variants, dict):
                states[state_key].update(variants)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    paths = sorted(menu_directory.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No wheel definitions in {menu_directory}")
    for path in paths:
        with path.open(encoding="utf-8") as source:
            visit(json.load(source))
    return states


def build_inventory(menu_directory):
    executor = DCSActionExecutor.__new__(DCSActionExecutor)
    executor.menu_tree_dir = menu_directory
    states = collect_menu_states(menu_directory)
    state_cases = [(None, None)] + [
        (key, value)
        for key in sorted(states)
        for value in sorted(states[key])
    ]
    phrases = defaultdict(set)
    actions = set()

    for radar_stt_active in (False, True):
        for key, value in state_cases:
            executor.radar_stt_active = radar_stt_active
            executor.menu_states = dict(executor.INITIAL_MENU_STATES)
            if key is not None:
                executor.menu_states[key] = value
            menu_actions, _ = executor._load_menu_actions()
            for action_id, action in menu_actions.items():
                actions.add(action_id)
                action_phrases = (
                    action["phrases"]
                    | action["intent_synonyms"]
                    | action["state_toggle_aliases"]
                )
                for phrase in action_phrases:
                    if phrase:
                        phrases[phrase].add(action_id)

    return {
        "version": 1,
        "action_ids": sorted(actions),
        "phrases": [
            {"text": phrase, "action_ids": sorted(action_ids)}
            for phrase, action_ids in sorted(phrases.items())
        ],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Export the F-14 wheel's parser-recognized phrases."
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    inventory = build_inventory(PROJECT_ROOT / "Wheel_Menu" / "F-14A-B")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(inventory, destination, indent=2, ensure_ascii=False)
        destination.write("\n")
    print(
        f"Exported {len(inventory['action_ids'])} actions and "
        f"{len(inventory['phrases'])} phrases to {args.output}"
    )


if __name__ == "__main__":
    main()
