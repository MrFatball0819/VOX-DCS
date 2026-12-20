import gettext
import os
import re
from pathlib import Path
from typing import TypedDict


class DiscreteCommand(TypedDict):
    category: str
    categories: list[str]
    key: str | None


DEFAULT_BINDINGS = {
    "1": "lctrl+1",
    "2": "lctrl+2",
    "3": "lctrl+3",
    "4": "lctrl+4",
    "5": "lctrl+5",
    "6": "lctrl+6",
    "7": "lctrl+7",
    "8": "lctrl+8",
    "menu": "a",
    "close_menu": "lshift+a",
    "abort": "escape",
}

PILOT_INPUT_DIRECTORIES = {
    "shared": Path("Mods") / "aircraft" / "F14" / "Input" / "F-14" / "keyboard",
    "ab": Path("Mods") / "aircraft" / "F14" / "Input" / "F-14-Pilot" / "keyboard",
    "bu": Path("Mods") / "aircraft" / "F14" / "Input" / "F-14B-Pilot" / "keyboard",
}
SHARED_SAVED_PROFILE = "F-14"
AIRCRAFT_PROFILES = {
    "f-14a": ("ab", "F-14A"),
    "f-14a-135-gr": ("ab", "F-14A-135-GR"),
    "f-14b": ("ab", "F-14B"),
    "f-14b-upgrade": ("bu", "F-14B-Upgrade"),
    "f-14b(u)": ("bu", "F-14B-Upgrade"),
    "f-14bu": ("bu", "F-14B-Upgrade"),
}
BINDING_NAMES = {
    "Toggle Menu": "menu",
    "Close Menu": "close_menu",
    **{f"Command {slot}": str(slot) for slot in range(1, 9)},
    "Radar - Range Auto": "tid_range_auto",
    "Radar - Range 25": "tid_range_25",
    "Radar - Range 50": "tid_range_50",
    "Radar - Range 100": "tid_range_100",
    "Radar - Range 200": "tid_range_200",
    "Radar - Range 400": "tid_range_400",
}
OPTIONAL_BINDING_KEYS = {
    "tid_range_auto",
    "tid_range_25",
    "tid_range_50",
    "tid_range_100",
    "tid_range_200",
    "tid_range_400",
}


def resolve_f14_profile(aircraft_model: str | None) -> tuple[str, str] | None:
    if not isinstance(aircraft_model, str):
        return None
    normalized_model = re.sub(r"\s+", "", aircraft_model.strip().lower())
    return AIRCRAFT_PROFILES.get(normalized_model)


def resolve_f14_wheel_mapping(aircraft_model: str | None) -> str | None:
    profile = resolve_f14_profile(aircraft_model)
    if profile is not None and profile[0] == "ab":
        return "F-14A-B"
    return None


def find_dcs_saved_games() -> Path | None:
    user_profile = Path(os.environ.get("USERPROFILE", ""))
    saved_games = user_profile / "Saved Games"
    for folder in ("DCS", "DCS.openbeta"):
        candidate = saved_games / folder
        if candidate.is_dir():
            return candidate
    return None


def _find_dcs_install_dir() -> Path | None:
    candidates = []
    try:
        import winreg

        registry_locations = (
            (winreg.HKEY_CURRENT_USER, r"Software\Eagle Dynamics\DCS World"),
            (winreg.HKEY_LOCAL_MACHINE, r"Software\Eagle Dynamics\DCS World"),
            (winreg.HKEY_LOCAL_MACHINE, r"Software\WOW6432Node\Eagle Dynamics\DCS World"),
        )
        for hive, key_path in registry_locations:
            try:
                with winreg.OpenKey(hive, key_path) as key:
                    for value_name in ("Path", "InstallPath"):
                        try:
                            value, _ = winreg.QueryValueEx(key, value_name)
                        except OSError:
                            continue
                        if isinstance(value, str):
                            candidates.append(Path(value))
            except OSError:
                continue
    except ImportError:
        pass

    candidates.extend(
        Path(path)
        for path in (
            r"C:\Program Files\Eagle Dynamics\DCS World",
            r"C:\Program Files\Eagle Dynamics\DCS World OpenBeta",
            r"C:\Program Files (x86)\Eagle Dynamics\DCS World",
            r"D:\DCS World",
        )
    )
    for candidate in candidates:
        if any(
            (candidate / PILOT_INPUT_DIRECTORIES[variant] / "default.lua").is_file()
            for variant in ("ab", "bu")
        ):
            return candidate
    return None


def _normalize_key_name(key_name: str) -> str:
    normalized = key_name.strip().lower().replace(" ", "")
    aliases = {
        "esc": "escape",
        "return": "enter",
        "lcontrol": "lctrl",
        "rcontrol": "rctrl",
        "control": "ctrl",
        "lmenu": "lalt",
        "rmenu": "ralt",
    }
    return aliases.get(normalized, normalized)


def _format_combo(key_name: str, reformers: list[str]) -> str:
    normalized_key = _normalize_key_name(key_name)
    normalized_modifiers = [_normalize_key_name(modifier) for modifier in reformers]
    return "+".join((*normalized_modifiers, normalized_key))


def _extract_table(text: str, opening_brace: int) -> str | None:
    depth = 0
    quote = None
    escaped = False
    comment = False
    for index in range(opening_brace, len(text)):
        character = text[index]
        if comment:
            if character == "\n":
                comment = False
            continue
        if quote is not None:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = None
            continue
        if character in {"'", '"'}:
            quote = character
        elif character == "-" and text[index:index + 2] == "--":
            comment = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return text[opening_brace:index + 1]
    return None


def _parse_combos(combo_table: str) -> list[str]:
    key_matches = list(
        re.finditer(
            r"(?:\[\s*['\"]key['\"]\s*\]|\bkey)\s*=\s*(['\"])(.*?)\1",
            combo_table,
            re.IGNORECASE,
        )
    )
    combos = []
    for index, match in enumerate(key_matches):
        next_key_start = (
            key_matches[index + 1].start()
            if index + 1 < len(key_matches)
            else len(combo_table)
        )
        combo_tail = combo_table[match.end():next_key_start]
        reformers_match = re.search(
            r"(?:\[\s*['\"]reformers['\"]\s*\]|\breformers)\s*=\s*\{([^}]*)\}",
            combo_tail,
            re.IGNORECASE,
        )
        reformers = (
            re.findall(r"(['\"])(.*?)\1", reformers_match.group(1))
            if reformers_match
            else []
        )
        combos.append(_format_combo(match.group(2), [value for _, value in reformers]))
    return combos


def _parse_default_bindings(default_path: Path) -> dict[str, str]:
    content = default_path.read_text(encoding="utf-8", errors="ignore")
    bindings = {}
    entry_pattern = re.compile(
        r"\{(?=[^\n]*\bname\s*=\s*_\(['\"]([^'\"]+)['\"]\))"
        r"(?=[^\n]*\bcategory\s*=\s*_\(['\"]Jester AI['\"]\))"
        r"[^\n]*",
        re.IGNORECASE,
    )
    for line_match in entry_pattern.finditer(content):
        line = line_match.group(0)
        name_match = re.search(r"\bname\s*=\s*_\(['\"]([^'\"]+)['\"]\)", line)
        if name_match is None:
            continue
        binding_name = name_match.group(1)
        binding_key = BINDING_NAMES.get(binding_name)
        if binding_key is None:
            continue
        combos_start = re.search(r"\bcombos\s*=\s*", line)
        if combos_start is None:
            continue
        opening_brace = line.find("{", combos_start.end())
        combo_table = _extract_table(line, opening_brace)
        if combo_table is None:
            continue
        combos = _parse_combos(combo_table)
        if combos:
            bindings[binding_key] = combos[0]
    return bindings


def _parse_default_pilot_commands(
    default_path: Path,
    jester_only: bool = False,
) -> tuple[dict[str, tuple[tuple[str, ...], list[str]]], set[str]]:
    content = default_path.read_text(encoding="utf-8", errors="ignore")
    bindings = {}
    ambiguous_names = set()
    entry_pattern = re.compile(
        r"^\s*\{(?=[^\n]*\bname\s*=\s*_\(['\"]([^'\"]+)['\"]\))[^\n]*",
        re.MULTILINE,
    )
    for line_match in entry_pattern.finditer(content):
        line = line_match.group(0)
        name_match = re.search(r"\bname\s*=\s*_\(['\"]([^'\"]+)['\"]\)", line)
        category_match = re.search(r"\bcategory\s*=\s*", line)
        if name_match is None:
            continue
        action_name = name_match.group(1).strip()
        categories = ()
        if category_match:
            category_value = line[category_match.end():].lstrip()
            if category_value.startswith("{"):
                category_value = _extract_table(category_value, 0) or ""
                categories = tuple(
                    match.group(2)
                    for match in re.finditer(
                        r"_\(\s*(['\"])(.*?)\1\s*\)", category_value
                    )
                )
            else:
                match = re.match(r"_\(\s*(['\"])(.*?)\1\s*\)", category_value)
                if match:
                    categories = (match.group(2),)
        is_jester = any(
            category.strip().casefold() == "jester ai" for category in categories
        )
        if (
            not action_name
            or any("axis" in category.lower() for category in categories)
            or is_jester != jester_only
            or re.search(r"\baxis\b", action_name, re.IGNORECASE)
        ):
            continue
        if jester_only and (
            action_name in BINDING_NAMES
            or action_name.casefold().startswith(
                ("jester menu ", "jester context action")
            )
        ):
            continue

        combos_start = re.search(r"\bcombos\s*=\s*", line)
        combos = []
        if combos_start is not None:
            opening_brace = line.find("{", combos_start.end())
            combo_table = _extract_table(line, opening_brace)
            if combo_table is not None:
                combos = _parse_combos(combo_table)
        if action_name in bindings:
            ambiguous_names.add(action_name)
        else:
            bindings[action_name] = (categories, combos)

    for action_name in ambiguous_names:
        bindings.pop(action_name, None)
    return bindings, ambiguous_names


def _parse_diff_bindings(
    diff_path: Path,
    binding_names: dict[str, str] | None = BINDING_NAMES,
) -> dict[str, dict[str, list[str]]]:
    content = diff_path.read_text(encoding="utf-8", errors="ignore")
    entry_starts = list(
        re.finditer(r"^\s*\[\"([^\"]+)\"\]\s*=\s*\{", content, re.MULTILINE)
    )
    result = {}
    for entry_match in entry_starts:
        if entry_match.group(1) == "keyDiffs":
            continue
        table_start = content.find("{", entry_match.start(), entry_match.end())
        entry_text = _extract_table(content, table_start)
        if entry_text is None:
            continue
        name_match = re.search(r"\[\"name\"\]\s*=\s*\"([^\"]+)\"", entry_text)
        if name_match is None or (
            binding_names is not None
            and name_match.group(1) not in binding_names
        ):
            continue

        binding_changes = {"added": [], "removed": []}
        for change_name in binding_changes:
            change_match = re.search(
                rf"\[\"{change_name}\"\]\s*=\s*\{{",
                entry_text,
            )
            if change_match is None:
                continue
            change_start = entry_text.find("{", change_match.start(), change_match.end())
            change_table = _extract_table(entry_text, change_start)
            if change_table is not None:
                binding_changes[change_name] = _parse_combos(change_table)
        result[name_match.group(1)] = binding_changes
    return result


def _apply_pilot_binding_diff(
    bindings: dict[str, tuple[tuple[str, ...], list[str]]],
    changes: dict[str, dict[str, list[str]]],
    ambiguous_names: set[str],
) -> None:
    for action_name, change in changes.items():
        if action_name not in bindings or action_name in ambiguous_names:
            continue
        remaining = [
            combo
            for combo in bindings[action_name][1]
            if combo not in change["removed"]
        ]
        if change["added"]:
            bindings[action_name] = (
                bindings[action_name][0],
                [change["added"][0]],
            )
        else:
            bindings[action_name] = (bindings[action_name][0], remaining)


def _load_pilot_command_defaults(
    install_dir: Path,
    variant: str,
    jester_only: bool = False,
) -> tuple[dict[str, tuple[tuple[str, ...], list[str]]], set[str]]:
    bindings = {}
    ambiguous_names = set()

    default_paths = [
        install_dir / "Config" / "Input" / "Aircrafts" / "common_keyboard_binding.lua",
        install_dir / PILOT_INPUT_DIRECTORIES["shared"] / "default.lua",
        install_dir / PILOT_INPUT_DIRECTORIES["ab"] / "default.lua",
    ]
    if variant == "bu":
        default_paths.append(
            install_dir / PILOT_INPUT_DIRECTORIES["bu"] / "default.lua"
        )

    for default_path in default_paths:
        if not default_path.is_file():
            continue
        parsed_bindings, parsed_ambiguous_names = _parse_default_pilot_commands(
            default_path, jester_only=jester_only
        )
        bindings.update(parsed_bindings)
        ambiguous_names.update(parsed_ambiguous_names)
        for action_name in ambiguous_names:
            bindings.pop(action_name, None)

    return bindings, ambiguous_names


def _load_dcs_input_translations(install_dir: Path) -> gettext.NullTranslations:
    catalog = install_dir / "l10n" / "en" / "LC_MESSAGES" / "input.mo"
    try:
        with catalog.open("rb") as file:
            return gettext.GNUTranslations(file)
    except (OSError, EOFError, UnicodeError) as error:
        print(
            f"[DCS PARSER] Could not load DCS English input translations "
            f"from {catalog}: {error}. Using untranslated names."
        )
        return gettext.NullTranslations()


def translate_pilot_categories(categories: list[str]) -> list[str]:
    install_dir = _find_dcs_install_dir()
    if install_dir is None:
        return categories
    translate = _load_dcs_input_translations(install_dir).gettext
    return [translate(category) for category in categories]


def _apply_binding_diff(
    defaults: dict[str, str],
    changes: dict[str, dict[str, list[str]]],
) -> dict[str, str]:
    bindings = defaults.copy()
    for binding_name, binding_key in BINDING_NAMES.items():
        change = changes.get(binding_name)
        if change is None:
            continue
        current = [bindings[binding_key]] if binding_key in bindings else []
        removed = change["removed"]
        current = [combo for combo in current if combo not in removed]
        added = change["added"]
        if added:
            bindings[binding_key] = added[0]
            continue
        if current:
            bindings[binding_key] = current[0]
        else:
            bindings.pop(binding_key, None)
    return bindings


def load_f14_keybindings(aircraft_model: str | None) -> dict[str, str | None]:
    profile = resolve_f14_profile(aircraft_model)
    if profile is None:
        print(
            "[DCS PARSER] No supported F-14 aircraft model is identified; "
            "keyboard actions remain disabled."
        )
        return {}

    variant, saved_profile_name = profile
    bindings = DEFAULT_BINDINGS.copy()
    install_dir = _find_dcs_install_dir()
    if install_dir is None:
        print(
            f"[DCS PARSER] F-14 {variant.upper()} Pilot keyboard defaults not "
            "found. Using standard Jester AI keyboard defaults."
        )
    else:
        base_default = (
            install_dir / PILOT_INPUT_DIRECTORIES["ab"] / "default.lua"
        )
        parsed_defaults = _parse_default_bindings(base_default)
        if variant == "bu":
            variant_default = (
                install_dir / PILOT_INPUT_DIRECTORIES["bu"] / "default.lua"
            )
            if variant_default.is_file():
                parsed_defaults.update(_parse_default_bindings(variant_default))
        missing_names = (
            set(BINDING_NAMES.values())
            - OPTIONAL_BINDING_KEYS
            - parsed_defaults.keys()
        )
        if missing_names:
            print(
                "[DCS PARSER] Some Jester AI default keyboard bindings were not "
                f"found; using standard defaults for {sorted(missing_names)}."
            )
        bindings.update(parsed_defaults)

    saved_games_dir = find_dcs_saved_games()
    if saved_games_dir is None:
        print("[DCS PARSER] DCS Saved Games directory not found; using default bindings.")
        return bindings

    input_dir = saved_games_dir / "Config" / "Input"
    shared_diff = (
        input_dir / SHARED_SAVED_PROFILE / "keyboard" / "Keyboard.diff.lua"
    )
    variant_diff = (
        input_dir / saved_profile_name / "keyboard" / "Keyboard.diff.lua"
    )
    diff_paths = [shared_diff]
    if variant_diff != shared_diff:
        diff_paths.append(variant_diff)

    applied_paths = []
    for diff_path in diff_paths:
        if not diff_path.is_file():
            continue
        bindings = _apply_binding_diff(bindings, _parse_diff_bindings(diff_path))
        applied_paths.append(diff_path)
    if applied_paths:
        print(
            f"[DCS PARSER] Applied {variant.upper()} Pilot keyboard overrides "
            f"for {aircraft_model}: {', '.join(str(path) for path in applied_paths)}."
        )
    return bindings


def load_f14_pilot_commands(
    aircraft_model: str | None,
) -> dict[str, DiscreteCommand] | None:
    return _load_f14_discrete_commands(aircraft_model, jester_only=False)


def load_f14_jester_shortcuts(
    aircraft_model: str | None,
) -> dict[str, DiscreteCommand] | None:
    return _load_f14_discrete_commands(aircraft_model, jester_only=True)


def _load_f14_discrete_commands(
    aircraft_model: str | None,
    jester_only: bool,
) -> dict[str, DiscreteCommand] | None:
    profile = resolve_f14_profile(aircraft_model)
    if profile is None:
        return None

    variant, saved_profile_name = profile
    install_dir = _find_dcs_install_dir()
    if install_dir is None:
        print(
            "[DCS PARSER] DCS install was not found; "
            f"{'Jester shortcuts' if jester_only else 'full pilot keyboard commands'} "
            "are unavailable."
        )
        return None

    bindings, ambiguous_names = _load_pilot_command_defaults(
        install_dir,
        variant,
        jester_only=jester_only,
    )
    if not bindings:
        print(
            "[DCS PARSER] F-14 "
            f"{'Jester shortcut' if jester_only else 'Pilot keyboard'} "
            "defaults were not found."
        )
        return None
    translate = _load_dcs_input_translations(install_dir).gettext
    translated_names = {}
    for action_name in bindings:
        translated_names.setdefault(translate(action_name), []).append(action_name)

    saved_games_dir = find_dcs_saved_games()
    if saved_games_dir is not None:
        input_dir = saved_games_dir / "Config" / "Input"
        diff_paths = [
            input_dir / SHARED_SAVED_PROFILE / "keyboard" / "Keyboard.diff.lua"
        ]
        variant_diff = (
            input_dir
            / saved_profile_name
            / "keyboard"
            / "Keyboard.diff.lua"
        )
        if variant_diff != diff_paths[0]:
            diff_paths.append(variant_diff)

        for diff_path in diff_paths:
            if diff_path.is_file():
                changes = {}
                for name, change in _parse_diff_bindings(
                    diff_path, binding_names=None
                ).items():
                    matches = set(translated_names.get(name, []))
                    if name in bindings:
                        matches.add(name)
                    if len(matches) == 1:
                        changes[next(iter(matches))] = change
                    elif len(matches) > 1:
                        print(
                            f"[DCS PARSER] Ambiguous pilot binding name "
                            f"{name!r} in {diff_path}; suppressing affected keys."
                        )
                        ambiguous_names.update(matches)
                        for match in matches:
                            bindings[match] = (bindings[match][0], [])
                _apply_pilot_binding_diff(
                    bindings,
                    changes,
                    ambiguous_names,
                )

    for translated_name, matches in translated_names.items():
        conflicting_names = set(matches)
        if translated_name in bindings:
            conflicting_names.add(translated_name)
        if len(conflicting_names) > 1:
            print(
                f"[DCS PARSER] Ambiguous translated pilot action "
                f"{translated_name!r}; suppressing affected keys."
            )
            for name in conflicting_names:
                bindings[name] = (bindings[name][0], [])

    result: dict[str, DiscreteCommand] = {}
    for action_name, (categories, keys) in bindings.items():
        translated_categories = [translate(category) for category in categories]
        command: DiscreteCommand = {
            "category": translated_categories[0] if translated_categories else "",
            "categories": translated_categories,
            "key": keys[0] if keys else None,
        }
        result[action_name] = command
        translated_name = translate(action_name)
        if (
            translated_name != action_name
            and translated_name not in bindings
            and len(translated_names[translated_name]) == 1
        ):
            result[translated_name] = command
    return result


def load_f14_pilot_command_categories() -> list[str] | None:
    install_dir = _find_dcs_install_dir()
    if install_dir is None:
        return None

    bindings, _ambiguous_names = _load_pilot_command_defaults(
        install_dir,
        "bu",
    )
    if not bindings:
        return None
    translate = _load_dcs_input_translations(install_dir).gettext

    return sorted(
        {
            translate(category)
            for categories, _keys in bindings.values()
            for category in categories
            if category
        },
        key=str.casefold,
    )
