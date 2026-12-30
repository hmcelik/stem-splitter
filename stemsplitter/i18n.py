"""The window's languages. English is in the code, every other one is a file in languages/.

`python -m stemsplitter.i18n` lists what is missing in each of them."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

FOLDER = Path(__file__).resolve().parent / "languages"
NAME = "_name"          # the entry with a language's own name
RIGHT_TO_LEFT = {"ar", "fa", "he", "ur"}

language = "en"
_texts: dict[str, str] = {}


def tr(text: str, **values) -> str:
    """The text in the window's language, with the values put in. English when it isn't translated,
    and always in the command line, which doesn't choose a language."""
    text = _texts.get(text) or text
    return text.format(**values) if values else text


def N_(text: str) -> str:
    """Marks a text that is translated later, where it is shown."""
    return text


class UserError(RuntimeError):
    """An error for the user to read. In English for the log and the command line, see explain()."""

    def __init__(self, text: str, **values):
        super().__init__(text.format(**values) if values else text)
        self.text, self.values = text, values


def explain(error: BaseException) -> str:
    """The message of an error in the window's language."""
    return tr(error.text, **error.values) if isinstance(error, UserError) else str(error)


def read(code: str) -> dict[str, str]:
    return json.loads((FOLDER / f"{code}.json").read_text(encoding="utf-8"))


def available() -> dict[str, str]:
    """Code and own name of every language, by name."""
    names = {"en": "English", **{p.stem: read(p.stem)[NAME] for p in FOLDER.glob("*.json")}}
    return dict(sorted(names.items(), key=lambda x: x[1].casefold()))


def best(preferred: list[str], codes) -> str:
    """The first of the system's languages, such as "pt-BR" or "zh-Hant-TW", that the window has."""
    for wanted in preferred:
        parts = re.split("[-_]", wanted)
        if parts[0] == "zh":
            code = "zh_TW" if {"Hant", "TW", "HK", "MO"} & set(parts) and "Hans" not in parts else "zh_CN"
        else:
            code = "_".join((parts[0], parts[-1]))
        for c in (code, parts[0], *(c for c in sorted(codes) if c.split("_")[0] == parts[0] != "zh")):
            if c in codes:
                return c
    return "en"


def use(code: str):
    """Show the texts in this language from now on."""
    global language, _texts
    _texts = read(code) if code != "en" else {}
    language = code


# --------------------------------------------------------------------------------------
# For translators
# --------------------------------------------------------------------------------------

def texts() -> set[str]:
    """Every text in the code that can be translated."""
    found = set()
    for path in Path(__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args
                    and node.func.id in ("tr", "N_", "UserError") and isinstance(node.args[0], ast.Constant)):
                found.add(node.args[0].value)
    return found


def main():
    wanted = texts()
    for code in available():
        if code == "en":
            continue
        have = set(read(code)) - {NAME}
        print(f"{code}: {len(wanted & have)} of {len(wanted)} texts")
        for title, those in (("missing", wanted - have), ("not used any more", have - wanted)):
            for text in sorted(those):
                print(f"  {title}: {json.dumps(text, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
