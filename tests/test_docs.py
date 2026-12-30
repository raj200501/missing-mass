"""Every Markdown file must render on GitHub and point at things that exist.

The checks read files only; none of them opens a network connection.  What the
README says about commands and numbers is checked in test_readme.py.
"""

from __future__ import annotations

import glob
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# Documents are found by pattern, so a new one is covered without a change here.
PATTERNS = ("*.md", "docs/**/*.md", "bench/**/*.md", "examples/**/*.md")

# A word of inline code is taken to be a path of this repository when it starts with
# one of these directories or is one of these top-level files.  Anything else (a file
# of the reader such as monday.jsonl, an output name, an option value) is not checked.
PATH_PREFIXES = ("docs/", "tools/", "bench/", "examples/", "src/", "tests/", ".github/")
TOP_LEVEL_FILES = frozenset(
    {"pyproject.toml", "LICENSE", "README.md", "CONTRIBUTING.md", "CHANGELOG.md", ".gitignore"}
)
# Written by `missing-mass bench public --download` and ignored by git, so it is
# absent from a fresh clone.
CREATED_BY_A_COMMAND = frozenset({"bench/public/data"})

PLACEHOLDER = re.compile(
    r"\b(?:TODO|TBD|FIXME|XXX|lorem ipsum|coming soon|to be written)\b", re.IGNORECASE
)
FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
INLINE_LINK = re.compile(r"!?\[(?:[^\]\\]|\\.)*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
REFERENCE = re.compile(r"^ {0,3}\[[^\]]+\]:\s*<?([^\s>]+)>?")
LINK_WITH_TEXT = re.compile(r"!?\[((?:[^\]\\]|\\.)*)\]\([^)]*\)")
CODE_SPAN = re.compile(r"(`+)(.+?)\1")
SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")
SEPARATOR_CELL = re.compile(r":?-+:?")
UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")


def markdown_files(root: Path = ROOT) -> list[Path]:
    found: set[Path] = set()
    for pattern in PATTERNS:
        found.update(path for path in root.glob(pattern) if path.is_file())
    ignored = tuple(f"{name}/" for name in CREATED_BY_A_COMMAND)
    return sorted(p for p in found if not p.relative_to(root).as_posix().startswith(ignored))


def split_fences(text: str) -> tuple[list[tuple[int, str]], int | None]:
    """Return the numbered lines outside fenced code and the line of an unclosed fence."""
    prose: list[tuple[int, str]] = []
    opener: tuple[str, int, int] | None = None  # fence character, its length, line number
    for number, line in enumerate(text.splitlines(), start=1):
        match = FENCE.match(line)
        if opener is None:
            if match:
                opener = (match[1][0], len(match[1]), number)
            else:
                prose.append((number, line))
        elif (
            match
            and match[1][0] == opener[0]
            and len(match[1]) >= opener[1]
            and not match[2].strip()
        ):
            opener = None
    return prose, (opener[2] if opener else None)


def github_anchor(heading: str) -> str:
    """The fragment GitHub gives a heading, before repeated headings are numbered."""
    text = LINK_WITH_TEXT.sub(r"\1", heading)  # a link in a heading keeps its text
    text = re.sub(r"[`*]", "", text).strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)  # letters, digits, underscore, hyphen, space
    return text.replace(" ", "-")


def anchors(text: str) -> set[str]:
    """Every fragment that a link into this document may use."""
    seen: dict[str, int] = {}
    result: set[str] = set()
    for _, line in split_fences(text)[0]:
        match = HEADING.match(line)
        if match:
            base = github_anchor(match[1])
            count = seen.get(base, 0)
            seen[base] = count + 1
            result.add(base if count == 0 else f"{base}-{count}")
    return result


def code_spans(line: str) -> list[tuple[int, int, str]]:
    return [(match.start(), match.end(), match[2]) for match in CODE_SPAN.finditer(line)]


def link_targets(text: str) -> list[tuple[int, str]]:
    """Numbered targets of the links and images that are not inside code."""
    targets: list[tuple[int, str]] = []
    for number, line in split_fences(text)[0]:
        spans = code_spans(line)
        for match in INLINE_LINK.finditer(line):
            if not any(start <= match.start() < end for start, end, _ in spans):
                targets.append((number, match[1]))
        reference = REFERENCE.match(line)
        if reference:
            targets.append((number, reference[1]))
    return targets


def path_tokens(text: str) -> list[tuple[int, str]]:
    """Numbered words of inline code that name a path of this repository."""
    tokens: list[tuple[int, str]] = []
    for number, line in split_fences(text)[0]:
        for _, _, code in code_spans(line):
            for word in code.split():
                # tests/test_x.py::test_name and src/x.py:12 name the file before the colon.
                candidate = re.sub(r"(?:::.*|:\d+)$", "", word.strip("\"'(),;"))
                if candidate.startswith(PATH_PREFIXES) or candidate in TOP_LEVEL_FILES:
                    tokens.append((number, candidate))
    return tokens


def split_cells(row: str) -> list[str]:
    """Cells of a table row under GitHub's rule: every pipe that is not escaped ends
    a cell, inside backticks as well, so a pipe in inline code must be written `\\|`."""
    body = row.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    return [cell.strip() for cell in UNESCAPED_PIPE.split(body)]


def tables(text: str) -> list[list[tuple[int, str]]]:
    """Runs of consecutive lines that start with a pipe, outside fenced code.

    Every table of this repository is written with a leading pipe, so a line that
    starts with one is a table row or a mistake.
    """
    found: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    for number, line in split_fences(text)[0]:
        is_row = line.lstrip().startswith("|")
        if current and (not is_row or number != current[-1][0] + 1):
            found.append(current)
            current = []
        if is_row:
            current.append((number, line))
    if current:
        found.append(current)
    return found


def _label(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def broken_links(path: Path, root: Path = ROOT) -> list[str]:
    problems: list[str] = []
    for number, target in link_targets(path.read_text(encoding="utf-8")):
        if SCHEME.match(target):
            continue  # http, https and mailto are outside what a test without a network can see
        where = f"{_label(path, root)}:{number}"
        file_part, _, fragment = target.partition("#")
        destination = (path.parent / file_part) if file_part else path
        if not destination.exists():
            problems.append(f"{where}: {target} does not exist")
        elif not destination.resolve().is_relative_to(root.resolve()):
            problems.append(f"{where}: {target} points outside the repository")
        elif (
            fragment
            and destination.suffix == ".md"
            and fragment not in anchors(destination.read_text(encoding="utf-8"))
        ):
            problems.append(f"{where}: {target} names no heading of {destination.name}")
    return problems


def missing_paths(path: Path, root: Path = ROOT) -> list[str]:
    problems: list[str] = []
    for number, token in path_tokens(path.read_text(encoding="utf-8")):
        if token.rstrip("/") in CREATED_BY_A_COMMAND or "<" in token:
            continue  # a download directory, or a template such as bench/<suite>/RESULTS.md
        if not glob.glob(token, root_dir=root):
            problems.append(f"{_label(path, root)}:{number}: `{token}` matches no file")
    return problems


def table_problems(path: Path, root: Path = ROOT) -> list[str]:
    problems: list[str] = []
    for rows in tables(path.read_text(encoding="utf-8")):
        number, header = rows[0]
        width = len(split_cells(header))
        separator = split_cells(rows[1][1]) if len(rows) > 1 else []
        if not separator or not all(SEPARATOR_CELL.fullmatch(cell) for cell in separator):
            problems.append(f"{_label(path, root)}:{number}: no separator row of dashes")
            continue
        for row_number, row in rows[1:]:
            cells = len(split_cells(row))
            if cells != width:
                problems.append(
                    f"{_label(path, root)}:{row_number}: {cells} cells, the header has {width}"
                )
    return problems


def wide_code_lines(path: Path, root: Path = ROOT, width: int = 88) -> list[str]:
    """Lines of fenced code that are longer than a repository page shows."""
    text = path.read_text(encoding="utf-8")
    outside = {number for number, _ in split_fences(text)[0]}
    return [
        f"{_label(path, root)}:{number}: {len(line)} characters, the page shows {width}"
        for number, line in enumerate(text.splitlines(), start=1)
        if number not in outside and len(line) > width
    ]


def placeholders(path: Path, root: Path = ROOT) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [
        f"{_label(path, root)}:{number}: {match[0]}"
        for number, line in enumerate(lines, start=1)
        for match in PLACEHOLDER.finditer(line)
    ]


# The helpers.


@pytest.mark.parametrize(
    ("heading", "anchor"),
    [
        ("Quick start", "quick-start"),
        ("What it does, and what it does not", "what-it-does-and-what-it-does-not"),
        ("`estimate` and `forecast`", "estimate-and-forecast"),
        ("9. Stopping study (alpha spending)", "9-stopping-study-alpha-spending"),
        ("A lower bound - snake_case", "a-lower-bound---snake_case"),
        ("[0.1.0] - 2026-12-30", "010---2026-12-30"),
        ("See [the design](docs/DESIGN.md)", "see-the-design"),
        ("**Bold** words", "bold-words"),
    ],
)
def test_github_anchor(heading: str, anchor: str) -> None:
    assert github_anchor(heading) == anchor


def test_repeated_headings_are_numbered_and_code_is_not_a_heading() -> None:
    text = "# Title\n## Added\n## Added\n```\n# a comment in code\n```\n### Added ##\n"
    assert anchors(text) == {"title", "added", "added-1", "added-2"}


@pytest.mark.parametrize(
    ("row", "cells"),
    [
        ("| a | b |", ["a", "b"]),
        ("a | b", ["a", "b"]),
        ("|  | x |", ["", "x"]),
        ("| :--- | ---: |", [":---", "---:"]),
        (r"| a \| b | c |", [r"a \| b", "c"]),
        (r"| `x \| y` | c |", [r"`x \| y`", "c"]),
        ("| `x | y` | c |", ["`x", "y`", "c"]),
    ],
)
def test_split_cells(row: str, cells: list[str]) -> None:
    assert split_cells(row) == cells


def test_split_fences() -> None:
    balanced = "a\n```bash\nb\n```\nc\n~~~\n```\n~~~\nd\n````\n```\n`````\ne\n"
    assert split_fences(balanced) == ([(1, "a"), (5, "c"), (9, "d"), (13, "e")], None)
    assert split_fences("a\n```\nb\n```\n\n```python\nc\n")[1] == 6


def test_link_targets_skip_code() -> None:
    text = (
        'See [`a`](docs/a.md#top) and ![plot](docs/figures/p.svg "title").\n'
        "Write `[text](not/a/link.md)` for a link.\n"
        "```\n[text](in/a/fence.md)\n```\n"
        "[ref]: docs/b.md\n"
    )
    assert link_targets(text) == [
        (1, "docs/a.md#top"),
        (1, "docs/figures/p.svg"),
        (6, "docs/b.md"),
    ]


def test_path_tokens_name_repository_paths_only() -> None:
    text = (
        "Run `python tools/sync_readme.py`, read `docs/THEORY.md` and `LICENSE`,\n"
        "see `tests/test_core.py::test_name`; `monday.jsonl`, `--out week.html` and\n"
        "`estimate` are not paths.\n"
        "```\ntools/not_checked.py\n```\n"
    )
    assert path_tokens(text) == [
        (1, "tools/sync_readme.py"),
        (1, "docs/THEORY.md"),
        (1, "LICENSE"),
        (2, "tests/test_core.py"),
    ]


def test_problems_are_reported_with_file_and_line(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "b.md").write_text("# Title\n\n## Second part\n", encoding="utf-8")
    page = tmp_path / "a.md"
    page.write_text(
        "[ok](docs/b.md#second-part) [gone](docs/c.md) [far](docs/b.md#third-part)\n"
        "[out](../elsewhere.md) [web](https://example.org/x) [here](#a-table)\n"
        "\n"
        "## A table\n"
        "\n"
        "| a | b |\n"
        "| --- | --- |\n"
        "| 1 | 2 | 3 |\n"
        "\n"
        "| no | separator |\n"
        "\n"
        "`docs/b.md` `docs/*.md` `docs/c.md` `tools/*.py` TODO: finish\n",
        encoding="utf-8",
    )
    (tmp_path.parent / "elsewhere.md").write_text("x\n", encoding="utf-8")
    assert broken_links(page, tmp_path) == [
        "a.md:1: docs/c.md does not exist",
        "a.md:1: docs/b.md#third-part names no heading of b.md",
        "a.md:2: ../elsewhere.md points outside the repository",
    ]
    assert table_problems(page, tmp_path) == [
        "a.md:8: 3 cells, the header has 2",
        "a.md:10: no separator row of dashes",
    ]
    assert missing_paths(page, tmp_path) == [
        "a.md:12: `docs/c.md` matches no file",
        "a.md:12: `tools/*.py` matches no file",
    ]
    assert placeholders(page, tmp_path) == ["a.md:12: TODO"]


# The documents.

FILES = markdown_files()
IDS = [path.relative_to(ROOT).as_posix() for path in FILES]


def test_the_documents_are_found() -> None:
    expected = {"README.md", "CHANGELOG.md", "CONTRIBUTING.md", "docs/DESIGN.md", "bench/README.md"}
    assert expected <= set(IDS)


@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_relative_links_resolve(path: Path) -> None:
    assert broken_links(path) == []


@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_code_blocks_fit_the_width_of_a_repository_page(path: Path) -> None:
    # A repository page cuts a line of code off after about 88 characters.
    assert not wide_code_lines(path)


@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_paths_in_inline_code_exist(path: Path) -> None:
    assert missing_paths(path) == []


@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_code_fences_are_closed(path: Path) -> None:
    unclosed = split_fences(path.read_text(encoding="utf-8"))[1]
    assert unclosed is None, f"{_label(path, ROOT)}:{unclosed}: this code fence is never closed"


@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_tables_have_one_width(path: Path) -> None:
    assert table_problems(path) == []


@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_no_placeholder_is_left(path: Path) -> None:
    assert placeholders(path) == []


@pytest.mark.parametrize("path", FILES, ids=IDS)
def test_documents_are_plain_ascii(path: Path) -> None:
    # No emojis and no typographic symbols, in any document.
    lines = path.read_text(encoding="utf-8").splitlines()
    odd = [number for number, line in enumerate(lines, start=1) if not line.isascii()]
    assert not odd, f"{path.relative_to(ROOT).as_posix()}: lines {odd}"


PAPER = ROOT / "docs" / "PAPER.md"
NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?%?")
# The name under which the report lists an estimator, and its name in the README.
ESTIMATORS = {
    "naive": ("naive",),
    "chapman": ("chapman",),
    "chao2": ("chao2",),
    "loglinear": ("loglinear",),
    "default": ("auto", "loglinear"),
}


def test_tables_of_the_report_repeat_rows_of_the_readme() -> None:
    # The README's tables are generated from the committed results and checked
    # against them.  A row of the report that is no longer among them holds
    # numbers that the repository does not produce any more.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    generated = [split_cells(line) for line in readme.splitlines() if line.startswith("|")]
    checked = 0
    for table in tables(PAPER.read_text(encoding="utf-8")):
        for number, row in table[2:]:
            cells = split_cells(row)
            numbers = {cell for cell in cells if NUMBER.fullmatch(cell)}
            names = [ESTIMATORS[cell.split()[0]] for cell in cells if cell.split()[0] in ESTIMATORS]
            assert len(names) == 1, f"docs/PAPER.md:{number}"
            assert len(numbers) >= 3, f"docs/PAPER.md:{number}"
            assert any(
                numbers <= set(other) and any(name in other for name in names[0])
                for other in generated
            ), f"docs/PAPER.md:{number}: no row of the README holds {sorted(numbers)}"
            checked += 1
    assert checked == 10
