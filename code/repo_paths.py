"""Keep experiment scripts importable by their original module names."""
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parent
PROTOCOLS = CODE.parent / 'docs' / 'protocols'
SERIES = ('benchmarks', 'e44', 'e45', 'e46', 'e48', 'e49', 'e50', 'e51', 'e52', 'e55', 'l45', 'l5', 'large_pursuit_exp', 'search_rl', 'v3')


def source_file(name):
    """Resolve an old code-relative source list without changing its snapshot keys."""
    path = Path(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Expected a code-relative source name: {name}')
    if path.parent == Path('.') and path.suffix == '.md':
        return PROTOCOLS / path
    source = CODE / path
    if path.parent != Path('.') or source.is_file() or path.suffix != '.py':
        return source
    matches = [CODE / folder / path for folder in SERIES if (CODE / folder / path).is_file()]
    if len(matches) > 1:
        raise ValueError(f'Ambiguous source name {name}: {matches}')
    return matches[0] if matches else source


def snapshot_name(path):
    """Keep protocols at the snapshot root and source subdirectories intact."""
    path = Path(path)
    if path.parent == PROTOCOLS:
        return Path(path.name)
    return path.relative_to(CODE)


def history_banks(current, output):
    """Find sibling bank directories before and after the E/L grouping."""
    output = Path(output).resolve()
    seen = set()
    for parent in (current, current / 'L系列实验输出', current / 'E系列实验输出'):
        for bank in parent.glob('*/bank'):
            actual = bank.resolve()
            if actual.parent == output or actual in seen or not bank.is_dir():
                continue
            seen.add(actual)
            yield bank


def install():
    entries = [CODE]
    for name in SERIES:
        folder = CODE / name
        if folder.is_dir():
            entries.append(folder)
    for folder in entries:
        text = str(folder)
        if text not in sys.path:
            sys.path.insert(1, text)

install()
