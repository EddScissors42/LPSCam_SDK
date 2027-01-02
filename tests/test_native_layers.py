"""
Which folder of native/ may include which. A file that lands in the wrong place shows up here instead of months later.

    include       the public header and the shared-memory layout: needs nothing
    common        pipes, USB, clocks
    skalitz_cpp   the engine of one body
    tracking      AI and tracking of several bodies, conversion to Kinect v2 joints
    service, monitor, pscam_dll, tools    the programs: they use the folders above, never each other
"""
import re
import unittest
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[1] / "native"
LIBRARIES = {"include", "common", "skalitz_cpp", "tracking"}
ALLOWED = {
    "include": set(),
    "common": {"include"},
    "skalitz_cpp": {"include"},
    "tracking": {"include", "common", "skalitz_cpp"},
    "service": LIBRARIES,
    "monitor": LIBRARIES,
    "pscam_dll": LIBRARIES,
    "tools": LIBRARIES,
    "parity": LIBRARIES,  # the test program: skalitz_cpp/parity_cli.cpp and skalitz_cpp/parity/
}
SEARCHED = ("include", "common", "skalitz_cpp", "third_party/onnxruntime")  # the -I folders of the builds


def folder_of(path: Path) -> str:
    parts = path.relative_to(NATIVE).parts
    return "parity" if parts[1].startswith("parity") else parts[0]


class TestNativeLayers(unittest.TestCase):
    def test_includes_only_go_down(self):
        sources = [p for p in NATIVE.rglob("*") if p.suffix in (".h", ".hpp", ".cpp") and "third_party" not in p.parts]
        self.assertGreater(len(sources), 40)
        problems = []
        for source in sources:
            here = folder_of(source)
            self.assertIn(here, ALLOWED, f"{source.name}: new folder in native/, say here what it may include")
            for name in re.findall(r'^\s*#\s*include\s+"([^"]+)"', source.read_text(encoding="utf-8"), re.MULTILINE):
                found = next((p for p in (source.parent / name, *(NATIVE / d / name for d in SEARCHED)) if p.is_file()), None)
                if found is None:
                    problems.append(f"{source.relative_to(NATIVE)}: {name} does not exist")
                    continue
                there = folder_of(found.resolve())
                if there not in ALLOWED[here] | {here, "third_party"}:
                    problems.append(f"{source.relative_to(NATIVE)} ({here}) includes {name} ({there})")
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
