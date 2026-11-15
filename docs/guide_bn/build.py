"""Build a Bengali guide: join the HTML parts in a src/ folder and print them to PDF with Chrome.

Chrome is used because it shapes Bengali conjuncts correctly with the system font (Kohinoor Bangla).
Code inside <pre class="code"> is written raw in the parts and HTML-escaped here.

Run from the project root:
    .venv/bin/python docs/guide_bn/build.py                       # the full guide
    .venv/bin/python docs/guide_bn/build.py --src docs/quick_bn/src --out docs/Nodi_RAG_Quick_Summary_BN.pdf
"""
import argparse
import html
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CODE = re.compile(r'(<pre class="code">)(.*?)(</pre>)', re.DOTALL)


def build_html(src: Path) -> str:
    body = "\n".join(part.read_text(encoding="utf-8") for part in sorted(src.glob("*.html")))
    return CODE.sub(lambda m: m.group(1) + html.escape(m.group(2).strip("\n")) + m.group(3), body)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=HERE / "src", help="folder of numbered HTML parts")
    parser.add_argument("--out", type=Path, default=HERE.parent / "Nodi_RAG_Guide_BN.pdf")
    args = parser.parse_args()

    html_out = args.src.resolve().parent / "build.html"  # generated; ignored by git
    html_out.write_text(build_html(args.src), encoding="utf-8")
    with tempfile.TemporaryDirectory() as profile:  # a separate profile, so a running Chrome is not disturbed
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={profile}", f"--print-to-pdf={args.out.resolve()}", html_out.as_uri()],
                       check=True, capture_output=True)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
