"""Build the Bengali guide: join the HTML parts in src/ and print them to PDF with Chrome.

Chrome is used because it shapes Bengali conjuncts correctly with the system font (Kohinoor Bangla).
Code inside <pre class="code"> is written raw in the parts and HTML-escaped here.

Run from the project root:  .venv/bin/python docs/guide_bn/build.py
"""
import html
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
HTML_OUT = HERE / "guide_bn.html"
PDF_OUT = HERE.parent / "Nodi_RAG_Guide_BN.pdf"

CODE = re.compile(r'(<pre class="code">)(.*?)(</pre>)', re.DOTALL)


def build_html() -> str:
    parts = sorted((HERE / "src").glob("*.html"))
    body = "\n".join(part.read_text(encoding="utf-8") for part in parts)
    return CODE.sub(lambda m: m.group(1) + html.escape(m.group(2).strip("\n")) + m.group(3), body)


def main() -> None:
    HTML_OUT.write_text(build_html(), encoding="utf-8")
    with tempfile.TemporaryDirectory() as profile:  # a separate profile, so a running Chrome is not disturbed
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={profile}", f"--print-to-pdf={PDF_OUT}", HTML_OUT.as_uri()],
                       check=True, capture_output=True)
    print(f"Wrote {PDF_OUT}")


if __name__ == "__main__":
    main()
