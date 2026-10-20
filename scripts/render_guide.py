"""Validate the offline educational guide and export a static PDF.

Run with an isolated environment containing playwright and pymupdf; Edge must
be installed. These document tools are not research runtime dependencies.
"""
from pathlib import Path
import json
import math
from urllib.parse import unquote
from playwright.sync_api import sync_playwright
import pymupdf

root = Path(__file__).resolve().parents[1]
docs = root / "docs"
html = docs / "attack-and-project-guide.html"
artifacts = root / "artifacts" / "guide_validation"
artifacts.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(html.as_uri(), wait_until="load")
    assert page.locator("#afterValue").inner_text() == "83.39%"
    page.locator("#mismatch").click()
    assert page.locator("#greenTotal").inner_text() == "75"
    assert page.locator("#zValue").inner_text() == "5.00"
    assert page.locator("#residualValue").inner_text() == "30.56"
    page.locator("#matched").click()
    assert page.locator("#residualValue").inner_text() == "0.00"
    page.locator("#tokenMillions").fill("1")
    assert page.locator("#genHours").inner_text() == "8.0 h"
    page.locator("#genRate").fill("0")
    assert page.locator("#genHours").inner_text() == "Enter positive values"
    page.locator("#genRate").fill("34.9")
    page.locator("#tokenMillions").fill("10")
    assert page.locator("#totalHours").inner_text() == "156.5 h"
    links = page.locator("a").evaluate_all("nodes => nodes.map(n => n.getAttribute('href'))")
    for link in links:
        if link.startswith("#"):
            assert page.locator(link).count() == 1, link
        elif not link.startswith("https://"):
            assert (docs / unquote(link)).exists(), link
    page.evaluate("window.scrollTo(0,0)")
    page.screenshot(path=str(artifacts / "desktop.png"))
    page.pdf(path=str(docs / "attack-and-project-guide.pdf"), prefer_css_page_size=True,
             print_background=True, display_header_footer=False)
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "Mobile overflow"
    page.screenshot(path=str(artifacts / "mobile.png"))
    assert not errors, errors
    browser.close()

pdf = pymupdf.open(docs / "attack-and-project-guide.pdf")
text = "\n".join(page.get_text() for page in pdf)
for phrase in ["Your GPU can run", "DITTO, stage by stage", "What we actually want", "Sources and reproducible"]:
    assert phrase in text, phrase
pdf[0].get_pixmap(matrix=pymupdf.Matrix(1.2, 1.2)).save(artifacts / "pdf-first-page.png")
report = {"pages": len(pdf), "javascript_errors": errors, "checks": ["probability toy", "residual presets", "budget calculator", "invalid input", "local links", "mobile overflow", "PDF text"], "pdf_bytes": (docs / "attack-and-project-guide.pdf").stat().st_size}
(artifacts / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
