"""Capture the documentation screenshots from a running Tantu server.

Usage (with the app already running on http://127.0.0.1:8000):
    pip install playwright            # one-off; uses the locally installed Chrome
    python scripts/capture_screenshots.py

Screenshots are written to docs/screenshots/. The script also runs a handful of
lightweight UI checks (card counts, overflow on mobile, upload path) and prints them.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageOps
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "screenshots"
CATALOG = ROOT / "data" / "catalog.csv"


def wait_idle(page) -> None:
    page.wait_for_function(
        """() => {
            const area = document.querySelector('#results-area');
            return area && area.getAttribute('aria-busy') === 'false'
                && area.querySelectorAll('.result-card').length === 5
                && Array.from(area.querySelectorAll('.result-card img'))
                    .every((img) => img.complete && img.naturalWidth > 0);
        }""",
        timeout=120_000,
    )
    page.wait_for_timeout(350)


def settle(page) -> None:
    page.evaluate("document.fonts && document.fonts.ready")
    page.wait_for_timeout(500)


def capture(page, name: str, *, full_page: bool = True) -> None:
    path = OUT_DIR / name
    page.screenshot(path=str(path), full_page=full_page)
    print(f"saved {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--upload-id", type=int, default=11767, help="Catalogue image used as an upload")
    args = parser.parse_args()

    import pandas as pd

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = pd.read_csv(CATALOG)
    upload_row = catalog.loc[catalog["id"] == args.upload_id]
    if upload_row.empty:
        upload_row = catalog.loc[catalog["article_type"] == "Dresses"].head(1)
    upload_id = int(upload_row.iloc[0]["id"])
    upload_image = ROOT / "data" / "images" / str(upload_row.iloc[0]["filename"])

    # The upload demo uses a mirrored, slightly cropped re-photograph of a catalogue item,
    # so it behaves like a new image instead of an exact archive duplicate.
    probe_dir = Path(tempfile.mkdtemp(prefix="tantu_probe_"))
    probe_path = probe_dir / "mirrored-probe.jpg"
    with Image.open(upload_image) as source:
        probe = ImageOps.mirror(source.convert("RGB"))
    width, height = probe.size
    probe = probe.crop((int(width * 0.04), int(height * 0.04), int(width * 0.96), int(height * 0.96)))
    probe.thumbnail((720, 720), Image.Resampling.LANCZOS)
    probe.save(probe_path, "JPEG", quality=88)

    report: dict = {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            device_scale_factor=1.5,
            locale="en-IN",
        )
        page = context.new_page()
        page.set_default_timeout(120_000)
        console_errors: list[str] = []
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: console_errors.append(str(err)))

        # 1. Empty state with sample grid.
        page.goto(args.base_url + "/", wait_until="networkidle")
        page.wait_for_selector(".sample-card")
        page.wait_for_function("""() => Array.from(document.querySelectorAll('.sample-card img'))
            .every((img) => img.complete && img.naturalWidth > 0)""")
        page.evaluate("window.scrollTo(0, 0)")
        settle(page)
        report["sample_cards"] = page.locator(".sample-card").count()
        report["health_badge"] = page.locator("#header-count").inner_text()
        report["defaults"] = page.evaluate(
            """async () => (await (await fetch('/api/health')).json()).defaults"""
        )
        capture(page, "01-search-empty.png")

        # 2. Apparel result (powder-blue saree sample).
        page.locator('[data-sample-id="52883"]').click()
        wait_idle(page)
        settle(page)
        report["apparel_cards"] = page.locator(".result-card").count()
        report["apparel_titles"] = page.locator(".result-title").all_inner_texts()
        report["apparel_intro"] = page.locator("#results-intro").inner_text()
        capture(page, "02-search-apparel.png")

        # 3. Accessory result (indigo handbag sample) with settings open.
        page.locator("#reset-btn").click()
        page.wait_for_selector('[data-sample-id="21544"]')
        settle(page)
        page.locator('[data-sample-id="21544"]').click()
        wait_idle(page)
        page.locator("#settings-details summary").click()
        settle(page)
        report["accessory_cards"] = page.locator(".result-card").count()
        report["accessory_titles"] = page.locator(".result-title").all_inner_texts()
        report["settings_summary"] = page.locator("#settings-summary").inner_text()
        capture(page, "03-search-accessory-settings.png")

        # 4. Upload path with a new image (mirrored, cropped copy of a catalogue item).
        page.set_input_files("#file-input", str(probe_path))
        wait_idle(page)
        page.wait_for_function("() => document.querySelector('.query-title')?.textContent.includes('mirrored-probe')")
        page.evaluate("window.scrollTo(0, 0)")
        settle(page)
        report["upload_id"] = upload_id
        report["upload_query_label"] = page.locator(".query-title").inner_text()
        report["upload_titles"] = page.locator(".result-title").all_inner_texts()
        capture(page, "04-search-upload.png")

        # 5. Optional colour re-rank switch still works (15%) - proof it is available.
        page.locator("#alpha-range").evaluate(
            "(el) => { el.value = '15'; el.dispatchEvent(new Event('input', { bubbles: true })); }"
        )
        page.wait_for_function(
            "() => document.querySelector('.context-bar')?.textContent.includes('Colour re-rank 15%')",
            timeout=60_000,
        )
        wait_idle(page)
        settle(page)
        report["colour_mode_chips"] = page.locator(".context-bar").inner_text()
        report["colour_score_parts"] = page.locator(".score-parts").first.inner_text()
        page.evaluate("document.querySelector('#results-area').scrollIntoView({ block: 'start' })")
        page.evaluate("window.scrollBy(0, -26)")
        page.wait_for_timeout(300)
        capture(page, "05-search-upload-colour-option.png", full_page=False)

        # 6. Benchmark view.
        page.locator('.nav-link[data-view="benchmark"]').click()
        page.wait_for_selector(".kpi-panel", timeout=30_000)
        page.wait_for_selector(".data-table", timeout=30_000)
        page.evaluate("""() => document.querySelectorAll('#benchmark-content img')
            .forEach((img) => { img.loading = 'eager'; })""")
        page.wait_for_function("""() => Array.from(document.querySelectorAll('#benchmark-content img'))
            .every((img) => img.complete && img.naturalWidth > 0)""", timeout=60_000)
        page.evaluate("window.scrollTo(0, 0)")
        settle(page)
        report["ablation_rows"] = page.locator(".data-table").first.locator("tbody tr").count()
        report["example_cards"] = page.locator(".example-card").count()
        report["benchmark_kpi"] = page.locator(".kpi-grid").inner_text()
        capture(page, "06-benchmark-full.png")
        capture(page, "07-benchmark-top.png", full_page=False)

        # 8. Method view.
        page.locator('.nav-link[data-view="method"]').click()
        page.wait_for_selector(".pipeline")
        page.wait_for_function("""() => !document.querySelector('[data-bind="imp-p5"]').textContent.includes('—')""")
        settle(page)
        report["method_bound"] = {
            "base": page.locator('[data-bind="base-p5"]').first.inner_text(),
            "improved": page.locator('[data-bind="imp-p5"]').first.inner_text(),
            "lift": page.locator('[data-bind="lift-p5"]').first.inner_text(),
        }
        capture(page, "08-method-full.png")

        # 9. Mobile sanity check (no horizontal overflow on the search view).
        mobile = browser.new_context(
            viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True
        )
        mobile_page = mobile.new_page()
        mobile_page.goto(args.base_url + "/", wait_until="networkidle")
        mobile_page.wait_for_selector(".sample-card")
        settle(mobile_page)
        mobile_page.locator('[data-sample-id="52883"]').click()
        wait_idle(mobile_page)
        settle(mobile_page)
        report["mobile_overflow_px"] = mobile_page.evaluate(
            "document.documentElement.scrollWidth - window.innerWidth"
        )
        capture(mobile_page, "09-mobile-search.png")
        report["console_errors"] = console_errors
        browser.close()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
