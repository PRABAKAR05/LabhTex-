"""Capture documentation screenshots and run UI checks against a running Sootra server.

Usage (with the app already running on http://127.0.0.1:8010):
    py scripts/capture_screenshots.py

The app calls a hosted LLM (Groq by default), so each chat turn takes a second
or two and the full script finishes in under a minute. Screenshots are written
to docs/screenshots/ and the UI check report to reports/ui_checks.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "screenshots"
REPORT_PATH = ROOT / "reports" / "ui_checks.json"


def settle(page, ms: int = 450) -> None:
    """Wait for web fonts and let layout/scroll animations settle."""
    page.evaluate("() => (document.fonts && document.fonts.ready ? document.fonts.ready.then(() => true) : true)")
    page.wait_for_timeout(ms)


def capture(page, name: str, *, full_page: bool = True) -> None:
    """Screenshot with CSS animations fast-forwarded.

    Headless Chrome only advances CSS animations when a frame is produced, so a
    plain screenshot can catch the 0.35 s view-in fade at frame 0 (a half-faded
    page). `animations="disabled"` fast-forwards finite animations to their end
    state for the capture; the live app is unchanged.
    """
    path = OUT_DIR / name
    page.screenshot(path=str(path), full_page=full_page, animations="disabled")
    print(f"saved {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB)", flush=True)


def wait_answer(page, expected: int, timeout: int = 180_000) -> None:
    page.wait_for_function(
        """(n) => {
            const msgs = document.querySelectorAll('.msg-assistant');
            if (msgs.length !== n) return false;
            const last = msgs[msgs.length - 1];
            return !last.classList.contains('is-loading');
        }""",
        arg=expected,
        timeout=timeout,
    )
    settle(page, 350)


def scroll_to_conversation_top(page) -> None:
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(250)


def ask_sample(page, sample_id: str, expected_assistant: int) -> dict:
    page.locator(f'.sample-chip[data-sample-id="{sample_id}"]').click()
    wait_answer(page, expected_assistant)
    last = page.locator(".msg-assistant").last
    return {
        "answer": last.locator(".answer-text, .refusal-panel").inner_text().strip(),
        "refused": last.locator(".refusal-panel").count() > 0,
        "citations": last.locator(".source-card").count(),
        "mode_badge": last.locator(".msg-mode-badge").inner_text().strip(),
        "timing": last.locator(".msg-timing").inner_text().strip() if last.locator(".msg-timing").count() else "",
        "attribution_note": last.locator(".attribution-note").count() > 0,
    }


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        context = browser.new_context(
            viewport={"width": 1440, "height": 940},
            device_scale_factor=1.5,
            locale="en-IN",
        )
        page = context.new_page()
        page.set_default_timeout(120_000)
        console_errors: list[str] = []
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: console_errors.append(str(err)))

        # 1. Welcome state (empty conversation) with sample questions and knowledge base.
        page.goto(args.base_url + "/", wait_until="networkidle")
        page.wait_for_selector(".sample-chip")
        page.wait_for_function("() => document.querySelector('#status-dot')?.classList.contains('is-ready')")
        settle(page)
        report["samples"] = page.locator(".sample-chip").count()
        report["documents_listed"] = page.locator(".doc-item").count()
        report["header_status"] = page.locator("#header-provider").inner_text().strip()
        report["kb_summary"] = page.locator("#kb-summary").inner_text().strip()
        report["mobile_menu_absent_desktop_overflow_px"] = page.evaluate(
            "document.documentElement.scrollWidth - window.innerWidth"
        )
        capture(page, "01-chat-welcome.png")

        # 2. Improved mode, Q01 answer with inline citation and source card.
        q01 = ask_sample(page, "Q01", 1)
        report["improved_q01"] = q01
        report["improved_q01_citation_chips"] = page.locator(".msg-assistant .cite-chip").count()
        scroll_to_conversation_top(page)
        settle(page)
        capture(page, "02-chat-answer-source.png")

        # 3. Click the inline citation chip: the matching source card is revealed and flashed.
        chip = page.locator(".msg-assistant .cite-chip").first
        target_id = f"src-{page.locator('.msg-assistant').last.get_attribute('id')}-{chip.get_attribute('data-cite')}"
        chip.click()
        page.wait_for_timeout(450)
        report["citation_jump_target"] = target_id
        report["citation_jump_flashed"] = page.evaluate(
            "(id) => document.getElementById(id)?.classList.contains('is-flash') === true",
            target_id,
        )
        capture(page, "03-chat-citation-jump.png", full_page=False)

        # 4. Expand "Retrieved passages" for explainability (scores, timings, guardrail).
        page.locator(".retrieval-details > summary").last.click()
        settle(page, 350)
        report["retrieved_passages_shown"] = page.locator(".msg-assistant .retrieved-item").count()
        report["retrieval_meta"] = page.locator(".msg-assistant .retrieval-meta").last.inner_text().replace("\n", " · ")
        # Element capture of the whole assistant card: temporarily hide the sticky
        # header and composer, which would otherwise be painted across a tall element.
        overlay_style = page.add_style_tag(content=".site-header, #composer { visibility: hidden !important; }")
        page.locator(".msg-assistant").last.screenshot(
            path=str(OUT_DIR / "04-chat-retrieval-details.png"), animations="disabled"
        )
        overlay_style.evaluate("el => el.remove()")
        print("saved docs/screenshots/04-chat-retrieval-details.png (element capture)", flush=True)

        # 5. Baseline mode, CIF question: raw answer, no guardrail, typically uncited or wrong.
        page.locator("#new-chat-btn").click()
        page.wait_for_selector(".sample-chip")
        page.locator('.mode-btn[data-mode="baseline"]').click()
        page.wait_for_function("() => document.querySelector('#mode-note')?.textContent.includes('Baseline')")
        settle(page, 250)
        baseline_q05 = ask_sample(page, "Q05", 1)
        baseline_q05["contradiction_visible"] = "free on board" in baseline_q05["answer"].lower() and "cif" in baseline_q05["answer"].lower()
        report["baseline_q05"] = baseline_q05
        scroll_to_conversation_top(page)
        settle(page)
        capture(page, "05-chat-baseline-mode.png")

        # 6. Improved mode, unanswerable question (Q12): canonical insufficiency message.
        page.locator("#new-chat-btn").click()
        page.wait_for_selector(".sample-chip")
        page.locator('.mode-btn[data-mode="improved"]').click()
        settle(page, 250)
        refusal = ask_sample(page, "Q12", 1)
        refusal["chips"] = page.locator(".msg-assistant .refusal-chip").all_inner_texts()
        report["improved_q12_refusal"] = refusal
        scroll_to_conversation_top(page)
        settle(page)
        capture(page, "06-chat-insufficient-information.png")

        # 7. Evaluation view.
        page.locator('.nav-link[data-view="evaluation"]').click()
        page.wait_for_selector(".kpi-card", timeout=60_000)
        page.wait_for_selector(".eval-q", timeout=60_000)
        settle(page)
        page.evaluate("window.scrollTo(0, 0)")
        settle(page, 250)
        report["evaluation_kpis"] = [
            " ".join(card.inner_text().split()) for card in page.locator(".kpi-card").all()[:6]
        ]
        report["ablation_rows"] = page.locator("#evaluation-content .data-table tbody tr").count()
        report["evaluation_question_rows"] = page.locator(".eval-q").count()
        report["evaluation_overflow_px"] = page.evaluate(
            "document.documentElement.scrollWidth - window.innerWidth"
        )
        capture(page, "07-evaluation-overview.png", full_page=False)
        # Open the Q05 row so both answers and citations are captured side by side.
        page.locator(".eval-q", has_text="Q05").first.locator("summary").click()
        settle(page, 350)
        page.locator(".eval-q", has_text="Q05").first.scroll_into_view_if_needed()
        page.evaluate("window.scrollBy(0, -90)")
        settle(page, 250)
        capture(page, "08-evaluation-question-detail.png", full_page=False)
        page.evaluate("window.scrollTo(0, 0)")
        settle(page, 250)
        capture(page, "09-evaluation-full.png", full_page=True)

        # 8. Method view.
        page.locator('.nav-link[data-view="method"]').click()
        page.wait_for_selector(".flow-board")
        page.wait_for_function(
            "() => !document.querySelector('#evidence-hybrid')?.textContent.includes('loads with')",
            timeout=30_000,
        )
        settle(page)
        page.evaluate("window.scrollTo(0, 0)")
        settle(page, 250)
        report["method_evidence"] = {
            key: " ".join(page.locator(f"#evidence-{key}").inner_text().split())
            for key in ("chunking", "hybrid", "rerank", "guardrail")
        }
        capture(page, "10-method-full.png", full_page=True)
        page.locator(".flow-board").scroll_into_view_if_needed()
        page.evaluate("window.scrollBy(0, -96)")
        settle(page, 250)
        capture(page, "11-method-flow.png", full_page=False)

        # 9. Mobile sanity check: welcome, one answer, evaluation view; no horizontal overflow.
        mobile = browser.new_context(
            viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True
        )
        mobile_page = mobile.new_page()
        mobile_page.set_default_timeout(120_000)
        mobile_page.goto(args.base_url + "/", wait_until="networkidle")
        mobile_page.wait_for_selector(".sample-chip")
        settle(mobile_page)
        report["mobile_welcome_overflow_px"] = mobile_page.evaluate(
            "document.documentElement.scrollWidth - window.innerWidth"
        )
        # Mobile screenshots are viewport-only: the composer is sticky at the bottom of a
        # phone screen, so a full-page capture would draw it across the middle of the page.
        capture(mobile_page, "12-mobile-welcome.png", full_page=False)
        # Scroll so the sample questions sit fully above the sticky composer.
        mobile_page.evaluate(
            """() => {
                const el = document.querySelector('.sample-groups');
                if (!el) return;
                const r = el.getBoundingClientRect();
                window.scrollBy(0, r.bottom - (window.innerHeight - 170));
            }"""
        )
        settle(mobile_page, 300)
        capture(mobile_page, "13-mobile-samples.png", full_page=False)
        mobile_page.locator('.sample-chip[data-sample-id="Q05"]').click()
        wait_answer(mobile_page, 1)
        report["mobile_answer"] = {
            "refused": mobile_page.locator(".msg-assistant .refusal-panel").count() > 0,
            "citations": mobile_page.locator(".msg-assistant .source-card").count(),
        }
        report["mobile_chat_overflow_px"] = mobile_page.evaluate(
            "document.documentElement.scrollWidth - window.innerWidth"
        )
        mobile_page.evaluate("window.scrollTo(0, 0)")
        settle(mobile_page, 250)
        capture(mobile_page, "14-mobile-chat-answer.png", full_page=False)
        # Bring the first source card up under the header (clear of the sticky composer).
        mobile_page.evaluate(
            """() => {
                const card = document.querySelector('.msg-assistant .source-card');
                const header = document.querySelector('.site-header');
                if (!card) return;
                const top = card.getBoundingClientRect().top + window.scrollY - (header ? header.offsetHeight : 0) - 16;
                window.scrollTo(0, top);
            }"""
        )
        settle(mobile_page, 300)
        capture(mobile_page, "15-mobile-chat-sources.png", full_page=False)
        mobile_page.locator('.nav-link[data-view="evaluation"]').click()
        mobile_page.wait_for_selector(".kpi-card", timeout=60_000)
        settle(mobile_page)
        mobile_page.evaluate("window.scrollTo(0, 0)")
        settle(mobile_page, 250)
        report["mobile_evaluation_overflow_px"] = mobile_page.evaluate(
            "document.documentElement.scrollWidth - window.innerWidth"
        )
        capture(mobile_page, "16-mobile-evaluation.png", full_page=False)

        report["console_errors"] = console_errors
        browser.close()

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
