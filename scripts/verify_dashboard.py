"""Headless verification of the review dashboard (system python3 + Playwright).

Asserts zero console errors / page errors, exercises the theme toggle, cluster
filter, tier filter, search, heatmap click, hunk expansion and triage checkbox,
then captures dark + light screenshots at 1440x900.

Usage: python3 scripts/verify_dashboard.py proof/review_dashboard.html proof/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def main(html_path: str, out_dir: str) -> int:
    html = Path(html_path).resolve()
    out = Path(out_dir).resolve()
    url = html.as_uri()
    results: dict = {"url": url, "checks": {}, "console_errors": [], "page_errors": [], "requests_external": []}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page = ctx.new_page()
        page.on("console", lambda m: results["console_errors"].append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: results["page_errors"].append(str(e)))
        page.on("request", lambda r: results["requests_external"].append(r.url) if not r.url.startswith(("file:", "data:")) else None)

        page.goto(url + "?theme=dark")
        page.wait_for_function("window.__PRR_READY__ === true")
        c = results["checks"]
        c["initial_theme"] = page.evaluate("document.documentElement.dataset.theme")
        total = page.locator("#hlist .hk").count()
        c["hunk_cards"] = total
        c["queue_rows"] = page.locator("#qlist .qrow").count()
        c["heatmap_rects"] = page.locator("#heat rect.f").count()
        c["convergence_paths"] = page.locator("#conv path").count()

        # Theme toggle
        page.click("#themeBtn")
        c["theme_after_toggle"] = page.evaluate("document.documentElement.dataset.theme")
        page.click("#themeBtn")
        c["theme_after_second_toggle"] = page.evaluate("document.documentElement.dataset.theme")

        # Cluster filter
        chip = page.locator("#clusterChips .chip[data-cluster='auth_security']")
        if chip.count() == 0:
            chip = page.locator("#clusterChips .chip").nth(1)
        cluster = chip.get_attribute("data-cluster")
        chip.click()
        doms = page.eval_on_selector_all("#hlist .hk", "els => [...new Set(els.map(e => e.dataset.domain))]")
        c["cluster_filter"] = {"cluster": cluster, "visible": page.locator("#hlist .hk").count(), "domains_visible": doms,
                               "ok": doms == [cluster]}
        page.click("#clusterChips .chip[data-cluster='all']")

        # Tier filter
        page.click("#tierSeg button[data-tier='MUST_REVIEW']")
        tiers = page.eval_on_selector_all("#hlist .hk", "els => [...new Set(els.map(e => e.dataset.tier))]")
        c["tier_filter"] = {"visible": page.locator("#hlist .hk").count(), "tiers": tiers, "ok": tiers == ["MUST_REVIEW"]}
        page.click("#tierSeg button[data-tier='all']")

        # Search
        page.fill("#search", "spotify")
        n_search = page.locator("#hlist .hk").count()
        c["search_spotify"] = {"visible": n_search, "ok": 0 < n_search < total}
        page.fill("#search", "")

        # Heatmap click filters by file
        page.locator("#heat rect.f").first.click()
        files = page.eval_on_selector_all("#hlist .hk .fpath", "els => [...new Set(els.map(e => e.title))]")
        c["heatmap_click"] = {"files_visible": len(files), "ok": len(files) == 1}
        page.click("#fileChipX")

        # Expand a hunk and check diff rendering
        page.locator("#hlist .hk .hk-h").first.click()
        c["diff_rows_after_expand"] = page.locator("#hlist .hk.open .diff tr").count()

        # Triage checkbox
        before = page.text_content("#progTxt")
        page.locator("#qlist .qrow input[type=checkbox]").first.check()
        after = page.text_content("#progTxt")
        c["triage_checkbox"] = {"before": before, "after": after, "ok": before != after and after.startswith("1 /")}
        # keyboard: j then x marks the second item
        page.locator("body").click(position={"x": 5, "y": 880})
        page.keyboard.press("j")
        page.keyboard.press("x")
        c["keyboard_mark"] = page.text_content("#progTxt")
        # reset reviewed state for clean screenshots
        page.evaluate("localStorage.clear()")

        # Clean screenshots
        for theme in ("dark", "light"):
            page.goto(url + f"?theme={theme}")
            page.wait_for_function("window.__PRR_READY__ === true")
            page.locator("#hlist .hk .hk-h").first.click()
            page.mouse.move(0, 0)
            page.wait_for_timeout(250)
            c[f"theme_param_{theme}"] = page.evaluate("document.documentElement.dataset.theme") == theme
            page.screenshot(path=str(out / f"dashboard_{theme}.png"), full_page=True)
        browser.close()

    c_ok = all(v.get("ok", True) if isinstance(v, dict) else True for v in results["checks"].values())
    results["ok"] = (not results["console_errors"] and not results["page_errors"] and not results["requests_external"] and c_ok
                     and results["checks"]["theme_after_toggle"] != results["checks"]["initial_theme"]
                     and results["checks"]["theme_param_dark"] and results["checks"]["theme_param_light"])
    (out / "playwright_verification.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return 0 if results["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "proof/review_dashboard.html", sys.argv[2] if len(sys.argv) > 2 else "proof"))
