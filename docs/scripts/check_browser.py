"""Exercise the served documentation and capture desktop/mobile previews.

    python docs/scripts/check_browser.py --url http://127.0.0.1:<port>
    python docs/scripts/check_browser.py --local-build   # docs/_build/html, after make docs
"""
import argparse
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def check(url):
    output = ROOT / "_build" / "screenshots"
    output.mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url, wait_until="networkidle")
        assert "CASM analysis software" in page.locator("article h1").inner_text()
        assert page.locator('article a[href="developer/index.html"]').count() == 1
        assert page.locator(".package-card").count() == 0
        assert page.locator("article figure img").count() == 1
        assert page.locator("article figure img").get_attribute("src").endswith(
            "solar-waterfall.webp"
        )
        page.screenshot(path=str(output / "desktop.png"), full_page=True)
        page.locator('article a[href="guides/read-visibilities.html"]').first.click()
        page.wait_for_url("**/guides/read-visibilities.html")
        assert page.locator("h1").count() == 1
        assert page.locator('figure img[src$="visibility-two-antennas.png"]').count() == 1
        assert page.locator('figure img[src$="cross-amplitude-phase.png"]').count() == 1
        assert page.locator(".highlight .kn").first.evaluate(
            "node => getComputedStyle(node).color"
        ) == "rgb(40, 87, 126)"
        page.goto(url + "/search.html?q=VisibilityReader", wait_until="networkidle")
        page.wait_for_selector("#search-results li", timeout=15000)
        assert page.locator("#search-results li").count() > 0
        for tutorial in (
            "read-visibilities", "read-voltages", "solar-phase", "solar-waterfall",
            "check-calibration", "generate-weights", "injection-recovery",
        ):
            page.goto(url + f"/guides/{tutorial}.html", wait_until="networkidle")
            assert page.locator("figure img").count() > 0, tutorial
            assert page.locator("figure img").evaluate_all(
                "images => images.every(img => img.complete && img.naturalWidth > 0)"
            ), tutorial
            page.screenshot(path=str(output / f"{tutorial}.png"), full_page=True)
        page.goto(url + "/guides/check-calibration.html", wait_until="networkidle")
        page.screenshot(path=str(output / "calibration.png"), full_page=True)
        page.goto(url + "/guides/rank1-diagnostics.html", wait_until="networkidle")
        assert page.locator('figure img[src$="rank1-vs-freq.png"]').count() == 1
        assert page.locator('figure img[src$="svd-vs-freq.png"]').count() == 1
        assert "Look at the singular values" not in page.locator("article").inner_text()
        assert page.locator("figure img").evaluate_all(
            "images => images.every(img => img.complete && img.naturalWidth > 0)"
        )
        page.emulate_media(color_scheme="dark")
        assert page.locator(".sidebar-drawer").evaluate(
            'node => getComputedStyle(node).backgroundColor'
        ) == "rgb(12, 13, 15)"
        assert page.locator(".highlight .kn").first.evaluate(
            "node => getComputedStyle(node).color"
        ) == "rgb(175, 196, 226)"
        page.screenshot(path=str(output / "dark-tutorial.png"), full_page=True)
        page.goto(url + "/packages/io-api.html", wait_until="networkidle")
        page.locator('article a[href="io.html"]').first.click()
        page.wait_for_url("**/packages/io.html")
        assert (page.request.get(url + "/llms.txt")).ok
        assert (page.request.get(url + "/guides/rank1-diagnostics.html.md")).ok
        page.emulate_media(color_scheme="light")
        page.set_viewport_size({"width": 390, "height": 844})
        page.goto(url, wait_until="networkidle")
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert page.locator("article h1").is_visible()
        page.screenshot(path=str(output / "mobile.png"), full_page=True)
        browser.close()
    assert not errors, errors
    print("OK: navigation, search, package links, figures, dark/mobile layouts and Markdown endpoints")


@contextmanager
def serve(directory):
    """Serve directory on a free loopback port and yield its URL."""
    handler = partial(SimpleHTTPRequestHandler, directory=str(directory))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--url", help="where the documentation is served, such as http://127.0.0.1:<port>")
    where.add_argument("--local-build", action="store_true",
                       help="serve docs/_build/html on a free loopback port and check it")
    args = parser.parse_args()
    if args.local_build:
        with serve(ROOT / "_build" / "html") as url:
            check(url)
    else:
        check(args.url.rstrip("/"))


if __name__ == "__main__":
    main()
