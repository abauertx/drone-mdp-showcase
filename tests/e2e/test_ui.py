"""Playwright E2E, edge-case, and responsive QA suite (PET-20, PET-21).

Runs headlessly against a live local Uvicorn server on an ephemeral port.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Generator

import pytest
import uvicorn

from backend.app import app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def live_server_url() -> Generator[str, None, None]:
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)

    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)


def test_core_ui_flows_and_zero_errors(page, live_server_url: str) -> None:
    console_errors: list[str] = []
    failed_requests: list[str] = []

    page.on(
        "console",
        lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
    )
    page.on(
        "response",
        lambda resp: failed_requests.append(f"{resp.status} {resp.url}")
        if resp.status >= 400 and resp.url.startswith(live_server_url)
        else None,
    )

    page.set_viewport_size({"width": 1440, "height": 900})
    page.goto(live_server_url, wait_until="networkidle")

    # Wait for initial solve to converge
    page.locator("#convergence-text").wait_for()
    page.wait_for_function(
        "() => document.getElementById('convergence-text').textContent.includes('CONVERGED')"
    )

    # Default 5x5 slice should have 25 cells, and NOTE // CUSTOM PARAMETERS box is removed (PET-25)
    assert page.locator("#slice-grid .slice-cell").count() == 25
    assert page.locator("#preset-note").count() == 0

    # Flight Telemetry bar must not overlap the 3D viewport (PET-23)
    bar_box = page.locator(".telemetry-bar").bounding_box()
    vp_box = page.locator(".viewport-wrap").bounding_box()
    assert bar_box is not None and vp_box is not None
    assert bar_box["y"] + bar_box["height"] <= vp_box["y"] + 1

    # Test all 5 presets
    for preset_key in ["high_wind", "impatient", "expensive_step", "high_stakes", "default"]:
        page.locator(f".preset-btn[data-preset='{preset_key}']").click()
        page.wait_for_function(
            "() => document.getElementById('convergence-text').textContent.includes('CONVERGED')"
        )

    # Test switching grid sizes 3 -> 7 -> 5
    page.locator("#size-selector .seg-btn[data-size='3']").click()
    page.wait_for_function("() => document.querySelectorAll('#slice-grid .slice-cell').length === 9")

    page.locator("#size-selector .seg-btn[data-size='7']").click()
    page.wait_for_function("() => document.querySelectorAll('#slice-grid .slice-cell').length === 49")
    assert page.locator("#toggle-slice-only").is_checked()

    page.locator("#size-selector .seg-btn[data-size='5']").click()
    page.wait_for_function("() => document.querySelectorAll('#slice-grid .slice-cell').length === 25")

    # Click an airborne cell (0,0,1) in 2D Z-slice and verify Telemetry HUD + Q-values
    page.locator(".slice-cell[data-state='0,0,1']").click()
    page.wait_for_function(
        "() => ['LANDED', 'CRASHED', 'TIMEOUT', 'IN FLIGHT'].includes(document.getElementById('hud-outcome').textContent.trim())"
    )
    assert page.locator("#q-state-badge").text_content() == "(0, 0, 1)"
    assert page.locator("#q-bars .q-bar-row").count() == 6

    # Switch to z=0 and click (0,0,0) -> moves Landing Zone to (0,0,0) (PET-24)
    page.locator("#z-tabs .seg-btn", has_text="z=0").click()
    page.locator(".slice-cell[data-state='0,0,0']").click()
    page.wait_for_function(
        "() => document.querySelector('.slice-cell[data-state=\"0,0,0\"]')?.classList.contains('slice-cell--landing')"
    )
    assert page.locator(".slice-cell[data-state='2,2,0'].slice-cell--crash").count() == 1

    # Scrub Policy Iteration playback backward and forward
    page.locator("#btn-prev-iter").click()
    iter_text = page.locator("#val-iter").text_content() or ""
    assert iter_text.startswith("ITER ")

    assert failed_requests == [], f"Failed local requests: {failed_requests}"
    # Filter out any external CDN font/Three.js warnings only if offline; expect 0 app errors
    app_errors = [e for e in console_errors if "favicon" not in e.lower()]
    assert app_errors == [], f"Console errors: {app_errors}"


def test_edge_cases_and_responsive_stacking(page, live_server_url: str) -> None:
    page.set_viewport_size({"width": 900, "height": 800})
    page.goto(live_server_url, wait_until="networkidle")
    page.wait_for_function(
        "() => document.getElementById('convergence-text').textContent.includes('CONVERGED')"
    )

    # No horizontal overflow on <1100px responsive viewport
    overflow = page.evaluate(
        "() => document.documentElement.scrollWidth > document.documentElement.clientWidth"
    )
    assert overflow is False

    # Extreme parameters: positive step reward (+0.20) + high wind (40%) -> no NaN/Infinity
    page.locator("#toggle-wind").check()
    page.locator("#slider-wind-prob").fill("40")
    page.locator("#slider-wind-prob").dispatch_event("input")
    page.locator("#slider-step-reward").fill("0.20")
    page.locator("#slider-step-reward").dispatch_event("input")
    page.wait_for_timeout(450)

    body_text = page.locator("body").inner_text()
    assert "NaN" not in body_text
    assert "Infinity" not in body_text

    # Rapid mid-flight clicks should not crash or throw
    for state_key in ["0,0,1", "4,4,1", "1,2,1"]:
        page.locator(f".slice-cell[data-state='{state_key}']").click()
    page.wait_for_timeout(200)
    assert page.locator("#q-state-badge").text_content() == "(1, 2, 1)"
