"""Accessibility guard for the colour themes: parses the real stylesheet, so a palette edit cannot silently break contrast."""
import re
from pathlib import Path

import numpy as np
import pytest

CSS = (Path(__file__).resolve().parent.parent / "web" / "styles.css").read_text()
THEMES = ["midnight", "paper", "nord", "solarized", "cvd", "contrast"]


def tokens(name):
    m = re.search(r'\[data-theme="%s"\]\{(.*?)\n\}' % name, CSS, re.S)
    assert m, f"theme {name} missing"
    return dict(re.findall(r"--([\w-]+):\s*([^;]+);", m.group(1)))


def lum(h):
    c = np.array([int(h.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    c = np.where(c <= .03928, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    return float(c @ [.2126, .7152, .0722])


def ratio(a, b):
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + .05) / (lo + .05)


@pytest.mark.parametrize("name", THEMES)
def test_text_and_status_colours_are_readable(name):
    t = tokens(name)
    need = 7.0 if name == "contrast" else 4.5          # WCAG AAA for the high-contrast theme, AA for the rest
    for fg in ("text", "text-2", "text-3", "up", "down", "warn", "accent-cool", "accent-warm"):
        for bg in ("bg", "surface", "surface-2"):
            assert ratio(t[fg], t[bg]) >= need, f"{name}: {fg} on {bg} = {ratio(t[fg], t[bg]):.2f}"
    assert ratio(t["text-3"], t["surface-3"]) >= need, f"{name}: text-3 on surface-3"
    assert ratio(t["on-up"], t["up"]) >= need, f"{name}: label on the primary button"


def blend(fg, bg, a):
    f, b = (np.array([int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]) for h in (fg, bg))
    return "#%02x%02x%02x" % tuple(np.round(f * a + b * (1 - a)).astype(int))


@pytest.mark.parametrize("name", THEMES)
def test_status_text_stays_readable_on_its_own_tinted_chip(name):
    t = tokens(name)                                      # chips/callouts tint their background with 10% of the status colour
    need = 7.0 if name == "contrast" else 4.5
    for k in ("up", "down", "warn"):
        for base in ("surface", "surface-2"):
            assert ratio(t[k], blend(t[k], t[base], .10)) >= need, f"{name}: {k} chip on {base}"


@pytest.mark.parametrize("name", THEMES)
def test_ui_boundaries_and_focus_ring_meet_3_to_1(name):
    t = tokens(name)                                      # WCAG 1.4.11 non-text contrast
    assert ratio(t["field"], t["bg"]) >= 3 and ratio(t["field"], t["surface-2"]) >= 3
    assert ratio(t["accent-cool"], t["bg"]) >= 3


@pytest.mark.parametrize("name", THEMES)
def test_model_line_colours_are_visible(name):
    t = tokens(name)
    for k in ("m-logit", "m-core", "m-rf", "m-gb"):
        assert ratio(t[k], t["bg"]) >= 3, f"{name}: {k}"


def srgb_to_lab(h):
    c = np.array([int(h.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return rgb_lin_to_lab(np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4))


def rgb_lin_to_lab(lin):
    xyz = np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]]) @ np.clip(lin, 0, 1) / [.95047, 1, 1.08883]
    f = np.where(xyz > .008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


# Machado et al. 2009 colour-vision-deficiency simulation (severity 1.0), applied in linear RGB
CVD = {"protanopia": [[.152286, 1.052583, -.204868], [.114503, .786281, .099216], [-.003882, -.048116, 1.051998]],
       "deuteranopia": [[.367322, .860646, -.227968], [.280085, .672501, .047413], [-.011820, .042940, .968881]]}


def simulated_delta_e(a, b, kind):
    def sim(h):
        c = np.array([int(h.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)])
        return rgb_lin_to_lab(np.array(CVD[kind]) @ np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4))
    return float(np.linalg.norm(sim(a) - sim(b)))


@pytest.mark.parametrize("kind", list(CVD))
def test_colour_blind_theme_keeps_up_and_down_apart(kind):
    t = tokens("cvd")
    assert simulated_delta_e(t["up"], t["down"], kind) >= 30, "up/down must stay clearly different under " + kind


def test_every_theme_is_offered_in_the_menu_and_the_loader():
    js = (Path(__file__).resolve().parent.parent / "web" / "app.js").read_text()
    html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text()
    for n in THEMES:
        assert f'["{n}",' in js and n in html
