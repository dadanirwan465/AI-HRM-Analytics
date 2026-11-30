"""Uji asap: login dan setiap halaman harus berjalan tanpa exception.
Jalankan dari folder proyek:  HRM_DEMO_MODE=1 python -m pytest -q tests
"""
import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app_hr_analytics.py")
ADMIN_PAGES = ["🏠 Beranda", "📊 Ringkasan Populasi", "🚨 Watchlist Early Warning", "🔍 Diagnosis Individu",
               "🎛️ Simulator Kebijakan", "📝 Asesmen Mandiri", "🧪 Validitas & Reliabilitas", "📘 Metodologi & Etika"]
USER_PAGES = ["📝 Asesmen Mandiri", "📘 Tentang Asesmen"]


def _menu(at):
    return next(r for r in at.sidebar.radio if r.label == "Menu")


def _login(at, role_label, username, password):
    at.radio[0].set_value(role_label)
    at.text_input[0].set_value(username)
    at.text_input[1].set_value(password)
    at.button[0].click()
    at.run(timeout=300)
    return at


def test_login_wrong_password_shows_error(monkeypatch):
    monkeypatch.setenv("HRM_DEMO_MODE", "1")
    at = AppTest.from_file(APP, default_timeout=300).run()
    _login(at, "Admin HR / Peneliti", "admin", "salah-banget")
    assert not at.exception
    assert any("tidak cocok" in e.value for e in at.error)


def test_admin_pages_render(monkeypatch):
    monkeypatch.setenv("HRM_DEMO_MODE", "1")
    at = AppTest.from_file(APP, default_timeout=300).run()
    _login(at, "Admin HR / Peneliti", "admin", "admin123")
    assert not at.exception, [e.value for e in at.exception]
    for page in ADMIN_PAGES:
        _menu(at).set_value(page)
        at.run(timeout=300)
        assert not at.exception, (page, [e.value for e in at.exception])


def test_user_pages_render(monkeypatch):
    monkeypatch.setenv("HRM_DEMO_MODE", "1")
    at = AppTest.from_file(APP, default_timeout=300).run()
    _login(at, "Karyawan Gen Z", "user", "user123")
    assert not at.exception, [e.value for e in at.exception]
    for page in USER_PAGES:
        _menu(at).set_value(page)
        at.run(timeout=300)
        assert not at.exception, (page, [e.value for e in at.exception])


def test_no_accounts_configured_shows_setup_message(monkeypatch):
    monkeypatch.delenv("HRM_DEMO_MODE", raising=False)
    monkeypatch.delenv("HRM_USERS_JSON", raising=False)
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception
    assert any("belum dikonfigurasi" in e.value for e in at.error)


def test_demo_accounts_listed_only_in_demo_mode(monkeypatch):
    monkeypatch.delenv("HRM_DEMO_MODE", raising=False)
    monkeypatch.delenv("HRM_USERS_JSON", raising=False)
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not any("akun demo" in e.label.lower() for e in at.expander)

    monkeypatch.setenv("HRM_DEMO_MODE", "1")
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert any("akun demo" in e.label.lower() for e in at.expander)
