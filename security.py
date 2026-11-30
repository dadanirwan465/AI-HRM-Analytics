"""Utilitas hash password (PBKDF2-SHA256). Tidak bergantung pada Streamlit agar bisa dipakai skrip CLI."""
import hashlib
import hmac
import os

PBKDF2_ITERATIONS = 390_000


def make_password_hash(password, iterations=PBKDF2_ITERATIONS):
    """Format: pbkdf2_sha256$iterasi$salt$digest."""
    salt = os.urandom(16).hex()
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), iterations).hex()
    return f"pbkdf2_sha256${iterations}${salt}${digest}"


def verify_password(password, stored):
    try:
        algo, iterations, salt, digest = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt), int(iterations)
        ).hex()
        return hmac.compare_digest(candidate, digest)
    except (ValueError, TypeError):
        return False
