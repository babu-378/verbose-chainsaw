"""Create or promote an admin user interactively (never accepts password on CLI)."""
from __future__ import annotations

import argparse
import getpass
import re
import sys

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.audit import record_audit_log
from backend.app.core.security import hash_password
from backend.app.db.models import User
from backend.app.db.session import SessionLocal

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def create_admin_user(db: Session, email: str, password: str) -> User:
    """Create a new admin user or set role='admin' on an existing user."""
    normalized = email.strip().lower()
    if not _EMAIL_RE.match(normalized):
        raise ValueError("Invalid email format")
    if len(password) < 10:
        raise ValueError("Password must be at least 10 characters")

    user = db.scalars(select(User).where(User.email == normalized)).first()
    if user is None:
        user = User(
            email=normalized,
            password_hash=hash_password(password),
            role="admin",
            is_active=True,
        )
        db.add(user)
    else:
        user.password_hash = hash_password(password)
        user.role = "admin"
        user.is_active = True

    db.commit()
    db.refresh(user)
    record_audit_log(
        db,
        event_type="admin.cli_create",
        resource="users",
        actor_id=user.id,
        detail="Admin provisioned via CLI",
    )
    return user


def main() -> int:
    parser = argparse.ArgumentParser(description="Provision a CryptoIntel admin account.")
    parser.add_argument("--email", help="Admin email address (will prompt if omitted).")
    args = parser.parse_args()

    email = args.email or input("Admin email: ")
    password = getpass.getpass("Admin password (min 10 chars): ")
    confirm = getpass.getpass("Confirm password: ")
    if password != confirm:
        print("Error: passwords do not match.", file=sys.stderr)
        return 1

    with SessionLocal() as db:
        try:
            user = create_admin_user(db, email=email, password=password)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"Admin user ready: id={user.id} email={user.email} role={user.role}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
