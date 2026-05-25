"""
user_service.py

Validates incoming requests against the pre-configured user allowlist.
Both user_id AND email must match the same entry — having one correct is not enough.

Allowlist file: config/allowed_users.json
"""

import json
import os
from typing import Optional


class UserService:
    def __init__(self, users_file: str = "config/allowed_users.json"):
        if not os.path.exists(users_file):
            raise FileNotFoundError(
                f"User allowlist not found at '{users_file}'. "
                "Ensure config/allowed_users.json exists before starting the server."
            )
        with open(users_file, "r") as f:
            data = json.load(f)

        # Build lookup: user_id → email (lowercase for case-insensitive match)
        self._users: dict[str, str] = {
            u["user_id"].strip().lower(): u["email"].strip().lower()
            for u in data["users"]
        }

    def validate(self, user_id: str, email: str) -> bool:
        """
        Returns True only if user_id AND email both match the same entry
        in the allowlist. Case-insensitive.
        """
        stored_email = self._users.get(user_id.strip().lower())
        if stored_email is None:
            return False  # unknown user_id
        return stored_email == email.strip().lower()

    def get_email(self, user_id: str) -> Optional[str]:
        """Returns the registered email for a user_id, or None if not found."""
        return self._users.get(user_id.strip().lower())

    def list_users(self) -> list[str]:
        """Returns all registered user_ids."""
        return list(self._users.keys())
