"""Accounts and logins.

A login is a random token in a cookie, looked up in the database on every request. Unlike a JWT,
it can be revoked at once by deleting one row.
"""

import asyncio
import hashlib
import secrets
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

from docqa.config import AuthSettings
from docqa.db.models import LoginSession, User
from docqa.db.repositories import DuplicateError, UserRepository


class RegistrationClosedError(Exception):
    pass


class EmailTakenError(Exception):
    pass


class InvalidCredentialsError(Exception):
    pass


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _hash_token(token: str) -> str:
    # A fast hash is enough here: the token is 256 random bits, so it cannot be guessed.
    return hashlib.sha256(token.encode()).hexdigest()


class AuthService:
    def __init__(
        self,
        users: UserRepository,
        settings: AuthSettings,
        now: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._users = users
        self._registration_open = settings.registration_open
        self._session_length = timedelta(days=settings.session_days)
        self._now = now
        self._hasher = PasswordHasher()
        self._unknown_user_hash = self._hasher.hash(secrets.token_urlsafe())

    async def register(self, email: str, password: str) -> User:
        if not self._registration_open:
            raise RegistrationClosedError
        # Hashing is slow on purpose, so it runs in a thread to keep the server responsive.
        password_hash = await asyncio.to_thread(self._hasher.hash, password)
        user = User(email=email.lower(), password_hash=password_hash)
        try:
            await self._users.add(user)
        except DuplicateError as exc:
            raise EmailTakenError from exc
        return user

    async def login(self, email: str, password: str) -> tuple[User, str]:
        """Return the user and a new session token."""
        user = await self._users.get_by_email(email.lower())
        # Always check a hash, so response time does not reveal which addresses have accounts.
        password_hash = user.password_hash if user else self._unknown_user_hash
        try:
            await asyncio.to_thread(self._hasher.verify, password_hash, password)
        except VerifyMismatchError as exc:
            raise InvalidCredentialsError from exc
        if user is None:
            raise InvalidCredentialsError

        token = secrets.token_urlsafe(32)
        now = self._now()
        await self._users.add_session(
            LoginSession(
                token_hash=_hash_token(token),
                user_id=user.id,
                expires_at=now + self._session_length,
            ),
            now,
        )
        return user, token

    async def authenticate(self, token: str) -> User | None:
        return await self._users.get_by_session(_hash_token(token), self._now())

    async def logout(self, token: str) -> None:
        await self._users.delete_session(_hash_token(token))
