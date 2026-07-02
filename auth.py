"""
JWT-based authentication.

Design notes:
- Uses the OAuth2 "password" flow (username/password -> access token),
  the standard pattern FastAPI's docs recommend and that most interviewers
  will recognize immediately.
- Passwords are never stored or compared in plaintext — passlib's bcrypt
  hashing is used both at "registration" and at login-time verification.
- This module ships with an in-memory user store (`_FAKE_USERS_DB`) so the
  project runs standalone without a database dependency. In a real
  deployment, `get_user` and `create_user` would be swapped for actual
  DB calls — the rest of the auth flow (token creation/verification)
  doesn't need to change, which is the point of isolating them into their
  own small functions.
- `get_current_user` is a FastAPI dependency: routes that need auth just
  add `Depends(get_current_user)` and FastAPI handles extracting/validating
  the bearer token automatically, returning 401 on failure before the
  route body even runs.
"""

from datetime import datetime, timedelta, timezone

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

from config import get_settings

_pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
_oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/token")

# In-memory user store — replace with a real database in production.
# Structure: {username: hashed_password}
_FAKE_USERS_DB: dict[str, str] = {}


class TokenData(BaseModel):
    username: str


# --- Password hashing ---


def hash_password(plain_password: str) -> str:
    return _pwd_context.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return _pwd_context.verify(plain_password, hashed_password)


# --- User store (swap for real DB calls in production) ---


def create_user(username: str, plain_password: str) -> None:
    if username in _FAKE_USERS_DB:
        raise ValueError(f"User '{username}' already exists")
    _FAKE_USERS_DB[username] = hash_password(plain_password)


def authenticate_user(username: str, plain_password: str) -> bool:
    hashed = _FAKE_USERS_DB.get(username)
    if hashed is None:
        return False
    return verify_password(plain_password, hashed)


# --- JWT token creation ---


def create_access_token(username: str) -> str:
    """
    Issue a signed JWT for an authenticated user.

    The token embeds the username in the "sub" claim (standard JWT
    convention for subject) and an "exp" claim so tokens self-expire —
    the server never needs a session table to invalidate them naturally.
    """
    settings = get_settings()
    expire = datetime.now(timezone.utc) + timedelta(
        minutes=settings.access_token_expire_minutes
    )
    payload = {"sub": username, "exp": expire}
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


# --- JWT verification / current-user dependency ---


def _decode_token(token: str) -> TokenData:
    settings = get_settings()
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(
            token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm]
        )
        username = payload.get("sub")
        if username is None:
            raise credentials_exception
        return TokenData(username=username)
    except JWTError:
        # Covers expired tokens, bad signatures, and malformed tokens alike —
        # all should surface as a generic 401, not leak which specific
        # validation step failed (avoids giving attackers a signal).
        raise credentials_exception


async def get_current_user(token: str = Depends(_oauth2_scheme)) -> TokenData:
    """
    FastAPI dependency: extracts and validates the bearer token from the
    Authorization header, returning the decoded user or raising 401.

    Usage in a route:
        @app.get("/protected")
        async def protected_route(user: TokenData = Depends(get_current_user)):
            ...
    """
    return _decode_token(token)