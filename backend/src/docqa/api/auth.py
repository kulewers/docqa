import uuid

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, EmailStr, Field

from docqa.api.dependencies import (
    SESSION_COOKIE,
    AuthDep,
    AuthSettingsDep,
    CurrentUser,
    SessionToken,
)
from docqa.auth.service import EmailTakenError, InvalidCredentialsError, RegistrationClosedError

router = APIRouter(prefix="/auth", tags=["auth"])


class Registration(BaseModel):
    email: EmailStr
    # The upper limit stops huge passwords from tying up the slow hash function.
    password: str = Field(min_length=10, max_length=128)


class Credentials(BaseModel):
    email: EmailStr
    password: str = Field(max_length=128)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str


@router.post("/register", status_code=201)
async def register(body: Registration, auth: AuthDep) -> UserOut:
    try:
        return UserOut.model_validate(await auth.register(body.email, body.password))
    except RegistrationClosedError:
        raise HTTPException(403, "Registration is closed") from None
    except EmailTakenError:
        raise HTTPException(409, "This email address already has an account") from None


@router.post("/login")
async def login(
    body: Credentials, response: Response, auth: AuthDep, settings: AuthSettingsDep
) -> UserOut:
    try:
        user, token = await auth.login(body.email, body.password)
    except InvalidCredentialsError:
        raise HTTPException(401, "Wrong email address or password") from None
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=settings.session_days * 24 * 60 * 60,
        secure=settings.cookie_secure,
        httponly=True,  # JavaScript cannot read it, so a script injection cannot steal it.
        samesite="lax",  # Other sites cannot make a logged-in browser upload or delete.
    )
    return UserOut.model_validate(user)


@router.post("/logout", status_code=204)
async def logout(response: Response, auth: AuthDep, token: SessionToken = None) -> None:
    if token:
        await auth.logout(token)
    response.delete_cookie(SESSION_COOKIE)


@router.get("/me")
async def me(user: CurrentUser) -> UserOut:
    return UserOut.model_validate(user)
