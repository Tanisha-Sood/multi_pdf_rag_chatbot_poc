from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm

from pdf_rag.api.deps import CurrentUser
from pdf_rag.api.schemas import RegisterRequest, TokenResponse, UserInfo
from pdf_rag.services import auth

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=UserInfo, status_code=status.HTTP_201_CREATED)
def register(request: RegisterRequest):
    try:
        user = auth.register_user(request.email, request.password)
    except auth.EmailTakenError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from error
    return UserInfo(id=user.id, email=user.email)


@router.post("/token", response_model=TokenResponse)
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()]):
    """OAuth2 password flow: `username` is the email address."""
    try:
        user = auth.authenticate(form.username, form.password)
    except auth.AuthError as error:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, str(error), headers={"WWW-Authenticate": "Bearer"}
        ) from error
    return TokenResponse(access_token=auth.create_access_token(user))


@router.get("/me", response_model=UserInfo)
def me(user: CurrentUser):
    return UserInfo(id=user.id, email=user.email)
