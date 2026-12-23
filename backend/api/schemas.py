from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints

Username = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=3, max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$",
    ),
]


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: Username
    password: SecretStr = Field(min_length=1, max_length=128)


class SignupRequest(LoginRequest):
    password: SecretStr = Field(min_length=15, max_length=128)


class UserResponse(BaseModel):
    id: str
    username: str


class SessionResponse(UserResponse):
    csrf_token: str


class CollectionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120, pattern=r"^[^\x00]+$")
    ]


class CollectionResponse(BaseModel):
    id: str
    name: str
    created_at: str
