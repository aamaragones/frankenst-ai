from typing import Literal

from pydantic import BaseModel, Field


class UserMessage(BaseModel):
    role: Literal["user"]
    content: str = Field(min_length=1)


class LookupRequest(BaseModel, extra="forbid"):
    model: str
    input: list[UserMessage] = Field(min_length=1, max_length=1)
    stream: bool = False
