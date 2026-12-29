#!/usr/bin/env python3
import os
import pydantic

from . import agent

from openai import OpenAI
from typing import Any


def _attachment_part(path: str) -> dict:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()
    return {
        "type": "text",
        "text": f"### Attachment: {os.path.basename(path)}\n{content}",
    }


class OpenAIAgent(agent.AiAgent):
    def __init__(self, base_url: str, api_key: str, model: str):
        self._client = OpenAI(base_url=base_url, api_key=api_key)
        self._model = model

    def generate(self, prompt: str, system_instruction: str | None = None, skills: list[str] | None = None, attachments: list[str] | None = None) -> str:
        messages = self._build_messages(prompt, system_instruction, skills, attachments)
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=0.2
        )
        return response.choices[0].message.content

    def generate_proto(
        self,
        output_proto_model: pydantic.BaseModel,
        output_proto_class: type,
        prompt: str,
        system_instruction: str | None = None,
        skills: list[str] | None = None,
        attachments: list[str] | None = None) -> Any:
        messages = self._build_messages(prompt, system_instruction, skills, attachments)
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=0.2,
            response_format={"type": "json_object"}
        )
        return output_proto_class.model_validate_json(response.choices[0].message.content)

    def _build_messages(self, prompt: str, system_instruction: str | None = None, skills: list[str] | None = None, attachments: list[str] | None = None) -> list[dict]:
        user_parts = []
        if skills:
            skill_text = "\n".join(f"- {skill}" for skill in skills if skill)
            if skill_text:
                user_parts.append(f"Skills:\n{skill_text}")
        if attachments:
            for path in attachments:
                user_parts.append(_attachment_part(path))
        user_parts.append(prompt)

        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": user_parts})
        return messages
