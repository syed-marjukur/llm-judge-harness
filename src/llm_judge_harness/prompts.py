"""Versioned YAML/Jinja2 prompt template loading and canonical SHA-256 hashing."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jinja2
import yaml
from pydantic import BaseModel, ConfigDict

from llm_judge_harness.schemas import JudgeMode


def canonical_json(obj: Any) -> str:
    """Serialize any JSON-compatible object deterministically."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    """Return full lowercase hex SHA-256 digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class PromptTemplateSpec(BaseModel):
    """Schema for versioned YAML prompt template files."""

    model_config = ConfigDict(extra="forbid")

    template_id: str
    version: str
    mode: JudgeMode
    system_prompt: str
    user_template: str


@dataclass(frozen=True)
class LoadedPromptTemplate:
    """Compiled Jinja2 template alongside its source path and canonical hash."""

    spec: PromptTemplateSpec
    source_path: Path
    template_hash: str
    _compiled_user: jinja2.Template

    def render_messages(self, context: dict[str, Any]) -> list[dict[str, str]]:
        """Render system + user chat messages strictly (fails on missing variables)."""
        user_content = self._compiled_user.render(**context).strip()
        return [
            {"role": "system", "content": self.spec.system_prompt.strip()},
            {"role": "user", "content": user_content},
        ]


def compute_template_hash(spec: PromptTemplateSpec) -> str:
    payload = {
        "template_id": spec.template_id,
        "version": spec.version,
        "mode": spec.mode,
        "system_prompt": spec.system_prompt.strip(),
        "user_template": spec.user_template.strip(),
    }
    return sha256_text(canonical_json(payload))


def compute_messages_hash(messages: list[dict[str, str]]) -> str:
    return sha256_text(canonical_json(messages))


class PromptRegistry:
    """Loads all versioned prompt templates under a directory keyed by evaluation mode."""

    def __init__(self, prompts_dir: Path) -> None:
        self.prompts_dir = Path(prompts_dir)
        if not self.prompts_dir.exists():
            raise FileNotFoundError(f"Prompts directory not found: {self.prompts_dir}")
        self._env = jinja2.Environment(
            undefined=jinja2.StrictUndefined,
            autoescape=False,
            keep_trailing_newline=True,
        )
        self._by_mode: dict[JudgeMode, LoadedPromptTemplate] = {}
        self._load_all()

    def _load_all(self) -> None:
        for path in sorted(self.prompts_dir.glob("*.yaml")):
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            spec = PromptTemplateSpec.model_validate(raw)
            if spec.mode in self._by_mode:
                existing = self._by_mode[spec.mode].source_path
                raise ValueError(
                    f"Duplicate prompt template for mode '{spec.mode}': {existing} and {path}"
                )
            compiled = self._env.from_string(spec.user_template)
            template_hash = compute_template_hash(spec)
            self._by_mode[spec.mode] = LoadedPromptTemplate(
                spec=spec,
                source_path=path,
                template_hash=template_hash,
                _compiled_user=compiled,
            )

    def get(self, mode: JudgeMode) -> LoadedPromptTemplate:
        if mode not in self._by_mode:
            raise KeyError(f"No prompt template found for mode '{mode}' in {self.prompts_dir}")
        return self._by_mode[mode]

    def hashes(self) -> dict[str, str]:
        return {mode: tpl.template_hash for mode, tpl in sorted(self._by_mode.items())}

    def versions(self) -> dict[str, str]:
        return {mode: tpl.spec.version for mode, tpl in sorted(self._by_mode.items())}

    def snapshot_to(self, target_dir: Path) -> None:
        """Copy all prompt template YAML files verbatim into a run artifact directory."""
        target_dir.mkdir(parents=True, exist_ok=True)
        for tpl in self._by_mode.values():
            shutil.copy2(tpl.source_path, target_dir / tpl.source_path.name)
