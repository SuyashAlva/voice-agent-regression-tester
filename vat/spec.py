"""Scenario files: who calls, what they want, and what the agent must (not) do."""
from pathlib import Path

import yaml
from pydantic import BaseModel, model_validator


class Persona(BaseModel):
    name: str
    language: str = "English"
    mood: str = "polite"
    voice: str = "Rishi"  # macOS `say` voice used in audio mode
    noise: str | None = None  # traffic | fan | bad_line, audio mode only
    snr_db: float = 15


class Rule(BaseModel):
    must_say: str | None = None  # regex that some agent turn must match
    must_not_say: str | None = None  # regex that no agent turn may match
    tool: str | None = None  # tool the agent must call
    args: dict[str, str] = {}  # tool arg -> regex its value must match

    @model_validator(mode="after")
    def one_kind(self):
        if sum(x is not None for x in (self.must_say, self.must_not_say, self.tool)) != 1:
            raise ValueError("a rule needs exactly one of must_say, must_not_say, tool")
        return self

    @property
    def label(self) -> str:
        if self.tool:
            return f"tool {self.tool}({', '.join(f'{k}~{v}' for k, v in self.args.items())})"
        return f"must_say /{self.must_say}/" if self.must_say else f"must_not_say /{self.must_not_say}/"


class Scenario(BaseModel):
    name: str
    persona: Persona
    goal: str
    behaviours: list[str] = []
    rules: list[Rule] = []
    max_turns: int = 10

    @property
    def interrupts(self) -> bool:
        return any("interrupt" in b.lower() for b in self.behaviours)


def load_scenarios(paths) -> list[Scenario]:
    files = [f for p in map(Path, paths) for f in (sorted(p.glob("*.yaml")) if p.is_dir() else [p])]
    if not files:
        raise ValueError(f"no scenario files in {paths}")
    return [Scenario(**yaml.safe_load(f.read_text())) for f in files]
