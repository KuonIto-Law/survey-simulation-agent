import os
from pathlib import Path


class Config:
    def __init__(
        self,
        model: str = "claude-opus-4-7",
        max_tokens: int = 8192,
        num_personas: int = 8,
        seed: int = 42,
        output_dir: str = "results",
    ):
        self.anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")
        self.model = model
        self.max_tokens = max_tokens
        self.num_personas = num_personas
        self.seed = seed
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
