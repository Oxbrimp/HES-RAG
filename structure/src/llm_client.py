from openai import OpenAI
import os

MODELS = {
    "mistral": {
        "api_key": os.environ.get('MISTRAL_API_KEY', ''),
        "base_url": "https://api.mistral.ai/v1",
        "model": "mistral-small-latest"
    },
    "openrouter": {
        "api_key": os.environ.get('OPENRTR_API_KEY', ''),
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openrouter/free"
    },
    "groq": {
        "api_key": os.environ.get('GROQ_API_KEY', ''),
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-20b"
    },
    "local": {
        "api_key": os.environ.get('LOCAL_API_KEY', ''),
        "base_url": "http://127.0.0.1:8889/v1",
        "model": "unsloth/Qwen3-14B-GGUF:UD-Q4_K_XL"
    }
}

class LLMClient:

    def __init__(
        self,
        api_key,
        base_url,
        model
    ):
        self.model = model
        self.base_url = base_url
        self.max_retries = 5

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=self.max_retries
        )

    def generate(self, prompt):
        text, _ = self.generate_with_metadata(prompt)
        return text

    def generate_with_metadata(self, prompt):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        choice = response.choices[0]
        usage = getattr(response, "usage", None)
        metadata = {
            "requested_model": self.model,
            "returned_model": getattr(response, "model", None),
            "response_id": getattr(response, "id", None),
            "system_fingerprint": getattr(response, "system_fingerprint", None),
            "finish_reason": getattr(choice, "finish_reason", None),
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            } if usage is not None else None,
            "base_url": self.base_url,
            "max_retries": self.max_retries,
            "generation_parameters": {
                "stream": False,
                "temperature": "provider_default (not sent)",
                "max_tokens": "provider_default (not sent)",
                "top_p": "provider_default (not sent)",
            },
        }
        return choice.message.content or "", metadata
