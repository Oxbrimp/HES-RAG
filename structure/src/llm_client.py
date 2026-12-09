from openai import OpenAI
import os

MODELS = {
    "mistral": {
        "api_key": os.environ['MISTRAL_API_KEY'],
        "base_url": "https://api.mistral.ai/v1",
        "model": "mistral-small-latest"
    },
    "openrouter": {
        "api_key": os.environ['OPENRTR_API_KEY'],
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openrouter/free"
    },
    "groq": {
        "api_key": os.environ['GROQ_API_KEY'],
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-20b"
    },
    "local": {
        "api_key": os.environ['LOCAL_API_KEY'],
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

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=5
        )

    def generate(self, prompt):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response.choices[0].message.content