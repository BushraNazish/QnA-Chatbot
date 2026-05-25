import os
import logging
from typing import Tuple
from fastapi import HTTPException

import openai
from vertexai.generative_models import GenerativeModel

logger = logging.getLogger(__name__)

class LLMRegistry:
    def __init__(self):
        # User defined Active Models
        self.openai_models = {
            "gpt-5.4": "gpt-5.4",
            "gpt-5.4-mini": "gpt-5.4-mini",
            "gpt-5.4-nano": "gpt-5.4-nano",
            "gpt-4o": "gpt-4o",
            "gpt-4o-mini": "gpt-4o-mini",
            "o1": "o1",
            "o1-mini": "o1-mini",
            "o3-mini": "o3-mini"
        }

        self.gemini_models = {
            "gemini-3.1-pro": "gemini-3.1-pro-preview",          
            "gemini-3.1-flash-lite": "gemini-3.1-flash-lite-preview", 
            "gemini-3-deep-think": "gemini-3-deep-think",         
            "gemini-3-flash": "gemini-3-flash-preview",           
            "gemini-2.5-pro": "gemini-2.5-pro",                   
            "gemini-2.5-flash": "gemini-2.5-flash",               
            "gemini-2.5-flash-lite": "gemini-2.5-flash-lite",     
            "gemini-3.1-flash-live": "gemini-3.1-flash-live-preview",
            "gemini-3.1-flash-image": "gemini-3.1-flash-image-preview", 
            "gemini-embedding-2": "gemini-embedding-2-preview"  
        }
        
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))

    def _estimate_cost(self, provider: str, input_chars: int, output_chars: int) -> float:
        """
        Rough heuristic for cost if exact token tracking isn't hooked up deeply.
        Assume 4 chars = 1 token.
        """
        in_tokens = input_chars / 4.0
        out_tokens = output_chars / 4.0
        
        if provider == "openai":
            return (in_tokens * 0.0000025) + (out_tokens * 0.00001)
        elif provider == "google":
            return (in_tokens * 0.000000075) + (out_tokens * 0.0000003)
        return 0.0

    def generate(self, provider: str, model_name: str, system_prompt: str, user_prompt: str) -> Tuple[str, float]:
        """
        Executes Q&A generation via the chosen provider, applying Hard 500 Failure logic.
        
        Returns:
            (answer_text, estimated_cost_usd)
        """
        logger.info(f"[LLM Generation] Routing request to Service: '{provider}', Requested Model: '{model_name}'")
        
        try:
            if provider == "openai":
                return self._generate_openai(model_name, system_prompt, user_prompt)
            elif provider == "google":
                return self._generate_gemini(model_name, system_prompt, user_prompt)
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported generation provider: {provider}")
                
        except Exception as e:
            # Hard strict failure as per user requirement (No failover fallback logic)
            logger.error(f"[LLM Generation] FATAL ERROR during generation with {model_name}: {str(e)}")
            raise HTTPException(status_code=500, detail=f"LLM Generation Failed on provider '{provider}': {str(e)}")

    def _generate_openai(self, model_name: str, system_prompt: str, user_prompt: str) -> Tuple[str, float]:
        # Validate model selection
        if model_name not in self.openai_models:
            raise ValueError(f"Model '{model_name}' is not an active mapped OpenAI model.")
            
        mapped_model = self.openai_models[model_name]
        logger.info(f"[LLM Generation] Executing mapped OpenAI model ({mapped_model})")
        
        response = self.openai_client.chat.completions.create(
            model=mapped_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3
        )
        
        answer = response.choices[0].message.content
        
        # Calculate cost
        in_tokens = response.usage.prompt_tokens if response.usage else len(system_prompt + user_prompt) // 4
        out_tokens = response.usage.completion_tokens if response.usage else len(answer) // 4
        cost = (in_tokens * 0.00000015) + (out_tokens * 0.0000006)
        
        logger.info(f"[LLM Generation] OpenAI call successful. Tokens: {in_tokens} in / {out_tokens} out")
        return answer, cost

    def _generate_gemini(self, model_name: str, system_prompt: str, user_prompt: str) -> Tuple[str, float]:
        # Validate model selection
        if model_name not in self.gemini_models:
            raise ValueError(f"Model '{model_name}' is not an active mapped Gemini model.")
            
        mapped_model = self.gemini_models[model_name]
        logger.info(f"[LLM Generation] Executing mapped Google model ({mapped_model})")
        
        model = GenerativeModel(
            model_name=mapped_model,
            system_instruction=[system_prompt]
        )
        
        response = model.generate_content(
            user_prompt,
            generation_config={"temperature": 0.3}
        )
        answer = response.text
        
        try:
            in_tokens = response.usage_metadata.prompt_token_count
            out_tokens = response.usage_metadata.candidates_token_count
            cost = (in_tokens * 0.000000075) + (out_tokens * 0.0000003)
        except AttributeError:
            cost = self._estimate_cost("google", len(system_prompt + user_prompt), len(answer))
            
        logger.info(f"[LLM Generation] Vertex call successful. Cost estimated: ${cost:.6f}")
        return answer, cast_float_to_non_negative(cost)

def cast_float_to_non_negative(val: float) -> float:
    return val if val > 0 else 0.0
