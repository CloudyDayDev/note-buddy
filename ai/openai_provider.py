import json
import os
from typing import Dict, Any, Optional
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class OpenAIProvider:
    """OpenAI-based LLM provider for generating summaries."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-3.5-turbo"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        
        if not self.api_key:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        self.client = OpenAI(api_key=self.api_key)
    
    def generate_summary_from_conversation(self, conversation: str, source_url: str = "") -> Dict[str, Any]:
        """
        Generate an extractive summary from a conversation.
        
        Args:
            conversation: The full conversation text
            source_url: Optional URL of the original conversation
            
        Returns:
            Dictionary with summary, action_items, decisions, tags, references
        """
        
        system_prompt = """You are a helpful assistant that extracts important information from conversations. 
Your task is to analyze the conversation and extract:
- A concise summary (max 3 sentences)
- Action items (if any)
- Key decisions made (if any)
- Suggested tags (3 or fewer words each, max 5 tags)
- Important references (URLs, timestamps, etc.)

Return your response as a JSON object with these exact keys:
- "summary": string (max 3 sentences)
- "action_items": array of strings
- "decisions": array of strings  
- "tags": array of strings
- "references": array of strings

If no data is found for a field, return an empty array or empty string. Focus on actionable information and key decisions."""

        user_prompt = f"""Please analyze this conversation and extract the important information:

{conversation}

{f"Source URL: {source_url}" if source_url else ""}

Return the analysis as JSON following the specified format."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=1000
            )
            
            content = response.choices[0].message.content.strip()
            
            # Try to parse as JSON
            try:
                result = json.loads(content)
                
                # Validate required keys
                required_keys = ["summary", "action_items", "decisions", "tags", "references"]
                for key in required_keys:
                    if key not in result:
                        result[key] = [] if key != "summary" else ""
                
                return result
                
            except json.JSONDecodeError:
                # Fallback if JSON parsing fails
                return {
                    "summary": content[:500] + "..." if len(content) > 500 else content,
                    "action_items": [],
                    "decisions": [],
                    "tags": ["conversation"],
                    "references": [source_url] if source_url else []
                }
                
        except Exception as e:
            raise Exception(f"Failed to generate summary: {str(e)}")
    
    def rewrite_summary(self, original_summary: str, instruction: str) -> str:
        """
        Rewrite an existing summary with specific instructions.
        
        Args:
            original_summary: The existing summary text
            instruction: How to rewrite it (e.g., "make more concise", "add more detail")
            
        Returns:
            Rewritten summary text
        """
        
        system_prompt = """You are a helpful assistant that rewrites text summaries according to user instructions. 
Keep the core information but adjust the style, length, or focus as requested."""

        user_prompt = f"""Please rewrite this summary according to the instruction:

Original summary:
{original_summary}

Instruction: {instruction}

Return only the rewritten summary, no additional text."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=500
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            raise Exception(f"Failed to rewrite summary: {str(e)}")


def generate_summary_from_conversation(conversation: str, source_url: str = "") -> Dict[str, Any]:
    """
    Generate summary from conversation using the configured LLM provider.
    This is a convenience function that uses OpenAI by default.
    """
    try:
        provider = OpenAIProvider()
        return provider.generate_summary_from_conversation(conversation, source_url)
    except ValueError:
        # If no API key is configured, return a basic extracted summary
        return {
            "summary": f"Conversation summary (length: {len(conversation)} characters)",
            "action_items": [],
            "decisions": [],
            "tags": ["conversation"],
            "references": [source_url] if source_url else []
        }