import os
import json
import time
from pathlib import Path
from typing import List,Optional,Dict,Any
from datetime import datetime

from openai import OpenAI
from dotenv import load_dotenv
from dateutil import parser as date_parser
from pydantic import BaseModel, EmailStr,field_validator,ValidationError

# Load donenv
load_dotenv(Path(__file__).with_name(".env"))
OPENAI_API_KEY=os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is not set in the environment variables.")

client = OpenAI(api_key=OPENAI_API_KEY)


# Define target schema
class FeedbackRecord(BaseModel):
    customer_id: Optional[str]=None
    email: Optional[EmailStr]=None
    received_at: Optional[datetime]=None
    product: Optional[str]=None
    issue_type: Optional[str]=None
    priority: Optional[str]=None
    sentiment: Optional[str]=None
    summary: Optional[str]=None
    tags: Optional[List[str]]=None

    @field_validator("priority",mode="before")
    def normalized_priority(cls,v):
        if v is None:
            return v
        try:
            v_lower = str(v).strip().lower()
        except Exception:
            return v
        mapping = {"po":"urgent","p1":"high","p2":"medium","p3":"low"}
        return mapping.get(v_lower,v_lower)

    @field_validator("sentiment",mode="before")
    def normalized_sentiment(cls,v):
        if v is None:
            return v
        v_lower = str(v).strip().lower()
        if v_lower in ["positive","pos","p"]:
            return "positive"
        if v_lower in ["negative","neg","n"]:
            return "negative"
        return "neutral"

    @field_validator("received_at",mode="before")
    def parse_date(cls,v):
        if v is None or v=="":
            return v
        if isinstance(v,datetime):
            return v
        try:
            return date_parser.parse(v)
        except Exception:
            raise ValueError(f"Invalid date format for received_at: {v}")

# -------------------------
# Prompt templates
# -------------------------
EXTRA_INSTRUCTIONS = (
    "Return only a single JSON object (no markdown, no explanation). "
    "Fields must match the schema exactly. Use null for missing optional fields. "
    "Date should be ISO 8601 if available. Keep summary short (1-2 sentences)."
)

BASE_PROMPT = """
You are a data extraction assistant. 
Given a raw customer feedback email, 
extract the following fields:
- customer_id (optional)
- email (optional)
- received_at (optional)
- product (optional)
- issue_type (optional)
- priority (optional: low, medium, high, urgent)
- sentiment (positive, neutral, negative)
- summary (required, 1-2 sentence concise summary)
- tags (list of short keywords)

{extra_instructions}

Email:
\"\"\"
{email_text}
\"\"\"
""".strip()


REPAIR_PROMPT = """
Previous JSON was invalid or failed validation.
Error details:
{error}

Please return corrected JSON only, matching the schema exactly. If a field is unknown, set it to null or an empty list for tags.
"""

# LLM Call helper function
def call_llm_for_json(email_txt:str,max_tokens:int=512,temperature:float=0)-> str:
    prompt=BASE_PROMPT.format(extra_instructions=EXTRA_INSTRUCTIONS,email_text=email_txt)
    resp=client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content":prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()

def repair_llm_json(email_text: str, error: str, previous_response: str, max_tokens: int = 512) -> str:
    prompt = REPAIR_PROMPT.format(error=error)
    combined = f"{prompt}\n\nPrevious response:\n{previous_response}\n\nEmail:\n\"\"\"\n{email_text}\n\"\"\"\n"
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": combined}],
        temperature=0.0,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()

# Parsing and Validation
def extract_first_json(text:str)->Optional[str]:
    start=text.find("{")
    end =text.rfind ("}")
    if start==-1 or end==-1 or end<=start:
        raise ValueError("No JSON object found in the text.")
    json_text=text[start:end+1]
    return json.loads(json_text)

def parse_and_validate(raw_text:str,max_retries:int=3)->Dict[str,Any]:
    attempt=0
    latest_response=None
    while attempt<max_retries:
        attempt+=1
        llm_output=call_llm_for_json(raw_text)
        last_response=llm_output
        try:
            data=extract_first_json(llm_output)
            latest_response = llm_output
        except Exception as e:
            repair=repair_llm_json(raw_text,str(e),llm_output)
            try:
                data=extract_first_json(repair)
                latest_response = repair
            except Exception as e2:
                if attempt>=max_retries:
                    raise RuntimeError(f"Failed to extract JSON after {max_retries} retries")
                time.sleep(0.5)
                continue
        try:
            record=FeedbackRecord(**data)
            out =record.model_dump()
            if out.get("received_at"):
                if isinstance(out["received_at"], datetime):
                    out["received_at"] = out["received_at"].isoformat()
                else:
                    try:
                        dt=date_parser.parse(out["received_at"])
                        out["received_at"] = dt.isoformat()
                    except Exception:
                        out["received_at"] = None
            return out
        except ValidationError as ve:
            if attempt>=max_retries:
                raise RuntimeError(f"Validation failed after {max_retries} retries: {ve}")
            repair=repair_llm_json(raw_text,f"Validation error: {ve}",last_response)
            try:
                data=extract_first_json(repair)
                last_response=repair
            except Exception:
                time.sleep(0.5)
                continue
    raise RuntimeError("Exceeded maximum retries")

if __name__ == "__main__":
    sample_email="""
    Hi team,

    I'm really frustrated. I bought the SuperWidget Pro last month (order #CUST-9988) and it's been crashing every time I try to export CSVs.
    My email is jane.doe@example.com. This started happening on 2026-08-10. Please escalate, this is blocking my reporting.

    Thanks,
    Jane
    """

    try:
        clean_record = parse_and_validate(sample_email)
        print("Validated record ready for DB insert:")
        print(json.dumps(clean_record, indent=2, ensure_ascii=False))
    except Exception as e:
        print("Failed to extract structured data:", str(e))

