from pydantic import BaseModel, field_validator

class AskRequest(BaseModel):
    question:str

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question cannot be empty or whitespace only")
        if len(value) > 1000:
            raise ValueError("Question is too long. Maximum length is 1000 characters.")
        return value


class Citation(BaseModel):
    doc_id:str
    section: str
    quote: str
    

class AskResponse(BaseModel):
    question: str
    answered: bool
    answer: str
    citations: list[Citation]
   
class HealthResponse(BaseModel):
    status: str = "ok"
    
    
    