from fastapi.testclient import TestClient

from policy_qa.main import app
from policy_qa.schemas import AskResponse, Citation


class FakeSuccessService:
    def answer(self, question: str) -> AskResponse:
        return AskResponse(
            question=question,
            answered=True,
            answer="Employees receive 10 working days of paternity leave.",
            citations=[
                Citation(
                    doc_id="08_parental_leave_policy",
                    section="2",
                    quote="Fathers and partners receive 10 working days of paternity leave at full pay.",
                )
            ],
        )


class FakeFailingService:
    def answer(self, question: str) -> AskResponse:
        raise RuntimeError("Groq down")


def test_health_returns_ok():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_ask_validation_error_format():
    invalid_payloads = [
        {"question": "   "},
        {},
        {"question": "a" * 1001},
    ]
    with TestClient(app) as client:
        for payload in invalid_payloads:
            response = client.post("/ask", json=payload)
            assert response.status_code == 422
            body = response.json()
            assert "error" in body
            assert "detail" not in body


def test_ask_success_contract():
    with TestClient(app) as client:
        app.state.qa_service = FakeSuccessService()
        response = client.post("/ask", json={"question": "  How much paternity leave?  "})
        assert response.status_code == 200
        assert response.json() == {
            "question": "  How much paternity leave?  ",
            "answered": True,
            "answer": "Employees receive 10 working days of paternity leave.",
            "citations": [
                {
                    "doc_id": "08_parental_leave_policy",
                    "section": "2",
                    "quote": "Fathers and partners receive 10 working days of paternity leave at full pay.",
                }
            ],
        }


def test_ask_internal_error_returns_500():
    with TestClient(app, raise_server_exceptions=False) as client:
        app.state.qa_service = FakeFailingService()
        response = client.post("/ask", json={"question": "How much paternity leave?"})
        assert response.status_code == 500
        body = response.json()
        assert "error" in body
        assert "detail" not in body