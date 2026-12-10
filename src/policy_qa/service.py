from policy_qa.generator import PolicyGenerator
from policy_qa.retriever import PolicyRetriever
from policy_qa.schemas import AskResponse


class PolicyQAService:
    def __init__(
        self,
        retriever: PolicyRetriever,
        generator: PolicyGenerator,
        top_k: int = 7,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k

    def answer(self, question: str) -> AskResponse:
        chunks = self.retriever.search(question, top_k=self.top_k)
        return self.generator.generate(question=question, chunks=chunks)