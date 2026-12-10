import re
from dataclasses import dataclass
from pathlib import Path

SECTION_PATTERN = re.compile(r"^##\s+(\d+)\.\s+(.+)$", flags=re.MULTILINE)


@dataclass
class PolicyChunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    section_title: str
    raw_text: str
    embedding_text: str


def ingest_policies(policies_dir: str | Path) -> list[PolicyChunk]:
    chunks: list[PolicyChunk] = []
    policy_files = sorted(Path(policies_dir).glob("*.md"))

    for file_path in policy_files:
        doc_id = file_path.stem
        content = file_path.read_text(encoding="utf-8")

        # Extract the top-level '# Title' line
        doc_title = doc_id
        for line in content.splitlines():
            if line.startswith("# ") and not line.startswith("## "):
                doc_title = line[2:].strip()
                break

        matches = list(SECTION_PATTERN.finditer(content))
        for i, match in enumerate(matches):
            section = match.group(1).strip()
            section_title = match.group(2).strip()

            body_start = match.end()
            body_end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
            raw_text = content[body_start:body_end].strip()

            embedding_text = f"{doc_title} > {section}. {section_title}\n{raw_text}"
            chunk_id = f"{doc_id}#{section}"

            chunks.append(
                PolicyChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    doc_title=doc_title,
                    section=section,
                    section_title=section_title,
                    raw_text=raw_text,
                    embedding_text=embedding_text,
                )
            )

    return chunks


if __name__ == "__main__":
    from policy_qa.config import settings

    all_chunks = ingest_policies(settings.policies_dir)
    print(f"Total chunks ingested: {len(all_chunks)}")