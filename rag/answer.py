"""Answers a question from the retrieved chunks, as a Pydantic object with citations."""
from pydantic import BaseModel, Field

from rag.chunking import Chunk

MODEL = "gpt-5-mini"  # was: "claude-haiku-5-5"

SYSTEM = """אתה עונה על שאלות של לקוחות חברת הרכב "אופק רכב".
ענה רק על סמך הקטעים שבתוך <chunk>. אל תשתמש בידע כללי.
לכל טענה בתשובה, הוסף ציטוט: מזהה הקטע וציטוט מדויק מתוכו, מילה במילה.
אם הקטעים לא מספיקים כדי לענות, החזר insufficient_context=true, בלי ציטוטים.
ענה בעברית, במשפטים קצרים."""


class Citation(BaseModel):
    chunk_id: str = Field(description="The chunk id, exactly as it appears in <chunk id=...>")
    quote: str = Field(description="An exact quote from that chunk, word for word")


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    insufficient_context: bool


def build_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f'<chunk id="{c.id}">\n{c.text}\n</chunk>' for c in chunks)


def ask(question: str, chunks: list[Chunk], client=None) -> tuple[Answer, object]:
    """Returns the parsed Answer and the token usage. Needs OPENAI_API_KEY in the environment (or in .env)."""
    if client is None:
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv()  # reads OPENAI_API_KEY from a .env file next to the project, if there is one
        client = OpenAI()
    response = client.responses.parse(
        model=MODEL,
        max_output_tokens=4000,
        instructions=SYSTEM,
        input=[{"role": "user", "content": f"{build_context(chunks)}\n\nשאלה: {question}"}],
        text_format=Answer,
    )
    return response.output_parsed, response.usage


def verify_citations(answer: Answer, chunks: list[Chunk]) -> list[Citation]:
    """TODO (step 5): return the citations that are NOT backed by the chunks.

    A citation is bad if its chunk_id is not one of the chunks we sent,
    or if its quote does not appear in that chunk's text.
    An empty list means every citation checks out.
    """
    def normalize(text: str) -> str:
        # מאחדים כל רצף של רווחים, טאבים ושורות חדשות לרווח אחד.
        # המודל מחזיר לרוב ציטוט בשורה אחת, גם כשבקטע המקורי הטקסט נשבר לכמה שורות,
        # ולא היינו רוצים לפסול ציטוט נכון רק בגלל הבדל ברווחים.
        return " ".join(text.split())

    by_id = {c.id: normalize(c.text) for c in chunks}  # מילון: מזהה קטע -> הטקסט המנורמל שלו (רק הקטעים שנשלחו)
    bad = []                                           # כאן נאסוף את הציטוטים הפסולים
    for citation in answer.citations:                  # עוברים על כל ציטוט שהמודל החזיר
        chunk_text = by_id.get(citation.chunk_id)      # הטקסט של הקטע שהציטוט מפנה אליו, או None
        quote = normalize(citation.quote)              # הציטוט, אחרי אותו נרמול רווחים
        if chunk_text is None:                         # הציטוט מפנה לקטע שלא נשלח למודל: פסול
            bad.append(citation)
        elif not quote or quote not in chunk_text:     # ציטוט ריק, או שלא מופיע מילה במילה בקטע: פסול
            bad.append(citation)
    return bad                                         # רשימה ריקה = כל הציטוטים אומתו
