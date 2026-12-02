"""Splits documents into chunks. Each chunk keeps its own text and a copy of the document's metadata."""
from dataclasses import dataclass

from rag.loader import Doc


@dataclass
class Chunk:
    id: str            # "<doc id>#<number>", e.g. "of-210-city#2"
    doc_id: str
    text: str          # the original text, exactly as it will be shown to the model
    meta: dict


def chunk_fixed(doc: Doc, size: int = 350, overlap: int = 50) -> list[Chunk]:
    """Baseline: cut every `size` characters, with `overlap` characters repeated between neighbours."""
    chunks = []
    step = size - overlap
    for start in range(0, max(len(doc.text), 1), step):
        piece = doc.text[start:start + size]
        if piece.strip():
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, piece, dict(doc.meta)))
        if start + size >= len(doc.text):
            break
    return chunks


def chunk_by_headings(doc: Doc) -> list[Chunk]:
    """one chunk per "## " section.

    - Every chunk starts with a heading path line: "<document title> › <section heading>".
      The text before the first "## " goes in a chunk whose path line is just the title.
    - Skip the "# " title line itself (the path line already carries the title).
    - Keep each section whole, so a table stays together with its header row.
    - Copy the document metadata and add meta["section"] = the section heading.
    - Ids: f"{doc.id}#{n}", numbered from 0.
    """
    chunks = []      
    heading = None   
    lines = []      
    def flush():
        """סוגרת את הסעיף הנוכחי: הופכת את השורות שנאספו לקטע אחד ומוסיפה אותו לרשימה."""
        body = "\n".join(lines).strip()          # מחברים את השורות לטקסט אחד ומורידים רווחים בקצוות
        if not body:                             # סעיף ריק (כותרת בלי תוכן): לא יוצרים קטע
            return
        # שורת הנתיב: רק שם המסמך להקדמה, או "שם המסמך › כותרת הסעיף" לכל סעיף
        path = doc.title if heading is None else f"{doc.title} › {heading}"
        meta = dict(doc.meta)                    # עותק של המטא־דאטה, כדי שלכל קטע יהיה מילון משלו
        meta["section"] = heading                # מוסיפים את שם הסעיף למטא־דאטה
        # המזהה הוא "<שם הקובץ>#<מספר>", והמספור מתחיל מ־0 (len(chunks) הוא מספר הקטעים שכבר נוצרו)
        chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, path + "\n\n" + body, meta))

    for line in doc.text.splitlines():           # עוברים על המסמך שורה אחרי שורה
        if line.startswith("# "):                # כותרת המסמך: מדלגים, כי היא כבר בשורת הנתיב
            continue
        elif line.startswith("## "):             # כותרת סעיף חדש:
            flush()                              #   סוגרים את הסעיף הקודם
            heading = line[3:].strip()           #   שומרים את הכותרת החדשה (הטקסט אחרי "## ")
            lines = []                           #   מתחילים לאסוף שורות מחדש
        else:                                    # כל שורה אחרת (טקסט, שורת טבלה, שורה ריקה)
            lines.append(line)                   #   שייכת לסעיף הנוכחי

    flush()                                      # סוגרים את הסעיף האחרון, שאחריו אין "## " שיסגור אותו
    return chunks
