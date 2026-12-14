"""Builds chunk records; splitting is done locally with LangChain's RecursiveCharacterTextSplitter."""
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter


class Splitter:
    """Splits long text into sentence-sized pieces."""

    METHOD = "recursive_sentence"

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=100,
            chunk_overlap=0,
            is_separator_regex=True,
            length_function=len,
            keep_separator="end",
            strip_whitespace=True,
            separators=[
                r"\. ",           # period + space
                r"\.\n\n",        # period + blank line
                r"\.\n",          # period + newline
                r"\n(?=[A-Z])",   # newline followed by a capital letter (new)
            ],
        )

    def split(self, text: str) -> tuple[str, list[str]]:
        """Returns (method name, chunks)."""
        return self.METHOD, self.text_splitter.split_text(text)


def create_paragraphs(line):
    text = line.replace("\r\n", "\n")
    return re.split(r"\n\s*\n+", text)


class SplitterBase:
    @staticmethod
    def chunk_record(i, j, text, item, headings, split_method, tokens):
        return {
            "tokens": tokens,
            "chunk_id": f"{i}-{j}-{item.self_ref}",
            "chunk": text,
            "headings": headings[0],
            "split_method": split_method
        }


class SplitterWithString(SplitterBase):
    @classmethod
    def chunk_record(cls, i, j, text, item, headings, split_method, tokens):
        chunk = super().chunk_record(i, j, text, item, headings, split_method, tokens)
        text = f"{headings[0]}\n{text}"
        return chunk, text

    @classmethod
    def build_chunks(cls, pieces, i, j, item, headings, tokenizer, split_method):
        chunks_and_texts = []
        for piece in pieces:
            if not piece: continue
            chunks_and_texts.append(cls.chunk_record(
                i, j, piece, item, headings,
                split_method, tokenizer.count_tokens(piece)
            ))
        return chunks_and_texts
