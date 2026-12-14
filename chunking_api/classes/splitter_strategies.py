"""Builds chunk records; splitting is done locally with LangChain's RecursiveCharacterTextSplitter."""
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter


class Splitter:
    """Splits long text into sentence-sized pieces."""

    METHOD = "recursive_sentence"
    DEFAULT_SEPARATORS = [
        r"\. ",           # period + space
        r"\.\n\n",        # period + blank line
        r"\.\n",          # period + newline
        r"\n(?=[A-Z])",   # newline followed by a capital letter (new)
    ]

    def __init__(self, chunk_size: int = 100, chunk_overlap: int = 0,
                 separators: list[str] | None = None, is_separator_regex: bool = True,
                 keep_separator: bool | str = "end", strip_whitespace: bool = True):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            # the default separators are regexes, whatever is_separator_regex says
            is_separator_regex=is_separator_regex or separators is None,
            length_function=len,
            keep_separator=keep_separator,
            strip_whitespace=strip_whitespace,
            separators=separators if separators is not None else self.DEFAULT_SEPARATORS,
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
