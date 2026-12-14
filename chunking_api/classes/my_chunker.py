import os
from pathlib import Path

from docling.chunking import HybridChunker
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

from classes.splitter_strategies import create_paragraphs, Splitter, SplitterWithString


class DoclingConverter:
    def __init__(self, pdf):
        pdf_path = Path(pdf)
        if not pdf_path.is_file(): raise FileNotFoundError(pdf_path)
        options = PdfPipelineOptions()
        options.do_ocr = False
        options.do_table_structure = True
        options.generate_page_images = False

        converter = DocumentConverter(format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options)
        })
        self.result = converter.convert(pdf_path)

        if self.result.status != ConversionStatus.SUCCESS:
            raise RuntimeError(f"PDF conversion failed: {self.result.status}")

class DoclingChunker:
    def __init__(self):
        #our_model = "sentence-transformers/all-MiniLM-L6-v2"
        our_model = "nomic-ai/nomic-embed-text-v1"
        self.tokenizer = HuggingFaceTokenizer.from_pretrained(
            model_name=our_model, max_tokens=8192
        )
        self.chunker = HybridChunker(
            tokenizer=self.tokenizer,
            #Whether to merge undersized chunks sharing same relevant metadata
            merge_peers=True, repeat_table_header=True
        )
    def count_tokens(self, text):
        return self.tokenizer.count_tokens(text)


class DoclingItemsIterator:
    MAX_TOKENS_LIMIT = 50

    def __init__(self, tokenizer, splitter: Splitter):
        self.splitter = splitter
        self.chunks = []
        self.texts = []
        self.tokenizer = tokenizer
        self.headings = None

    def validate_items_vs_lines(self, chunk):
        lines = chunk.text.splitlines()
        n_lines, n_items = len(lines), len(chunk.meta.doc_items)
        if n_lines != n_items: raise RuntimeError("Chunk lines and items mismatch")
        return chunk.meta.headings, lines

    def gather_item_info(self, item, line, chunk):
        label = str(item.label)
        n_tokens = self.tokenizer.count_tokens(line)
        print(f"{type(item).__name__}-{label}-{item.self_ref} heading:{self.headings}")
        print(f"{n_tokens} {len(chunk.text)} {chunk.text}")
        return label, n_tokens


    def run(self, i, chunk):
        self.headings, lines = self.validate_items_vs_lines(chunk)
        for j, item in enumerate(chunk.meta.doc_items):
            label, n_tokens = self.gather_item_info(item, lines[j], chunk)
            match label:
                case 'table':
                    self.handle_table(lines[j], i, j, item)
                case 'text':
                    self.handle_text(n_tokens, chunk, item, lines[j], i, j)
                case _: continue

    def handle_text(self, n_tokens, chunk, item, line, i, j):
        if n_tokens <= self.MAX_TOKENS_LIMIT:
            self._add_to_chunks([SplitterWithString.chunk_record(
                i, j, chunk.text, item, self.headings, None, n_tokens
            )]); return
        for paragraph in create_paragraphs(line):
            paragraph = paragraph.strip()
            if not paragraph: continue
            self._add_split(paragraph, i, j, item)

    def handle_table(self, line, i, j, item):
        self._add_split(line, i, j, item)

    def _add_split(self, text, i, j, item):
        method, pieces = self.splitter.split(text)
        self._add_to_chunks(SplitterWithString.build_chunks(
            pieces, i, j, item, self.headings, self.tokenizer, method
        ))

    def _add_to_chunks(self, records: list[tuple]):
        self.chunks.extend(chunk for chunk, _ in records)
        self.texts.extend(text for _, text in records)
