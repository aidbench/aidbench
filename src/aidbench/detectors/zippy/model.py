"""thinkst-zippy's LZMA chunk scorer, chunked and summed as its `run_on_text_chunked` does."""

from zippy.zippy import CompressionEngine, Zippy, clean_text


class Scorer:
    def __init__(self, preset: int, chunk_size: int) -> None:
        self.zippy = Zippy(CompressionEngine.LZMA, preset=preset)
        self.chunk_size = chunk_size

    def score(self, text: str) -> float:
        """The chunks' signed confidences weighted by chunk length; above 0 is AI."""
        contents = clean_text(text)
        if not contents:
            return 0.0  # upstream divides by zero here
        return sum(self.signed(c) * (len(c) / len(contents)) for c in self.chunks(contents))

    def signed(self, chunk: str) -> float:
        scored = self.zippy.detector.score_text(chunk)
        if scored is None:
            raise ValueError("zippy: the prelude did not load")  # its ratio is 0
        verdict, confidence = scored
        return confidence if verdict == "AI" else -confidence

    def chunks(self, contents: str) -> list[str]:
        """Upstream's split at spaces into chunks of at most `chunk_size` chars, as written."""
        start, end, chunks = 0, 0, []
        while start + self.chunk_size < len(contents) and end != -1:
            end = contents.rfind(" ", start, start + self.chunk_size + 1)
            chunks.append(contents[start:end])
            start = end + 1
        chunks.append(contents[start:])
        return chunks
