import json
import os
import pickle
from pathlib import Path

from dotenv import load_dotenv
from litellm import completion
from tqdm.notebook import tqdm

load_dotenv(override=True)

MODEL = os.environ.get("OLLAMA_MODEL", "ollama/llama3.2")
OLLAMA_API_BASE = os.environ.get("OLLAMA_API_BASE", "http://localhost:11434")
BATCHES_FOLDER = "batches"
OUTPUT_FOLDER = "output"
state = Path("batches.pkl")

SYSTEM_PROMPT = """Create a concise description of a product. Respond only in this format. Do not include part numbers.
Title: Rewritten short precise title
Category: eg Electronics
Brand: Brand name
Description: 1 sentence description
Details: 1 sentence on features"""


def _messages_for(text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]


def _summarize(text: str) -> str:
    response = completion(messages=_messages_for(text), model=MODEL, api_base=OLLAMA_API_BASE)
    return response.choices[0].message.content


class Batch:
    BATCH_SIZE = 1_000

    batches = []

    def __init__(self, items, start, end, lite):
        self.items = items
        self.start = start
        self.end = end
        self.filename = f"{start}_{end}.jsonl"
        self.done = False
        folder = Path("lite") if lite else Path("full")
        self.batches = folder / BATCHES_FOLDER
        self.output = folder / OUTPUT_FOLDER
        self.batches.mkdir(parents=True, exist_ok=True)
        self.output.mkdir(parents=True, exist_ok=True)

    @property
    def output_file(self) -> Path:
        return self.output / self.filename

    def make_jsonl(self, item):
        """Input manifest line (optional); processing uses items directly."""
        line = {"custom_id": str(item.id), "input": item.full}
        return json.dumps(line)

    def make_file(self):
        batch_file = self.batches / self.filename
        with batch_file.open("w", encoding="utf-8") as f:
            for item in self.items[self.start : self.end]:
                f.write(self.make_jsonl(item))
                f.write("\n")

    def _load_completed_from_disk(self) -> dict[int, str]:
        completed: dict[int, str] = {}
        if not self.output_file.exists():
            return completed
        with self.output_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                item_id = int(row.get("custom_id", row["id"]))
                if "summary" in row:
                    completed[item_id] = row["summary"]
                else:
                    completed[item_id] = row["response"]["body"]["choices"][0]["message"]["content"]
        return completed

    def process(self):
        completed = self._load_completed_from_disk()
        slice_items = self.items[self.start : self.end]

        with self.output_file.open("a", encoding="utf-8") as f:
            for item in tqdm(slice_items, desc=self.filename):
                if item.id in completed:
                    item.summary = completed[item.id]
                    continue
                if item.summary:
                    continue
                summary = _summarize(item.full)
                item.summary = summary
                f.write(json.dumps({"custom_id": str(item.id), "summary": summary}))
                f.write("\n")
                f.flush()
                completed[item.id] = summary

        self.done = all(self.items[i].summary for i in range(self.start, self.end))

    def apply_output(self):
        for item_id, summary in self._load_completed_from_disk().items():
            self.items[item_id].summary = summary
        self.done = all(self.items[i].summary for i in range(self.start, self.end))

    @classmethod
    def create(cls, items, lite):
        cls.batches = []
        for start in range(0, len(items), cls.BATCH_SIZE):
            end = min(start + cls.BATCH_SIZE, len(items))
            batch = Batch(items, start, end, lite)
            cls.batches.append(batch)
        print(f"Created {len(cls.batches)} batches")

    @classmethod
    def run(cls):
        for batch in cls.batches:
            if not batch.done:
                batch.process()
        print(f"Processed {len(cls.batches)} batches (Ollama: {MODEL})")

    @classmethod
    def fetch(cls):
        for batch in tqdm(cls.batches):
            if not batch.done:
                batch.apply_output()
        finished = [batch for batch in cls.batches if batch.done]
        print(f"Finished {len(finished)} of {len(cls.batches)} batches")

    @classmethod
    def save(cls):
        items = cls.batches[0].items
        for batch in cls.batches:
            batch.items = None
        with state.open("wb") as f:
            pickle.dump(cls.batches, f)
        for batch in cls.batches:
            batch.items = items
        print(f"Saved {len(cls.batches)} batches")

    @classmethod
    def load(cls, items):
        with state.open("rb") as f:
            cls.batches = pickle.load(f)
        for batch in cls.batches:
            batch.items = items
        print(f"Loaded {len(cls.batches)} batches")
