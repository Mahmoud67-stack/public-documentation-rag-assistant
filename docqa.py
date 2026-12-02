"""Retrieve cited answers from official Python documentation."""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, deque
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, urldefrag, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

ROOT = "https://docs.python.org/3.12/"
SEEDS = ("library/pathlib.html", "library/collections.html", "library/json.html")
MAX_PAGE = 4_000_000


def words(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


def allowed(url):
    parts = urlsplit(url)
    return (
        parts.scheme == "https"
        and parts.netloc == "docs.python.org"
        and parts.path.startswith("/3.12/")
        and parts.path.endswith(".html")
        and not parts.query
    )


class Sections(HTMLParser):
    def __init__(self, url):
        super().__init__()
        self.url = url
        self.stack = []
        self.definitions = []
        self.links = []
        self.chunks = []
        self.paragraph = None
        self.anchor = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "section":
            self.stack.append(attrs.get("id"))
        if tag == "dl":
            self.definitions.append(None)
        if tag == "dt" and self.definitions and attrs.get("id"):
            self.definitions[-1] = attrs["id"]
        if tag == "a" and attrs.get("href"):
            link = urldefrag(urljoin(self.url, attrs["href"])).url
            if allowed(link):
                self.links.append(link)
        if tag == "p" and self.stack:
            self.paragraph = []
            self.anchor = next(
                (value for value in reversed(self.stack + self.definitions) if value), None
            )

    def handle_data(self, data):
        if self.paragraph is not None:
            self.paragraph.append(data)

    def handle_endtag(self, tag):
        if tag == "section" and self.stack:
            self.stack.pop()
        if tag == "dl" and self.definitions:
            self.definitions.pop()
        if tag == "p" and self.paragraph is not None:
            text = " ".join("".join(self.paragraph).replace("¶", "").split())
            if self.anchor and len(words(text)) >= 5:
                url = self.url + "#" + quote(self.anchor)
                for start in range(0, len(text.split()), 130):
                    excerpt = " ".join(text.split()[start : start + 150])
                    self.chunks.append({"url": url, "text": excerpt})
            self.paragraph = None


class OfficialRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not allowed(newurl):
            raise ValueError("documentation redirected outside the allowed corpus")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url):
    if not allowed(url):
        raise ValueError("unsupported documentation URL")
    with build_opener(OfficialRedirects()).open(url, timeout=15) as response:
        if not allowed(response.geturl()):
            raise ValueError("documentation redirected outside the allowed corpus")
        data = response.read(MAX_PAGE + 1)
        if len(data) > MAX_PAGE:
            raise ValueError("documentation page exceeded size limit")
        return data.decode("utf-8")


def crawl(pages, fetch_page=fetch):
    if not 1 <= pages <= 50:
        raise ValueError("page limit must be between 1 and 50")
    backlog = deque(urljoin(ROOT, path) for path in SEEDS)
    seen = set(backlog)
    chunks = {}
    for _ in range(pages):
        if not backlog:
            break
        url = backlog.popleft()
        parser = Sections(url)
        parser.feed(fetch_page(url))
        parser.close()
        for row in parser.chunks:
            key = hashlib.sha256((row["url"] + "\n" + row["text"]).encode()).hexdigest()
            chunks[key] = row
        for link in parser.links:
            if link not in seen:
                seen.add(link)
                backlog.append(link)
    if not chunks:
        raise ValueError("no documentation sections indexed")
    return list(chunks.values())


def embedding(text):
    """Sparse signed character trigram embedding. No model download is needed."""
    features = Counter()
    for word in set(words(text)):
        padded = "^" + word + "$"
        for pos in range(len(padded) - 2):
            digest = hashlib.blake2s(padded[pos : pos + 3].encode(), digest_size=4).digest()
            bucket = int.from_bytes(digest, "little") % 2048
            features[bucket] += 1 if digest[0] & 1 else -1
    return features


def cosine(left, right):
    magnitude = math.sqrt(sum(x * x for x in left.values()) * sum(x * x for x in right.values()))
    return (
        sum(left[key] * right[key] for key in left.keys() & right.keys()) / magnitude
        if magnitude
        else 0
    )


def retrieve(question, chunks, limit=3):
    stop = {"what", "is", "do", "does", "the", "to", "a", "can", "i", "how", "in", "for"}
    terms = set(words(question)) - stop
    if not terms:
        return []
    rows = [Counter(words(chunk["text"])) for chunk in chunks]
    if not rows:
        return []
    idf = {term: math.log1p(len(rows) / (1 + sum(term in row for row in rows))) for term in terms}
    query_embed = embedding(" ".join(sorted(terms)))
    symbols = re.findall(r"\b[a-z_][\w]*(?:\.[a-z_][\w]*)+\b", question.casefold())
    candidates = []
    for chunk, row in zip(chunks, rows, strict=True):
        lexical = sum(idf[term] * row[term] / (row[term] + 1) for term in terms)
        dense = cosine(query_embed, embedding(chunk["text"]))
        fragment = urlsplit(chunk["url"]).fragment.casefold()
        exact_symbol = any(
            fragment == symbol or fragment.endswith("." + symbol) for symbol in symbols
        )
        if lexical or exact_symbol:
            candidates.append((exact_symbol, lexical + 0.7 * dense, chunk))
    candidates.sort(key=lambda item: item[:2], reverse=True)
    shortlist = candidates[:20]
    shortlisted = sorted(
        shortlist,
        key=lambda item: (item[0], len(terms & set(words(item[2]["text"]))) / len(terms), item[1]),
        reverse=True,
    )
    return [chunk for _, _, chunk in shortlisted[:limit]]


def answer(question, chunks):
    hits = retrieve(question, chunks)
    passages = []
    for hit in hits:
        url = hit["url"]
        if not allowed(urldefrag(url).url) or not urlsplit(url).fragment:
            raise ValueError("citation must be an indexed official section")
        passages.append({"quote": hit["text"], "source": url})
    return {"question": question, "abstained": not passages, "passages": passages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    collect = subs.add_parser("index")
    collect.add_argument("--pages", type=int, default=3)
    collect.add_argument("--out", type=Path, required=True)
    ask = subs.add_parser("ask")
    ask.add_argument("--index", type=Path, required=True)
    ask.add_argument("question")
    args = parser.parse_args()
    try:
        if args.command == "index":
            args.out.write_text(json.dumps(crawl(args.pages), ensure_ascii=False), encoding="utf-8")
        else:
            chunks = json.loads(args.index.read_text(encoding="utf-8"))
            print(json.dumps(answer(args.question, chunks), indent=2, ensure_ascii=True))
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"docqa: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
