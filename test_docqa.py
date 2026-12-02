import unittest

from docqa import answer, crawl


class DocumentationTests(unittest.TestCase):
    def setUp(self):
        self.chunks = crawl(
            1,
            lambda url: (
                """
          <section id="paths">
            <p>Path objects represent filesystem paths on the system.</p>
          </section>
          <section id="cache"><p>Cached values are stored by their lookup key.</p></section>
        """
            ),
        )

    def test_answer_with_verbatim_section_citation(self):
        result = answer("What represents filesystem paths?", self.chunks)
        self.assertFalse(result["abstained"])
        self.assertTrue(result["passages"][0]["source"].endswith("#paths"))
        self.assertEqual(
            result["passages"][0]["quote"], "Path objects represent filesystem paths on the system."
        )

    def test_abstains_when_no_terms_match(self):
        self.assertTrue(answer("thorium", self.chunks)["abstained"])

    def test_rejects_untrusted_citation(self):
        with self.assertRaises(ValueError):
            answer(
                "filesystem", [{"url": "https://example.org/#paths", "text": "filesystem paths"}]
            )

    def test_page_limit_and_allowed_sources(self):
        visited = []

        def fetch(url):
            visited.append(url)
            return '<section id="x"><p>Sample text for the corpus.</p></section>'

        self.assertEqual(len(crawl(3, fetch)), 3)
        self.assertTrue(all(url.startswith("https://docs.python.org/3.12/") for url in visited))
        with self.assertRaises(ValueError):
            crawl(51, fetch)
