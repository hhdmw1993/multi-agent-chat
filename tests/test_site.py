"""Regression checks for the public demo and its two README entry points."""

import filecmp
import hashlib
from html.parser import HTMLParser
from pathlib import Path
import re
import tempfile
import unittest
from urllib.parse import parse_qs, urljoin, urlsplit

from scripts.build_site import ROOT, build

SITE = "https://hhdmw1993.github.io/multi-agent-chat/"
VIDEO = "media/multi-chat.mp4"


class Page(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.elements = []
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.elements.append((tag, dict(attrs)))

    def tags(self, name):
        return [attrs for tag, attrs in self.elements if tag == name]


class SiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.site = Path(work.name) / "public"
        build(cls.site)
        cls.page = Page((cls.site / "index.html").read_text(encoding="utf-8"))
        cls.replay = Page((cls.site / "try.html").read_text(encoding="utf-8"))

    def test_only_public_files_are_published(self):
        actual = {p.relative_to(self.site).as_posix() for p in self.site.rglob("*") if p.is_file()}
        self.assertEqual(actual, {
            "index.html", "style.css", "mark.svg", "site.js", "art.js",
            "try.html", "try.js", "try.css", "example.js",
            "demo-poster.jpg", VIDEO, "media/multi-chat-cover.jpg",
        })
        # A pre-existing output tree might contain unrelated or private files.
        with self.assertRaises(FileExistsError):
            build(self.site)

    def test_local_links_work_under_project_path(self):
        pages = {"index.html": self.page, "try.html": self.replay}
        ids = {name: {a["id"] for _, a in page.elements if "id" in a}
               for name, page in pages.items()}
        self.assertIn("demo", ids["index.html"])
        base = urlsplit(SITE)
        for name, page in pages.items():
            for tag, attrs in page.elements:
                for key in ("href", "src", "poster", "content"):
                    if key not in attrs or (key == "content" and attrs.get("property") != "og:image"):
                        continue
                    with self.subTest(page=name, tag=tag, link=attrs[key]):
                        target = urlsplit(urljoin(SITE + name, attrs[key]))
                        if target.netloc != base.netloc:
                            # External links belong on the landing page, never in a replay.
                            self.assertEqual((name, tag), ("index.html", "a"))
                            continue
                        self.assertEqual(target.scheme, base.scheme)
                        self.assertTrue(target.path.startswith(base.path))
                        path = target.path.removeprefix(base.path) or "index.html"
                        self.assertTrue((self.site / path).is_file(), path)
                        if target.fragment:
                            self.assertIn(target.fragment, ids[path])

    def test_replays_use_only_local_assets_and_shared_app_examples(self):
        self.assertTrue(filecmp.cmp(ROOT / "frontend/example.js", self.site / "example.js", shallow=False))
        self.assertEqual([urlsplit(s["src"]).path for s in self.replay.tags("script")],
                         ["./art.js", "./example.js", "./try.js"])
        policy, = [m["content"] for m in self.replay.tags("meta")
                   if m.get("http-equiv") == "Content-Security-Policy"]
        self.assertIn("connect-src 'none'", policy)
        self.assertIn("default-src 'none'", policy)

    def test_home_and_both_readmes_link_to_interactive_examples(self):
        self.assertIn("./try.html", {link.get("href") for link in self.page.tags("a")})
        for filename, language in [("README.md", "en"), ("README.zh-CN.md", "zh")]:
            with self.subTest(filename=filename):
                text = (ROOT / filename).read_text(encoding="utf-8")
                links = re.findall(r"\]\((" + re.escape(SITE + "try.html?") + r"[^)]+)\)", text)
                params = [parse_qs(urlsplit(link).query) for link in links]
                self.assertTrue(all(p.get("lang") == [language] for p in params))
                self.assertCountEqual([p.get("case", [None])[0] for p in params],
                                      [None, "coffee", "education", "career"])

    def test_player_and_download_use_the_original_video(self):
        video, = self.page.tags("video")
        self.assertIn("controls", video)
        self.assertIn("playsinline", video)
        self.assertIn("poster", video)
        source, = self.page.tags("source")
        self.assertEqual(source["type"], "video/mp4")
        for path, url in [(VIDEO, source["src"]), ("demo-poster.jpg", video["poster"])]:
            # A replacement at the same path must also invalidate cached copies.
            with (self.site / path).open("rb") as stream:
                version = hashlib.file_digest(stream, "sha256").hexdigest()[:12]
            self.assertEqual(urljoin(SITE, url), f"{SITE}{path}?v={version}")
        video_links = [a for a in self.page.tags("a") if a.get("href") == source["src"]]
        self.assertTrue(any("download" not in a for a in video_links))
        self.assertTrue(any("download" in a for a in video_links))
        self.assertTrue(filecmp.cmp(ROOT / "docs" / VIDEO, self.site / VIDEO, shallow=False))

    def test_both_readmes_open_the_player_and_offer_a_download(self):
        size_mb = (self.site / VIDEO).stat().st_size / 1_000_000
        for name, language_link in [("README.md", "README.zh-CN.md"), ("README.zh-CN.md", "README.md")]:
            with self.subTest(name=name):
                body = (ROOT / name).read_text(encoding="utf-8")
                cover = re.search(r"\[!\[.*?\]\(docs/media/multi-chat-cover\.jpg\)\]\(([^)]+)\)", body)
                self.assertIsNotNone(cover)
                self.assertEqual(cover.group(1), SITE + "#demo")
                self.assertIn(f"{size_mb:.1f} MB](docs/media/multi-chat.mp4?raw=true)", body)
                self.assertIn(f"]({language_link})", body)
                self.assertNotIn("](docs/media/multi-chat.mp4)", body)
