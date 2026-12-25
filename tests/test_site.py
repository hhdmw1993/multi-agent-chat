"""Regression checks for the public demo and its two README entry points."""

import filecmp
import hashlib
from html.parser import HTMLParser
from pathlib import Path
import re
import tempfile
import unittest
from urllib.parse import urljoin, urlsplit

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

    def test_only_public_files_are_published(self):
        actual = {p.relative_to(self.site).as_posix() for p in self.site.rglob("*") if p.is_file()}
        self.assertEqual(actual, {
            "index.html", "style.css", "mark.svg", "site.js", "art.js",
            "demo-poster.jpg", VIDEO, "media/multi-chat-cover.jpg",
        })
        # A pre-existing output tree might contain unrelated or private files.
        with self.assertRaises(FileExistsError):
            build(self.site)

    def test_local_links_work_under_project_path(self):
        ids = {attrs["id"] for _, attrs in self.page.elements if "id" in attrs}
        self.assertIn("demo", ids)
        for tag, attrs in self.page.elements:
            for key in ("href", "src", "poster", "content"):
                if key not in attrs or (key == "content" and attrs.get("property") != "og:image"):
                    continue
                with self.subTest(tag=tag, link=attrs[key]):
                    target = urlsplit(urljoin(SITE, attrs[key]))
                    base = urlsplit(SITE)
                    if target.netloc != base.netloc:
                        self.assertEqual(tag, "a")  # No third-party scripts or media.
                        continue
                    self.assertTrue(target.path.startswith(base.path))
                    path = target.path.removeprefix(base.path) or "index.html"
                    self.assertTrue((self.site / path).is_file(), path)
                    if target.fragment:
                        self.assertIn(target.fragment, ids)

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
