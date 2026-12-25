"""uv run --with beautifulsoup4 --with requests python -m tests.vifresh_checks"""

import unittest
from datetime import date

from scripts.vifresh import article, diverse


class ViFreshChecks(unittest.TestCase):
    def parse(self, body, host="vnexpress.net", section="opinion"):
        html = f"""<meta name="pubdate" content="2026-12-15T00:00:00+07:00">
        <h1>Ngày mới</h1><div class="fck_detail com-content-article__body">{body}</div>"""
        return article(
            html,
            host,
            section,
            "https://" + host,
            date(2026, 12, 4),
            date(2026, 12, 31),
            10,
        )

    def test_rendered_cards(self):
        body = "".join(
            f'<p class="Normal">Đây là một câu có số thứ tự {i}.</p>' for i in range(6)
        )
        html = body + '<p class="Normal">Nguyễn Minh An</p><p>85 Tin tiếp theo</p>'
        row = self.parse(html)
        self.assertEqual(row["author"], "Nguyễn Minh An")
        self.assertNotIn("Tin tiếp theo", row["text"])
        self.assertEqual(list(diverse([row, row], 2)), [row])
        self.assertIsNone(self.parse(html.replace("một câu", "đăng ký ngay")))

    def test_reject_attribution(self):
        body = "".join(f"<p>Đây là một ví dụ về thiên văn {i}.</p>" for i in range(6))
        self.assertIsNone(
            self.parse(
                body + "<p>BryanTheo NASA</p>", "thienvanvietnam.org", "astronomy"
            )
        )

    def test_rejection_counters(self):
        from collections import Counter

        stats = Counter()
        row = article(
            "<h1>Title only</h1>",
            "www.math.vn",
            "math",
            "https://www.math.vn/",
            date(2026, 12, 4),
            date(2026, 12, 31),
            10,
            stats=stats,
        )
        self.assertIsNone(row)
        self.assertEqual(stats["missing_body_or_title"], 1)

    def test_diverse_author_cap(self):
        rows = [
            {
                "text": " ".join(str(j) for j in range(i * 100, i * 100 + 90)),
                "author": "Nguyễn Minh An",
            }
            for i in range(3)
        ]
        self.assertEqual(list(diverse(rows, 2)), rows[:2])
        self.assertEqual(list(diverse(rows, 3)), rows)


if __name__ == "__main__":
    unittest.main()
