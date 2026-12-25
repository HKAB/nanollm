# /// script
# requires-python = ">=3.10"
# dependencies = ["beautifulsoup4>=4.12,<5", "requests>=2.32,<3"]
# ///
"""Run with uv run scripts/vifresh.py. Keep this evaluation corpus out of training."""

import argparse
import csv
import hashlib
import json
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

VN = timezone(timedelta(hours=7))
BOT = "ViFreshPPL"
FEEDS = {
    "www.math.vn": [("math", "/feeds/posts/default?max-results=100&alt=rss")],
    "www.mathvn.com": [("math", "/feeds/posts/default?max-results=100&alt=rss")],
    "pi.edu.vn": [("math", "/feed/")],
    "daynhauhoc.com": [("forum", "/latest.rss")],
    "viblo.asia": [("computing", "/newest")],
    "thienvanvietnam.org": [("astronomy", "/")],
    "vnexpress.net": [
        ("opinion", "/rss/goc-nhin.rss"),
        ("science", "/rss/khoa-hoc-cong-nghe.rss"),
    ],
    "tuoitre.vn": [
        ("reportage", "/rss/phong-su.rss"),
        ("education", "/rss/giao-duc.rss"),
        ("science", "/rss/khoa-hoc.rss"),
        ("technology", "/rss/nhip-song-so.rss"),
        ("health", "/rss/suc-khoe.rss"),
    ],
    "thanhnien.vn": [
        ("society", "/rss/doi-song.rss"),
        ("economy", "/rss/kinh-te.rss"),
        ("technology", "/rss/cong-nghe.rss"),
    ],
    "tiasang.com.vn": [("science", "/khoa-hoc-cong-nghe"), ("essays", "/")],
}
EXCLUDE = re.compile(
    r"thông tin doanh nghiệp|bài viết được tài trợ|nội dung được tài trợ|thông cáo báo chí|"
    r"bài (?:viết )?quảng cáo|bài viết có sử dụng (?:AI|trí tuệ nhân tạo)|do AI (?:tạo|viết)|"
    r"\[email protected\]|đơn vị đăng bài|bài chỉ mang tính giới thiệu|đăng ký ngay|hotline|liên hệ tư vấn|\b0[35789](?:[ .-]?\d){8}\b|"
    r"lược dịch|chuyển ngữ|phỏng dịch|dịch từ|tổng hợp từ|tin tài trợ|"
    r"^(?:video|podcast|livestream|trực tiếp|tin tức|xem nhanh|điểm tin|infographic)\b",
    re.IGNORECASE | re.MULTILINE,
)
NAME = re.compile(r"[^\W\d_]+(?:[ .’-]+[^\W\d_]+){1,5}")
FIELDS = [
    "id",
    "decision",
    "evidence",
    "section",
    "published",
    "author",
    "title",
    "url",
    "words",
]


def clean(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def byline(s):
    return (
        NAME.fullmatch(s)
        and s.casefold()
        not in {
            "tia sáng",
            "thanh niên",
            "tuổi trẻ",
            "tuổi trẻ online",
            "ban biên tập",
            "phóng viên",
            "bạn đọc",
            "nhiều tác giả",
            "tổng hợp",
            "theo nguồn",
        }
        and not s.lower().startswith(("theo ", "nguồn ", "ảnh ", "dịch ", "nhóm "))
    )


TECH = {"technology", "health", "math", "science", "astronomy", "computing", "forum"}
MATH = re.compile(
    r"\b(toán học|chứng minh|định lý|đại số|giải tích|xác suất|hình học|phương trình|tích phân|đạo hàm|số học|bất đẳng thức)\b",
    re.IGNORECASE,
)


def author_ok(host, author):
    if host in {"daynhauhoc.com", "viblo.asia"} and " " not in author:
        return re.fullmatch(r"[\w.-]{3,45}", author) and author.lower() not in {
            "admin",
            "system",
            "anonymous",
        }
    return byline(author)


def reject(stats, reason):
    if stats is not None:
        stats[reason] += 1


def article(
    html,
    host,
    section,
    url,
    start,
    end,
    minimum,
    feed_date=None,
    feed_author="",
    stats=None,
):
    doc = BeautifulSoup(html, "html.parser")
    stamp = doc.select_one(
        'meta[property="article:published_time"],meta[name="article:published_time"],meta[name="pubdate"]'
    )
    title = doc.select_one(".post-title") or doc.select_one("h1")
    body = doc.select_one(".fck_detail,.detail-content")
    if host == "viblo.asia":
        body = doc.select_one(".md-contents")
    elif host == "daynhauhoc.com":
        body = doc.select_one(".topic-body .cooked, .post")
    elif host == "thienvanvietnam.org":
        body = doc.select_one(".com-content-article__body")
    elif section == "math":
        body = doc.select_one(".post-body, .entry-content, .wp-block-post-content")
    if not (title and body):
        return reject(stats, "missing_body_or_title")
    published = doc.select_one("time[datetime]")
    if stamp:
        dt = datetime.fromisoformat(stamp["content"].replace("Z", "+00:00"))
    elif published:
        dt = datetime.fromisoformat(published["datetime"].replace("Z", "+00:00"))
    elif feed_date:
        dt = feed_date
    else:
        return reject(stats, "missing_date")
    if (
        not dt.tzinfo
        or not start <= dt.astimezone(VN).date() <= end
        or dt > datetime.now(VN)
    ):
        return reject(stats, "date")
    title = clean(title.get_text())
    for eq in body.select('script[type^="math/tex"]'):
        eq.replace_with(" " + eq.get_text() + " ")
    for el in body.select(
        "script,style,aside,figure,table,iframe,form,.Image,.ImageDesc,"
        ".VCSortableInPreviewMode,.box-tinlienquan,.related-news,.box_quangcao,"
        "[class*=caption],[class*=related],[class*=suggest],[class*=banner]"
    ):
        el.decompose()
    for el in body.select("pre,blockquote,.quote,.mathjax-preview,.katex-html"):
        el.decompose()
    for math in body.select("annotation[encoding='application/x-tex']"):
        if math.find_parent("math"):
            math.find_parent("math").replace_with(" " + math.get_text() + " ")
    nodes = body.select("p")
    if host in {"vnexpress.net", "tiasang.com.vn"} and body.select_one("p.Normal"):
        nodes = body.select("p.Normal")
    paras = [clean(p.get_text()) for p in nodes]
    paras = list(dict.fromkeys(p for p in paras if p))
    if host == "tiasang.com.vn":
        while paras and (re.match(r"^\[\d+\]", paras[-1]) or "https://" in paras[-1]):
            paras.pop()
    if not paras or EXCLUDE.search("\n".join([title] + paras)):
        return reject(stats, "excluded_content")
    if host == "thienvanvietnam.org" and re.search(
        r"nguồn\s*:|theo\s+|dịch\s*:", paras[-1], re.IGNORECASE
    ):
        return reject(stats, "attribution")
    if (
        re.search(r"\b(?:theo|nguồn|biên dịch|tổng hợp)\b", paras[-1], re.IGNORECASE)
        and len(paras[-1]) < 100
    ):
        return reject(stats, "attribution")
    author = doc.select_one(
        '.detail-author .author-info, .detail-author [data-role="author"], .name-author-detail, .post-author__name, .createdby span:last-child, .creator'
    )
    if author:
        author = clean(author.get_text())
    else:
        meta = doc.select_one('meta[property="article:author"]')
        author = clean(meta.get("content", "")) if meta else ""
    if not author_ok(host, author) and author_ok(host, feed_author):
        author = feed_author
    if not author_ok(host, author):
        if host not in (
            "vnexpress.net",
            "tiasang.com.vn",
            "www.mathvn.com",
            "www.math.vn",
            "pi.edu.vn",
            "thienvanvietnam.org",
        ) or not byline(paras[-1]):
            return reject(stats, "missing_author")
        author = paras[-1]
    if paras[-1].casefold() == author.casefold():
        paras.pop()
    return candidate(host, section, url, dt, author, title, paras, minimum, stats)


def candidate(host, section, url, dt, author, title, paras, minimum, stats=None):
    text = "\n\n".join(paras)
    if re.search(r"academy|trung tâm|theo NASA|quảng cáo", author, re.IGNORECASE):
        return reject(stats, "organization")
    if not author_ok(host, author) or EXCLUDE.search(title + "\n" + text):
        return reject(stats, "author_or_content")
    if section == "forum" and not re.search(
        r"giải thuật|thuật toán|cơ sở dữ liệu|lập trình|chứng minh|toán học|khoa học|kiến trúc|phần mềm|hệ điều hành|phương trình|xác suất|mã nguồn|học máy",
        text,
        re.IGNORECASE,
    ):
        return reject(stats, "forum_topic")
    if section in TECH:
        if re.search(
            r"đề (?:thi|kiểm tra)|tải (?:file|về)|đáp án trắc nghiệm|mã giảm giá|đăng ký khóa học|tuyển dụng|theo (?:nasa|phys.org|space.com)",
            title + "\n" + text,
            re.IGNORECASE,
        ):
            return reject(stats, "technical_exclusion")
        terms = {x.lower() for x in MATH.findall(title + " " + text)}
        if section in {"computing", "forum", "science"} and (
            MATH.search(title) or len(terms) >= 4
        ):
            section = "math"
        if section == "math" and (not terms or "nguồn:" in text.lower()):
            return reject(stats, "math_topic_or_source")
    words = text.lower().split()
    if len(words) < minimum or len(paras) < 4 or len(words) > 7000:
        return reject(stats, "length_or_paragraphs")
    if (
        sum(
            w in {"và", "là", "đã", "của", "một", "có", "trong", "cho", "với", "những"}
            for w in words
        )
        < len(words) * 0.03
    ):
        return reject(stats, "language")
    if len(set(words)) / len(words) < 0.12 or "http://" in text or "https://" in text:
        return reject(stats, "repetition_or_url")
    return {
        "id": hashlib.sha256(text.encode()).hexdigest()[:20],
        "source": host,
        "section": section,
        "published": dt.astimezone(VN).isoformat(),
        "author": author,
        "title": title,
        "url": url,
        "words": len(words),
        "text": text,
        "fetched_at": datetime.now(VN).isoformat(timespec="seconds"),
    }


def imported(args):
    """Read authorized, already extracted text locally. No requests to supplied URLs."""
    for path in args.local:
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                d = json.loads(line)
                dt = datetime.fromisoformat(d["published"].replace("Z", "+00:00"))
                url = urlsplit(d["url"])
                if (
                    not dt.tzinfo
                    or not url.hostname
                    or url.scheme not in {"https", "http"}
                ):
                    raise ValueError(
                        "Local entries need a source URL and timezone-aware publication date"
                    )
                if args.start <= dt.astimezone(
                    VN
                ).date() <= args.end and dt <= datetime.now(VN):
                    row = candidate(
                        url.hostname,
                        d["section"],
                        d["url"],
                        dt,
                        clean(d["author"]),
                        clean(d["title"]),
                        [clean(x) for x in d["text"].splitlines() if x.strip()],
                        args.tech_min_words if d["section"] in TECH else args.min_words,
                    )
                    if row:
                        row["origin"] = "local_import"
                        row["imported_at"] = row.pop("fetched_at")
                        yield row


def crawl(host, args):
    base = "https://" + host
    session = requests.Session()
    session.headers["User-Agent"] = BOT + "/1.0 (Vietnamese language evaluation)"
    rules = RobotFileParser()
    wait = args.delay
    last = 0
    found = []
    errors = Counter()

    driver = None

    def get(url, render=False):
        nonlocal driver
        nonlocal last
        if url != base + "/robots.txt" and not rules.can_fetch(BOT, url):
            raise ValueError("robots denied")
        time.sleep(max(0, last + wait - time.monotonic()))
        resp = session.get(url, timeout=(6, 15), allow_redirects=False)
        last = time.monotonic()
        if resp.status_code in (403, 429):
            raise PermissionError(f"HTTP {resp.status_code}, stopping {host}")
        if resp.status_code != 200:
            raise ValueError(f"HTTP {resp.status_code}")
        if render and args.backend == "selenium":
            # Only render allowed public HTML after checking the response.
            if not driver:
                from selenium import webdriver

                options = webdriver.ChromeOptions()
                options.add_argument("--headless=new")
                options.add_argument("--user-agent=" + session.headers["User-Agent"])
                options.add_experimental_option(
                    "prefs", {"profile.managed_default_content_settings.images": 2}
                )
                driver = webdriver.Chrome(options=options)
                driver.set_page_load_timeout(30)
            time.sleep(wait)
            from selenium.common.exceptions import WebDriverException

            try:
                driver.get(url)
            except WebDriverException as exc:
                raise ValueError("Chrome navigation failed") from exc
            last = time.monotonic()
            if driver.current_url != url:
                raise ValueError("unexpected redirect")
            if any(
                x in driver.title.lower()
                for x in ("captcha", "just a moment", "access denied")
            ):
                raise PermissionError("browser challenge")
            return driver.page_source
        return resp.content.decode("utf-8-sig")

    try:
        robots = get(base + "/robots.txt")
        if "user-agent:" not in robots.lower() or "ai-train=no" in robots.lower():
            raise PermissionError("missing rules or restrictive content signal")
        rules.parse(robots.splitlines())
        wait = max(wait, rules.crawl_delay(BOT) or 0)
        visited = {r["url"] for r in args.previous}
        authors = Counter(r["author"].casefold() for r in args.previous)
        for section, path in FEEDS[host]:
            if args.stem_only and section not in TECH:
                continue
            stats = Counter()
            metadata = {}
            try:
                rss = path.endswith((".rss", "alt=rss", "/feed/"))
                page = get(base + path, render=not rss)
                if rss:
                    for item in ET.fromstring(page).findall(".//item"):
                        if section == "math" and re.search(
                            r"đề (?:thi|kiểm tra|tham khảo|ôn|khảo sát)|đáp án|học k[ìỳ]|cuối k[ìỳ]|tuyển sinh|đề cương",
                            item.findtext("title") or "",
                            re.IGNORECASE,
                        ):
                            stats["exam_title"] += 1
                            continue
                        url = item.findtext("link")
                        author = (
                            item.findtext("{*}creator") or item.findtext("author") or ""
                        )
                        if author.endswith(")") and "(" in author:
                            author = author.rsplit("(", 1)[1][:-1]
                        try:
                            dt = parsedate_to_datetime(item.findtext("pubDate") or "")
                        except (ValueError, TypeError):
                            dt = None
                        if url and (
                            not dt
                            or not dt.tzinfo
                            or args.start <= dt.astimezone(VN).date() <= args.end
                        ):
                            metadata[url] = (dt, clean(author))
                        else:
                            stats["feed_date_or_url"] += 1
                    links = list(metadata)
                else:
                    selector = (
                        "a[href]"
                        if host in ("thienvanvietnam.org", "viblo.asia")
                        else "h2 a[href], h3 a[href]"
                    )
                    links = [
                        a["href"]
                        for a in BeautifulSoup(page, "html.parser").select(selector)
                    ]
            except (ValueError, requests.RequestException, ET.ParseError) as exc:
                print(host, section, exc, flush=True)
                continue
            if host == "viblo.asia" or (
                host == "tiasang.com.vn" and section == "science"
            ):
                for page_num in range(2, args.pages + 1):
                    suffix = (
                        f"?page={page_num}" if host == "viblo.asia" else f"-p{page_num}"
                    )
                    try:
                        more = BeautifulSoup(
                            get(base + path + suffix, render=True), "html.parser"
                        )
                    except (ValueError, requests.RequestException) as exc:
                        errors[str(exc)[:70]] += 1
                        break
                    links.extend(a["href"] for a in more.select(selector))
            kept = tried = 0
            for link in links:
                u = urlsplit(urljoin(base + "/", link or ""))
                if u.netloc != host:
                    continue
                if host == "thienvanvietnam.org" and (
                    "view=article" not in u.query or ":" not in u.query
                ):
                    continue
                if host == "viblo.asia" and not u.path.startswith("/p/"):
                    continue
                if host in {
                    "vnexpress.net",
                    "tuoitre.vn",
                    "thanhnien.vn",
                    "tiasang.com.vn",
                } and not u.path.endswith((".html", ".htm")):
                    continue
                url = (
                    base
                    + u.path
                    + ("?" + u.query if host == "thienvanvietnam.org" else "")
                )
                if host == "thienvanvietnam.org":
                    url = url.replace("/index.php?", "/?")
                if url in visited:
                    continue
                if tried >= args.attempts or kept >= args.per_section:
                    break
                visited.add(url)
                tried += 1
                try:
                    minimum = args.tech_min_words if section in TECH else args.min_words
                    row = article(
                        get(url, render=True),
                        host,
                        section,
                        url,
                        args.start,
                        args.end,
                        minimum,
                        *metadata.get(link, (None, "")),
                        stats=stats,
                    )
                except (ValueError, KeyError, requests.RequestException) as exc:
                    errors[str(exc)[:70]] += 1
                    continue
                if row:
                    author = row["author"].casefold()
                    if authors[author] >= args.author_cap:
                        stats["author_cap"] += 1
                        continue
                    authors[author] += 1
                    found.append(row)
                    kept += 1
            print(
                host,
                section,
                f"{kept} candidates from {tried} pages",
                dict(stats),
                flush=True,
            )
    except (PermissionError, ValueError, requests.RequestException) as exc:
        print(host, exc, flush=True)
    finally:
        if driver is not None:
            driver.quit()
        session.close()
    if errors:
        print(host, dict(errors))
    return found


def diverse(rows, cap):
    seen = []
    authors = Counter()
    for row in rows:
        key = row["author"].casefold()
        if authors[key] >= cap:
            continue
        words = re.findall(r"\w+", row["text"].casefold())
        grams = set(zip(*(words[i:] for i in range(5))))
        if any(len(g & grams) >= 0.55 * min(len(g), len(grams)) for g in seen):
            continue
        authors[key] += 1
        seen.append(grams)
        yield row


def save(path, rows):
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
    print(
        path,
        len(rows),
        "articles,",
        sum(r["words"] for r in rows),
        "whitespace-separated words",
    )


def export(out):
    rows = {
        r["id"]: r
        for r in map(json.loads, (out / "candidates.jsonl").read_text().splitlines())
    }
    accepted = {}
    with (out / "review.csv").open(encoding="utf-8-sig", newline="") as f:
        for item in csv.DictReader(f):
            if item["decision"].strip().lower() != "human":
                continue
            if not item["evidence"].strip():
                raise SystemExit("Missing authorship evidence for " + item["id"])
            r = rows[item["id"]]
            if hashlib.sha256(r["text"].encode()).hexdigest()[:20] != r["id"]:
                raise SystemExit("Candidate text changed")
            accepted[r["id"]] = dict(
                r, authorship_tier="human_reviewed", evidence=item["evidence"]
            )
    if not accepted:
        raise SystemExit("No rows marked human with evidence. No benchmark written.")
    save(out / "ViFresh-PPL-2026-12.jsonl", list(accepted.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(".cache/ViFresh-PPL-2026-12"))
    parser.add_argument("--start", type=date.fromisoformat, default=date(2026, 12, 4))
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=min(datetime.now(VN).date(), date(2026, 12, 31)),
    )
    parser.add_argument(
        "--backend",
        choices=["requests", "selenium"],
        default="requests",
        help="For Chrome use uv run --with selenium scripts/vifresh.py --backend selenium",
    )
    parser.add_argument(
        "--sources", nargs="+", choices=list(FEEDS), default=list(FEEDS)
    )
    parser.add_argument(
        "--extend",
        type=Path,
        help="Prior ViFresh directory, kept intact. Use a new --out.",
    )
    parser.add_argument(
        "--pages", type=int, default=3, help="Listing pages on Viblo and Tia Sang"
    )
    parser.add_argument("--author-cap", type=int, default=2)
    parser.add_argument(
        "--stem-only",
        action="store_true",
        help="Only crawl technical, science and health feeds",
    )
    parser.add_argument("--tech-min-words", type=int, default=250)
    parser.add_argument("--per-section", type=int, default=8)
    parser.add_argument("--attempts", type=int, default=24)
    parser.add_argument("--delay", type=float, default=2)
    parser.add_argument("--min-words", type=int, default=400)
    parser.add_argument(
        "--local",
        action="append",
        type=Path,
        default=[],
        help="Authorized JSONL with published, url, author, title, section, text",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Import only, no web requests"
    )
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export:
        return export(args.out)
    if args.backend == "selenium" and not args.offline:
        from importlib.util import find_spec

        if not find_spec("selenium"):
            parser.error(
                "Run uv run --with selenium scripts/vifresh.py --backend selenium"
            )
    if (
        args.start > args.end
        or min(
            args.per_section,
            args.author_cap,
            args.pages,
            args.attempts,
            args.min_words,
            args.tech_min_words,
            args.delay,
        )
        < 1
    ):
        parser.error("Invalid dates or limits")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use a fresh --out to avoid overwriting an existing review")
    args.previous = []
    reviews = {}
    if args.extend:
        with (args.extend / "candidates.jsonl").open(encoding="utf8") as f:
            args.previous = list(map(json.loads, f))
        with (args.extend / "review.csv").open(encoding="utf-8-sig", newline="") as f:
            reviews = {r["id"]: r for r in csv.DictReader(f)}
        if (
            max(
                Counter(r["author"].casefold() for r in args.previous).values(),
                default=0,
            )
            > args.author_cap
        ):
            parser.error("Raise --author-cap to retain all prior records")
    with ThreadPoolExecutor(1 if args.backend == "selenium" else 5) as pool:
        results = [args.previous, list(imported(args))]
        if not args.offline:
            results.extend(
                pool.map(lambda host: crawl(host, args), dict.fromkeys(args.sources))
            )
        rows = list(diverse((r for group in results for r in group), args.author_cap))
        print("Final duplicate/author exclusions:", sum(map(len, results)) - len(rows))
    if not rows:
        raise SystemExit("No eligible articles found")
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "candidates.jsonl", rows)
    with (args.out / "review.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    k: reviews.get(r["id"], {}).get(k, "")
                    if k in ("decision", "evidence")
                    else r.get(k, "")
                    for k in FIELDS
                }
            )
    print("After filtering:", dict(Counter(r["section"] for r in rows)))
    print(
        "Review originals. Mark decision=human only with documented evidence, then rerun with --export."
    )


if __name__ == "__main__":
    main()
