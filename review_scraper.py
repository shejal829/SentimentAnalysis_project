import json
import logging
import os
import re
import tempfile

import requests
from bs4 import BeautifulSoup
from urllib.parse import parse_qs, urlparse, urlunparse
import random
import time
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager

logger = logging.getLogger(__name__)


def _scraper_min_review_chars() -> int:
    try:
        return max(3, int((os.environ.get("SCRAPER_MIN_REVIEW_CHARS") or "6").strip() or "6"))
    except ValueError:
        return 6


def _flipkart_scrape_stop_at() -> int:
    """
    Optional early stop for Selenium harvest. Default 0 = keep going until the page
    review count is reached or scrolling/pagination is exhausted (fixes N vs N-2 gaps).
    Set FLIPKART_SCRAPE_STOP_AT=80 only when you want a faster partial scrape.
    """
    raw = (os.environ.get("FLIPKART_SCRAPE_STOP_AT") or "").strip()
    if raw:
        try:
            return max(3, min(500, int(raw)))
        except ValueError:
            pass
    return 0


def _flipkart_expected_review_count_from_html(html: str) -> int | None:
    """Parse '108 ratings and reviews' (or similar) from Flipkart HTML."""
    if not html:
        return None
    patterns = (
        r"([\d][\d,]*)\s*ratings?\s*(?:&|and)\s*reviews?",
        r"([\d][\d,]*)\s*reviews?\s*(?:&|and)\s*ratings?",
        r'"reviewCount"\s*:\s*(\d+)',
        r'"ratingCount"\s*:\s*(\d+)',
        r'"totalReviews"\s*:\s*(\d+)',
        r'"numberOfReviews"\s*:\s*(\d+)',
    )
    best = None
    for pat in patterns:
        for m in re.finditer(pat, html, re.I):
            try:
                n = int(m.group(1).replace(",", ""))
            except (ValueError, TypeError):
                continue
            if n > 0:
                best = max(best or 0, n)
    return best


def _flipkart_network_url_priority(url: str) -> tuple:
    """Prefer XHR URLs that are likely to carry review JSON (fewer wasted getResponseBody calls)."""
    u = (url or "").lower()
    score = 0
    if "review" in u:
        score += 100
    if "product-reviews" in u or "ratings" in u:
        score += 50
    if "/api/" in u or "/1/" in u:
        score += 25
    if "aggregat" in u or "social" in u:
        score += 10
    return (-score, len(u))


def _extract_amazon_reviews(soup):
    reviews = []
    for review_div in soup.select('div[data-hook="review"]'):
        body = review_div.select_one('span[data-hook="review-body"]')
        star_node = review_div.select_one('i[data-hook="review-star-rating"] span') or review_div.select_one('span[data-hook="review-star-rating"]')
        star = None
        if star_node:
            star_text = star_node.get_text(strip=True)
            # Example: '5.0 out of 5 stars'
            try:
                star = float(star_text.split(' ')[0])
            except (ValueError, IndexError):
                star = None

        if body:
            text = body.get_text(separator=" ", strip=True)
            if len(text) > 30:
                reviews.append({"text": text, "stars": star})
    return reviews


def _extract_flipkart_reviews(soup):
    """Extract from review cards only (avoids nested duplicate nodes that dedupe then drops ~2)."""
    reviews = []
    min_len = _scraper_min_review_chars()

    def _add(text: str, stars, review_id=None):
        text = re.sub(r"\s+", " ", (text or "")).strip()
        if len(text) < min_len:
            return
        row = {"text": text, "stars": stars}
        if review_id:
            row["reviewId"] = review_id
        reviews.append(row)

    for review_div in soup.select("div._16PBlm"):
        body = review_div.select_one("div.t-ZTKy") or review_div.select_one("div.qwjRop")
        rating_node = review_div.select_one("div._3LWZlK") or review_div.select_one("div._3Kxusg")
        star = None
        if rating_node:
            try:
                star = float(rating_node.get_text(strip=True))
            except (ValueError, TypeError):
                star = None
        if body:
            _add(body.get_text(separator=" ", strip=True), star)

    for card in soup.select("div.ZmyHeo, div._6K-7Co"):
        if card.find_parent("div._16PBlm"):
            continue
        _add(card.get_text(" ", strip=True), None)

    for p in soup.select("p.z9E0IQ"):
        if p.find_parent("div._16PBlm") or p.find_parent(class_=re.compile(r"ZmyHeo")):
            continue
        _add(p.get_text(" ", strip=True), None)

    return reviews


def _flipkart_reviews_tab_url(product_url: str):
    """.../p/itmXXX -> .../product-reviews/itmXXX"""
    p = urlparse(product_url)
    path = p.path or ""
    if re.search(r"/product-reviews/itm", path, re.I):
        return None
    if not re.search(r"/p/itm", path, re.I):
        return None
    new_path = re.sub(r"/p/(itm[a-z0-9]+)", r"/product-reviews/\1", path, count=1, flags=re.I)
    if new_path == path:
        return None
    return urlunparse((p.scheme or "https", p.netloc, new_path, "", p.query, ""))


def _flipkart_star_from_obj(obj: dict):
    """Match app.py _flipkart_rating_from_obj (nested reviewRating, string numbers)."""
    for k in ("rating", "ratingValue", "value", "stars"):
        v = obj.get(k)
        if v is None:
            continue
        try:
            return float(v)
        except (TypeError, ValueError):
            continue
    rr = obj.get("reviewRating")
    if isinstance(rr, dict):
        for k in ("ratingValue", "value", "rating"):
            v = rr.get(k)
            if v is not None:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    continue
    return None


def _flipkart_review_id_from_obj(obj: dict) -> str | None:
    for k in ("reviewId", "reviewID", "entityId", "id"):
        v = obj.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return None


def _walk_flipkart_json_for_reviews(obj, out: list, depth: int = 0) -> None:
    if depth > 26:
        return
    min_len = _scraper_min_review_chars()
    if isinstance(obj, dict):
        title = obj.get("reviewTitle") or obj.get("title") or ""
        rt = obj.get("reviewText") or obj.get("reviewTextOriginal") or obj.get("reviewBody")
        if rt is None and (
            obj.get("reviewId")
            or obj.get("reviewID")
            or obj.get("entityId")
            or obj.get("reviewerName")
            or obj.get("author")
        ):
            for k in ("text", "value", "description", "comment"):
                v = obj.get(k)
                if isinstance(v, str) and len(v.strip()) >= min_len:
                    rt = v
                    break
        rid = _flipkart_review_id_from_obj(obj)
        star = _flipkart_star_from_obj(obj)
        if isinstance(rt, str):
            combined = re.sub(r"\s+", " ", f"{title} {rt}".strip()).strip()
            if len(combined) >= min_len:
                row = {"text": combined, "stars": star}
                if rid:
                    row["reviewId"] = rid
                out.append(row)
                return
        # Ratings without written text still count on the product page total.
        if star is not None and rid and (
            obj.get("reviewerName") or obj.get("author") or obj.get("reviewer")
        ):
            label = f"{int(star) if star == int(star) else star} star rating (no written review)"
            out.append({"text": label, "stars": star, "reviewId": rid})
            return
        for v in obj.values():
            _walk_flipkart_json_for_reviews(v, out, depth + 1)
    elif isinstance(obj, list):
        for item in obj:
            _walk_flipkart_json_for_reviews(item, out, depth + 1)


def _extract_flipkart_embedded_json(html: str) -> list:
    out = []
    soup = BeautifulSoup(html, "html.parser")
    for script in soup.find_all("script", id="__NEXT_DATA__"):
        raw = (script.string or "").strip()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        _walk_flipkart_json_for_reviews(data, out)
    for script in soup.find_all("script", attrs={"type": "application/json"}):
        raw = (script.string or "").strip()
        if not raw or "reviewText" not in raw:
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        _walk_flipkart_json_for_reviews(data, out)
    # Bundled chunks: Flipkart often inlines large JSON in anonymous <script> (not __NEXT_DATA__).
    for script in soup.find_all("script"):
        if script.get("id") == "__NEXT_DATA__":
            continue
        raw = (script.string or "").strip()
        if not raw or len(raw) < 80 or "reviewText" not in raw:
            continue
        if not (raw.startswith("{") or raw.startswith("[")):
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        _walk_flipkart_json_for_reviews(data, out)
    return out


def _dedupe_review_texts(rows: list) -> list:
    import hashlib

    seen = set()
    out = []
    min_len = _scraper_min_review_chars()
    for r in rows:
        t = re.sub(r"\s+", " ", (r.get("text") or "").strip())
        if len(t) < min_len:
            continue
        rid = _flipkart_review_id_from_obj(r) if isinstance(r, dict) else None
        if rid:
            k = f"id:{rid.lower()}"
        else:
            k = "t:" + hashlib.sha256(t.lower().encode("utf-8")).hexdigest()
        if k in seen:
            continue
        seen.add(k)
        out.append({**r, "text": t})
    return out


def _extract_flipkart_regex_reviewtext(html: str) -> list:
    """
    Fallback when __NEXT_DATA__ / script JSON is escaped or fragmented:
    pull string values for reviewText* keys from raw HTML.
    """
    out: list = []
    if not html or "review" not in html.lower():
        return out
    for key in ("reviewText", "reviewTextOriginal", "reviewBody"):
        pat = re.compile(r'"%s"\s*:\s*"((?:[^"\\]|\\.)*)"' % re.escape(key))
        for m in pat.finditer(html):
            raw = m.group(1)
            try:
                t = json.loads('"' + raw + '"')
            except Exception:
                t = raw.replace("\\n", " ").replace('\\"', '"').replace("\\\\", "\\")
            t = re.sub(r"\s+", " ", str(t)).strip()
            if len(t) >= _scraper_min_review_chars() and not t.startswith("http"):
                snippet = html[m.end() : m.end() + 600]
                star = None
                for rpat in (
                    r'"rating"\s*:\s*([0-9]+(?:\.[0-9]+)?)',
                    r'"ratingValue"\s*:\s*([0-9]+(?:\.[0-9]+)?)',
                ):
                    rm = re.search(rpat, snippet)
                    if rm:
                        try:
                            star = float(rm.group(1))
                        except ValueError:
                            star = None
                        break
                out.append({"text": t, "stars": star})
    return out


def _flipkart_mobile_mirror_url(product_url: str) -> str | None:
    """Some regions serve lighter markup on m.flipkart.com."""
    p = urlparse(product_url)
    host = (p.netloc or "").lower()
    if host == "www.flipkart.com":
        return urlunparse((p.scheme or "https", "m.flipkart.com", p.path or "", "", p.query or "", ""))
    return None


def _flipkart_try_open_reviews(driver) -> None:
    """Click Reviews / All reviews so client-rendered review lists load."""
    try:
        cur = (driver.current_url or "").lower()
        if "product-reviews" in cur:
            return
        time.sleep(1.0)
        xpaths = (
            "//a[contains(translate(@href,'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz'),'product-reviews')]",
            "//a[contains(normalize-space(.),'All reviews')]",
            "//a[contains(normalize-space(.),'Customer Reviews')]",
        )
        for xp in xpaths:
            for el in driver.find_elements(By.XPATH, xp)[:6]:
                try:
                    if el.is_displayed():
                        driver.execute_script("arguments[0].scrollIntoView({block:'center'});", el)
                        time.sleep(0.4)
                        driver.execute_script("arguments[0].click();", el)
                        time.sleep(4.0)
                        return
                except Exception:
                    continue
    except Exception:
        pass


def _flipkart_scroll_inner_containers(driver) -> None:
    """Scroll overflow containers (Flipkart often puts reviews in a scrollable column)."""
    try:
        driver.execute_script(
            """
            var nodes = document.querySelectorAll('div,section,main,article');
            for (var i = 0; i < nodes.length; i++) {
                var el = nodes[i];
                var st = window.getComputedStyle(el);
                if ((st.overflowY === 'auto' || st.overflowY === 'scroll') && el.scrollHeight > el.clientHeight + 80) {
                    el.scrollTop = el.scrollHeight;
                }
            }
            """
        )
        time.sleep(0.9)
    except Exception:
        pass


def _flipkart_send_end_key_scroll(driver, times: int = 28) -> None:
    """Lazy-loaded reviews often respond to keyboard End more reliably than window.scrollTo."""
    try:
        body = driver.find_element(By.TAG_NAME, "body")
        for _ in range(times):
            body.send_keys(Keys.END)
            time.sleep(0.22)
    except Exception:
        pass


def _flipkart_click_next_reviews_page(driver) -> bool:
    """Best-effort pagination on the reviews listing."""
    xpaths = (
        "//a[@aria-label='Next Page']",
        "//a[contains(translate(@aria-label,'NEXT','next'),'next')]",
        "//a[contains(.,'Next Page')]",
        "//nav//a[contains(.,'Next')]",
    )
    for xp in xpaths:
        try:
            for el in driver.find_elements(By.XPATH, xp)[:6]:
                try:
                    if not el.is_displayed():
                        continue
                    driver.execute_script("arguments[0].scrollIntoView({block:'center'});", el)
                    time.sleep(0.3)
                    driver.execute_script("arguments[0].click();", el)
                    time.sleep(3.0)
                    return True
                except Exception:
                    continue
        except Exception:
            continue
    return False


def _flipkart_reviews_from_network_logs(driver):
    """
    Flipkart loads many reviews via XHR; they never appear in document.documentElement.innerHTML.
    Pull JSON bodies from Chrome DevTools Protocol (requires performance logging enabled).
    """
    out: list = []
    if os.environ.get("FLIPKART_NETWORK_LOGS", "1").strip().lower() in ("0", "false", "no"):
        return out
    try:
        logs = driver.get_log("performance")
    except Exception as e:
        logger.debug("[Flipkart] performance log unavailable: %s", e)
        return out

    candidates = []
    for entry in logs:
        try:
            msg = json.loads(entry.get("message", "{}"))
            m = msg.get("message", {})
            if m.get("method") != "Network.responseReceived":
                continue
            params = m.get("params") or {}
            response = params.get("response") or {}
            url = (response.get("url") or "").lower()
            mime = (response.get("mimeType") or "").lower()
            if "flipkart" not in url:
                continue
            if "json" not in mime and "javascript" not in mime and "text" not in mime:
                continue
            if not any(
                k in url
                for k in (
                    "review",
                    "rating",
                    "product",
                    "aggregat",
                    "social",
                    "list",
                    "/api/",
                    "/1/",
                    "browse",
                    "swidget",
                    "retail",
                    "rukmini",
                    "4.se",
                    "discover",
                )
            ):
                continue
            rid = params.get("requestId")
            if rid:
                candidates.append((rid, url))
        except Exception:
            continue

    try:
        max_bodies = int((os.environ.get("FLIPKART_NETWORK_BODY_MAX") or "45").strip() or "45")
    except ValueError:
        max_bodies = 45
    max_bodies = max(5, min(max_bodies, 120))

    candidates.sort(key=lambda pair: _flipkart_network_url_priority(pair[1]))
    seen: set[str] = set()
    fetched = 0
    for rid, url in candidates:
        if fetched >= max_bodies:
            break
        if rid in seen:
            continue
        seen.add(rid)
        try:
            body = driver.execute_cdp_cmd("Network.getResponseBody", {"requestId": rid})
            fetched += 1
            text = body.get("body") or ""
            if body.get("base64Encoded"):
                import base64

                text = base64.b64decode(text).decode("utf-8", errors="replace")
            if not text or len(text) < 40:
                continue
            tl = text.lower()
            if "reviewtext" not in tl and not any(
                x in tl for x in ('"reviews"', "reviewid", "reviewername", '"text":"', "reviewrating")
            ):
                continue
            try:
                data = json.loads(text)
            except Exception:
                continue
            chunk: list = []
            _walk_flipkart_json_for_reviews(data, chunk)
            if chunk:
                logger.info("[Flipkart] network JSON %s -> %s review snippets", url[:100], len(chunk))
            out.extend(chunk)
        except Exception as e:
            logger.debug("[Flipkart] skip response %s: %s", url[:90], e)
            continue

    return out


def _flipkart_enable_network_capture(driver) -> None:
    try:
        driver.execute_cdp_cmd("Network.enable", {})
    except Exception as e:
        logger.debug("[Flipkart] Network.enable: %s", e)


def _flipkart_collect_from_page(driver, include_network: bool = True):
    page_source = driver.page_source or ""
    embedded = _extract_flipkart_embedded_json(page_source)
    regex_hits = _extract_flipkart_regex_reviewtext(page_source)
    soup = BeautifulSoup(page_source, "html.parser")
    dom = _extract_flipkart_reviews(soup)
    net = _flipkart_reviews_from_network_logs(driver) if include_network else []
    return _dedupe_review_texts(embedded + dom + regex_hits + net)


def _flipkart_expand_reviews_in_page(driver) -> None:
    """
    Flipkart often loads a handful of reviews first; more appear after scroll / 'View more' / 'See all'.
    """
    try:
        max_rounds = int((os.environ.get("FLIPKART_LOAD_MORE_ROUNDS") or "6").strip() or "6")
    except ValueError:
        max_rounds = 6
    for round_i in range(max_rounds):
        prev_snapshot = len(driver.page_source or "")
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(1.0)
        clicked = False
        for xp in (
            "//button[contains(., 'View more')]",
            "//button[contains(., 'VIEW MORE')]",
            "//span[contains(., 'View more')]",
            "//button[contains(., 'See all')]",
            "//button[contains(., 'SEE ALL')]",
            "//*[contains(., 'View all reviews')]",
            "//*[contains(., 'Read all')]",
        ):
            try:
                for el in driver.find_elements(By.XPATH, xp)[:8]:
                    try:
                        if el.is_displayed() and el.is_enabled():
                            driver.execute_script("arguments[0].scrollIntoView({block:'center'});", el)
                            time.sleep(0.35)
                            driver.execute_script("arguments[0].click();", el)
                            clicked = True
                            time.sleep(2.2)
                            break
                    except Exception:
                        continue
                if clicked:
                    break
            except Exception:
                continue
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(1.0)
        new_snapshot = len(driver.page_source or "")
        if not clicked and new_snapshot < prev_snapshot + 120 and round_i >= 3:
            break


def _extract_generic_reviews(soup):
    reviews = []
    for tag in soup.find_all('span'):
        text = tag.get_text(separator=' ', strip=True)
        if len(text) > 40:
            reviews.append({"text": text, "stars": None})
    return reviews


def _create_flipkart_webdriver():
    """Prefer undetected-chromedriver (harder for Flipkart to flag than stock Selenium)."""
    headless = os.environ.get("FLIPKART_SELENIUM_HEADLESS", "1").strip().lower() not in ("0", "false", "no")
    use_uc = os.environ.get("FLIPKART_USE_UNDETECTED_CHROME", "1").strip().lower() not in ("0", "false", "no")
    if use_uc:
        try:
            import undetected_chromedriver as uc

            opts = uc.ChromeOptions()
            opts.add_argument("--window-size=1920,1080")
            opts.add_argument("--lang=en-US,en")
            opts.add_argument("--disable-blink-features=AutomationControlled")
            if headless:
                opts.add_argument("--headless=new")
                opts.add_argument("--disable-gpu")
                opts.add_argument("--no-sandbox")
                opts.add_argument("--disable-dev-shm-usage")
            opts.set_capability("goog:loggingPrefs", {"performance": "ALL", "browser": "OFF"})
            driver = uc.Chrome(options=opts, use_subprocess=True)
            driver.set_page_load_timeout(60)
            _flipkart_enable_network_capture(driver)
            logger.info("[Flipkart] Using undetected-chromedriver (headless=%s)", headless)
            return driver
        except Exception as e:
            logger.warning("[Flipkart] undetected-chromedriver failed (%s); using stock Chrome + webdriver-manager", e)

    chrome_options = Options()
    if headless:
        chrome_options.add_argument("--headless=new")
        chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    chrome_options.add_argument("--disable-blink-features=AutomationControlled")
    chrome_options.add_argument("--start-maximized")
    chrome_options.add_argument("--window-size=1920,1080")
    chrome_options.add_argument("--lang=en-US,en")
    _chrome_profile = os.path.join(tempfile.gettempdir(), "sentiment_flipkart_chrome")
    chrome_options.add_argument(f"--user-data-dir={_chrome_profile}")
    chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
    chrome_options.add_experimental_option("useAutomationExtension", False)
    chrome_options.add_argument("--disable-extensions")
    chrome_options.add_argument(
        "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
    chrome_options.set_capability("goog:loggingPrefs", {"performance": "ALL", "browser": "OFF"})
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=chrome_options)
    driver.set_page_load_timeout(60)
    try:
        driver.execute_cdp_cmd(
            "Page.addScriptToEvaluateOnNewDocument",
            {"source": "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"},
        )
    except Exception as cdp_e:
        logger.debug("[Selenium] CDP patch skipped: %s", cdp_e)
    _flipkart_enable_network_capture(driver)
    logger.info("[Flipkart] Using stock Chrome + webdriver-manager (headless=%s)", headless)
    return driver


def _scrape_flipkart_selenium(url):
    """Scrape Flipkart reviews using Selenium to bypass anti-bot measures"""
    driver = None

    try:
        wait_s = float((os.environ.get("FLIPKART_SELENIUM_PAGE_WAIT") or "8").strip() or "8")
        driver = _create_flipkart_webdriver()

        skip_mobile = (os.environ.get("FLIPKART_SKIP_MOBILE_URL") or "1").strip().lower() not in (
            "0",
            "false",
            "no",
        )
        # Product page first (often more SSR / embedded snippets in headless than /product-reviews/ alone).
        # Then reviews tab; optional m.flipkart mirror (slow — off by default).
        urls: list = []
        alt = _flipkart_reviews_tab_url(url)
        urls.append(url)
        if alt and alt.rstrip("/") != url.rstrip("/"):
            urls.append(alt)
        if not skip_mobile:
            mob = _flipkart_mobile_mirror_url(url)
            if mob:
                m_alt = _flipkart_reviews_tab_url(mob)
                if m_alt and m_alt.rstrip("/") != mob.rstrip("/"):
                    urls.append(m_alt)
                urls.append(mob)
        seen: set[str] = set()
        uniq_urls = []
        for u in urls:
            if u in seen:
                continue
            seen.add(u)
            uniq_urls.append(u)

        try:
            harvest_passes = int((os.environ.get("FLIPKART_REVIEW_HARVEST_PASSES") or "4").strip() or "4")
        except ValueError:
            harvest_passes = 4
        harvest_passes = max(1, min(harvest_passes, 15))
        try:
            end_key_times = int((os.environ.get("FLIPKART_END_KEY_SCROLLS") or "14").strip() or "14")
        except ValueError:
            end_key_times = 14
        end_key_times = max(6, min(end_key_times, 48))
        try:
            bottom_loops = int((os.environ.get("FLIPKART_BOTTOM_SCROLL_LOOPS") or "4").strip() or "4")
        except ValueError:
            bottom_loops = 4
        bottom_loops = max(2, min(bottom_loops, 20))

        net_every = int((os.environ.get("FLIPKART_NETWORK_LOGS_EVERY_NTH_PASS") or "1").strip() or "1")
        net_every = max(1, min(net_every, 5))

        stop_at = _flipkart_scrape_stop_at()
        all_reviews: list = []
        harvest_done = False
        for u in uniq_urls:
            if harvest_done:
                break
            logger.info("[Selenium] Navigating to %s", u)
            driver.get(u)
            WebDriverWait(driver, 40).until(EC.presence_of_element_located((By.TAG_NAME, "body")))
            time.sleep(wait_s)
            try:
                extra = float((os.environ.get("FLIPKART_PRODUCT_REVIEWS_EXTRA_WAIT") or "4").strip() or "4")
            except ValueError:
                extra = 4.0
            if "product-reviews" in (u or "").lower():
                time.sleep(max(0.0, min(extra, 25.0)))
            _flipkart_try_open_reviews(driver)

            expected_total = _flipkart_expected_review_count_from_html(driver.page_source or "")
            if expected_total:
                logger.info("[Selenium] Page advertises ~%s ratings/reviews", expected_total)

            prev_count = -1
            stagnant = 0
            for p in range(harvest_passes):
                _flipkart_send_end_key_scroll(driver, times=end_key_times)
                for _ in range(bottom_loops):
                    driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                    time.sleep(0.45)
                _flipkart_scroll_inner_containers(driver)
                _flipkart_expand_reviews_in_page(driver)
                include_net = (p % net_every) == 0
                chunk = _flipkart_collect_from_page(driver, include_network=include_net)
                all_reviews = _dedupe_review_texts(all_reviews + chunk)
                n_after = len(all_reviews)
                logger.info(
                    "[Selenium] pass=%s url=%s chunk=%s total_unique=%s",
                    p + 1,
                    u[:90] + ("…" if len(u) > 90 else ""),
                    len(chunk),
                    n_after,
                )
                if stop_at > 0 and n_after >= stop_at:
                    logger.info("[Selenium] Reached FLIPKART_SCRAPE_STOP_AT=%s; finishing early", stop_at)
                    harvest_done = True
                    break
                if expected_total and n_after >= expected_total:
                    logger.info(
                        "[Selenium] Collected %s reviews (page target %s)", n_after, expected_total
                    )
                    harvest_done = True
                    break
                if n_after == prev_count:
                    stagnant += 1
                else:
                    stagnant = 0
                prev_count = n_after
                # Do not stop after 2 idle passes if we are still short of the page total.
                short_of_target = expected_total and n_after < expected_total
                if stagnant >= 3 and p >= 3 and not short_of_target:
                    break
                if p < harvest_passes - 1:
                    _flipkart_click_next_reviews_page(driver)

            # Paginate until no "Next" or we hit the advertised count.
            try:
                max_extra_pages = int((os.environ.get("FLIPKART_MAX_REVIEW_PAGES") or "30").strip() or "30")
            except ValueError:
                max_extra_pages = 30
            for _ in range(max(0, min(max_extra_pages, 50))):
                if expected_total and len(all_reviews) >= expected_total:
                    break
                if not _flipkart_click_next_reviews_page(driver):
                    break
                time.sleep(2.5)
                _flipkart_expand_reviews_in_page(driver)
                chunk = _flipkart_collect_from_page(driver, include_network=True)
                before = len(all_reviews)
                all_reviews = _dedupe_review_texts(all_reviews + chunk)
                if len(all_reviews) == before:
                    break

        all_reviews = _flipkart_merge_http_sources(url, all_reviews)
        logger.info("[Selenium] Found %s unique reviews (all URLs + passes + HTTP merge)", len(all_reviews))
        return all_reviews

    except Exception as e:
        logger.warning("[Selenium] Error: %s", e)
        return []
    finally:
        if driver:
            driver.quit()


def _flipkart_merge_http_sources(product_url: str, existing: list) -> list:
    """Merge JSON/HTML from HTTP so Selenium misses (e.g. last page) are still captured."""
    merged = list(existing or [])
    urls = [product_url]
    alt = _flipkart_reviews_tab_url(product_url)
    if alt and alt not in urls:
        urls.append(alt)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.flipkart.com/",
    }
    for u in urls:
        try:
            resp = requests.get(u, headers=headers, timeout=20)
            if resp.status_code >= 400:
                continue
            html = resp.text or ""
            merged = _dedupe_review_texts(
                merged
                + _extract_flipkart_embedded_json(html)
                + _extract_flipkart_regex_reviewtext(html)
                + _extract_flipkart_reviews(BeautifulSoup(html, "html.parser"))
            )
        except Exception as ex:
            logger.debug("[Flipkart] HTTP merge skip %s: %s", u[:80], ex)
    return merged


def _scrape_flipkart_requests(url):
    """Fallback method using requests for Flipkart"""
    user_agents = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.114 Safari/537.36",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.101 Safari/537.36"
    ]
    
    headers = {
        "User-Agent": random.choice(user_agents),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate", 
        "Sec-Fetch-Site": "none",
        "Cache-Control": "max-age=0",
        "Referer": "https://www.google.com/"
    }
    
    time.sleep(random.uniform(2, 5))
    
    session = requests.Session()
    session.headers.update(headers)
    
    try:
        response = session.get(url, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        return _extract_flipkart_reviews(soup)
    except:
        return []


def scrape_reviews(url, return_debug: bool = False):
    hostname = urlparse(url).hostname or ""
    debug: list[str] = []

    def _d(msg: str) -> None:
        debug.append(msg)
        logger.info(msg)

    _d(f"[scrape_reviews] Detected hostname: {hostname or '(unknown)'}")

    try:
        reviews = []
        if 'amazon.' in hostname:
            _d("[scrape_reviews] Using Amazon scraper (requests + BeautifulSoup)")
            reviews = _extract_amazon_reviews_soup(url)
        elif 'flipkart.' in hostname:
            _d("[scrape_reviews] Using Flipkart Selenium scraper (full harvest + HTTP merge)")
            reviews = _scrape_flipkart_selenium(url)
            if not reviews:
                _d("[scrape_reviews] Selenium found no reviews, trying requests fallback...")
                reviews = _flipkart_merge_http_sources(url, _scrape_flipkart_requests(url))
        elif _is_solebazaar_netlify_host(hostname):
            _d("[scrape_reviews] Using SoleBazaar / Netlify shop scraper (CSV + Selenium)")
            reviews = _scrape_solebazaar_reviews(url, debug=debug)
            if not reviews:
                _d("[scrape_reviews] SoleBazaar scrapers found no reviews, trying generic fallback...")
                reviews = _extract_generic_reviews_soup(url)
        else:
            _d(f"Using generic scraper for hostname: {hostname}")
            reviews = _extract_generic_reviews_soup(url)

        if not reviews:
            raise Exception(f"No reviews found at URL: {url}")

        _d(f"[scrape_reviews] Successfully scraped {len(reviews)} reviews")
        if return_debug:
            return reviews, "\n".join(debug)
        return reviews
    except Exception as e:
        if return_debug:
            debug.append(f"[scrape_reviews] error: {e}")
            return [], "\n".join(debug)
        raise Exception(f"Failed to scrape URL: {str(e)}")


def _is_solebazaar_netlify_host(hostname: str) -> bool:
    host = (hostname or "").lower()
    return (
        "netlify.app" in host
        or "solebazaar" in host
        or "shoes-ai" in host
        or "shopsense-ai" in host
        or host in ("shoes-ai.netlify.app", "shopsense-ai.netlify.app")
    )


def _solebazaar_product_id_from_url(url: str) -> str | None:
    """
    Product links use ?product=<id> (e.g. https://shoes-ai.netlify.app/?product=1).
    Also supports #product=1 and /product/12 style paths.
    """
    parsed = urlparse(url or "")
    product_id = (parse_qs(parsed.query).get("product") or [None])[0]
    if product_id is not None and str(product_id).strip():
        return str(product_id).strip()
    frag = parsed.fragment or ""
    if "product=" in frag:
        product_id = (parse_qs(frag).get("product") or [None])[0]
        if product_id is not None and str(product_id).strip():
            return str(product_id).strip()
    m = re.search(r"/product[s]?/(\d+)", parsed.path or "", re.I)
    if m:
        return m.group(1)
    return None


def _solebazaar_site_base(url: str) -> str:
    parsed = urlparse(url or "")
    scheme = parsed.scheme or "https"
    netloc = parsed.netloc or "shoes-ai.netlify.app"
    return f"{scheme}://{netloc}".rstrip("/")


# shopsense-ai has no csv_reviews_data.js; shoes-ai hosts the shared SoleBazaar CSV bundle.
_SOLEBAZAAR_CSV_MIRROR_BASES = (
    "https://shoes-ai.netlify.app",
)


def _solebazaar_csv_fetch_headers() -> dict:
    return {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "*/*",
    }


def _parse_solebazaar_csv_body(body: str, product_id: str) -> list:
    """Parse window.__PRODUCT_REVIEWS_BY_ID from csv_reviews_data.js text."""
    marker = "window.__PRODUCT_REVIEWS_BY_ID"
    idx = body.find(marker)
    if idx < 0:
        return []

    json_part = body[idx + len(marker) :].lstrip()
    if json_part.startswith("="):
        json_part = json_part[1:].lstrip()
    json_part = json_part.strip().rstrip(";").strip()

    try:
        by_id, _end = json.JSONDecoder().raw_decode(json_part)
    except json.JSONDecodeError:
        return []

    if not isinstance(by_id, dict):
        return []

    items = by_id.get(str(product_id)) or by_id.get(product_id)
    if not isinstance(items, list):
        return []

    reviews = []
    min_len = _scraper_min_review_chars()
    for idx, row in enumerate(items):
        if not isinstance(row, dict):
            continue
        user = re.sub(r"\s+", " ", str(row.get("user") or "Customer")).strip()
        text = re.sub(r"\s+", " ", str(row.get("text") or "")).strip()
        stars = row.get("stars")
        try:
            stars = float(stars) if stars is not None else None
        except (TypeError, ValueError):
            stars = None
        if len(text) < min_len:
            if stars is not None:
                text = f"{int(stars) if stars == int(stars) else stars} star rating (no written review)"
            else:
                continue
        reviews.append(
            {
                "text": text,
                "stars": stars,
                "user": user,
                "source": "solebazaar_csv",
                # Unique id per CSV row — site shows duplicate texts ("Good", etc.) as separate reviews.
                "reviewId": f"sb-{product_id}-csv-{idx}",
            }
        )
    return reviews


def _solebazaar_api_base_urls(site_url: str) -> list[str]:
    """API bases for user-submitted reviews (same as script.js resolveApiBaseUrl)."""
    bases: list[str] = []
    env_base = (os.environ.get("SOLEBAZAAR_API_BASE") or "").strip().rstrip("/")
    if env_base:
        bases.append(env_base)
    site = _solebazaar_site_base(site_url).rstrip("/")
    if site and site not in bases:
        bases.append(site)
    for fallback in ("http://127.0.0.1:5000", "http://127.0.0.1:5001"):
        if fallback not in bases:
            bases.append(fallback)
    return bases


def _scrape_solebazaar_stored_api_reviews(
    url: str, product_id: str, debug: list[str] | None = None
) -> list:
    """Fetch reviews saved via the site's POST /api/products/<id>/reviews (shown in the modal)."""
    if debug is None:
        debug = []
    if not product_id:
        return []

    headers = _solebazaar_csv_fetch_headers()
    for base in _solebazaar_api_base_urls(url):
        api_url = f"{base}/api/products/{product_id}/reviews"
        try:
            response = requests.get(api_url, timeout=12, headers=headers)
            if response.status_code == 404:
                continue
            response.raise_for_status()
            payload = response.json()
            rows = payload.get("reviews") if isinstance(payload, dict) else None
            if not isinstance(rows, list):
                continue
            out = []
            min_len = _scraper_min_review_chars()
            for idx, row in enumerate(rows):
                if not isinstance(row, dict):
                    continue
                user = re.sub(r"\s+", " ", str(row.get("user") or "Customer")).strip()
                text = re.sub(r"\s+", " ", str(row.get("text") or "")).strip()
                stars = row.get("stars")
                try:
                    stars = float(stars) if stars is not None else None
                except (TypeError, ValueError):
                    stars = None
                if len(text) < min_len and stars is not None:
                    text = f"{int(stars) if stars == int(stars) else stars} star rating (no written review)"
                if len(text) < min_len:
                    continue
                out.append(
                    {
                        "text": text,
                        "stars": stars,
                        "user": user,
                        "source": "solebazaar_api",
                        "reviewId": f"sb-{product_id}-api-{idx}",
                    }
                )
            if out:
                debug.append(f"[SoleBazaar] API: {len(out)} stored reviews from {api_url}")
                logger.info("[SoleBazaar] API: %s reviews for product %s via %s", len(out), product_id, base)
                return out
        except Exception as ex:
            debug.append(f"[SoleBazaar] API: skip {api_url} ({ex})")
            logger.debug("[SoleBazaar] API fetch failed %s: %s", api_url, ex)
    return []


def _solebazaar_content_key(row: dict) -> str:
    """Key for matching the same review across CSV vs Selenium re-harvest."""
    user = re.sub(r"\s+", " ", str(row.get("user") or "")).strip().lower()
    text = re.sub(r"\s+", " ", str(row.get("text") or "")).strip().lower()
    stars = row.get("stars")
    try:
        star_part = str(float(stars)) if stars is not None else ""
    except (TypeError, ValueError):
        star_part = ""
    return f"{user}|{text}|{star_part}"


def _solebazaar_normalize_rows(rows: list) -> list:
    """Normalize text; never drop CSV/API rows (site counts every index)."""
    min_len = _scraper_min_review_chars()
    out = []
    for r in rows:
        text = re.sub(r"\s+", " ", str(r.get("text") or "")).strip()
        rid = str(r.get("reviewId") or "")
        if len(text) < min_len:
            stars = r.get("stars")
            try:
                stars_f = float(stars) if stars is not None else None
            except (TypeError, ValueError):
                stars_f = None
            if stars_f is not None:
                text = f"{int(stars_f) if stars_f == int(stars_f) else stars_f} star rating (no written review)"
            elif rid.startswith("sb-"):
                user = re.sub(r"\s+", " ", str(r.get("user") or "Customer")).strip()
                text = f"Review by {user}" if user else "(Review text unavailable)"
            else:
                continue
        out.append({**r, "text": text})
    return out


def _solebazaar_merge_lists(canonical: list, *extra_sources: list) -> list:
    """
    Keep every canonical review. Extra sources (Selenium/JS/DOM) only add rows
    that are not already accounted for — fixes N-1 when re-harvest duplicates CSV.
    """
    from collections import Counter

    out = _solebazaar_normalize_rows(canonical)
    pool = Counter(_solebazaar_content_key(r) for r in out)

    for extra in extra_sources:
        for r in _solebazaar_normalize_rows(extra):
            ck = _solebazaar_content_key(r)
            if pool.get(ck, 0) > 0:
                pool[ck] -= 1
                continue
            rid = r.get("reviewId") or f"sb-extra-{len(out)}"
            out.append({**r, "reviewId": rid})
            pool[ck] = pool.get(ck, 0)

    return out


def _solebazaar_csv_raw_count(url: str, product_id: str) -> int:
    """How many reviews the bundled JS assigns to this product (authoritative count)."""
    bases: list[str] = []
    for candidate in (_solebazaar_site_base(url), *_SOLEBAZAAR_CSV_MIRROR_BASES):
        normalized = candidate.rstrip("/")
        if normalized not in bases:
            bases.append(normalized)
    headers = _solebazaar_csv_fetch_headers()
    for base in bases:
        try:
            response = requests.get(f"{base}/csv_reviews_data.js", timeout=30, headers=headers)
            response.raise_for_status()
            body = response.text
            marker = "window.__PRODUCT_REVIEWS_BY_ID"
            idx = body.find(marker)
            if idx < 0:
                continue
            json_part = body[idx + len(marker) :].lstrip()
            if json_part.startswith("="):
                json_part = json_part[1:].lstrip()
            by_id, _ = json.JSONDecoder().raw_decode(json_part.strip().rstrip(";"))
            if isinstance(by_id, dict):
                items = by_id.get(str(product_id)) or by_id.get(product_id)
                if isinstance(items, list):
                    return len(items)
        except Exception:
            continue
    return 0


def _dedupe_solebazaar_reviews(rows: list) -> list:
    """Preserve every row with a unique reviewId (matches SoleBazaar modal count)."""
    seen_ids: set[str] = set()
    out = []
    for r in rows:
        normalized = _solebazaar_normalize_rows([r])
        if not normalized:
            continue
        r = normalized[0]
        rid = r.get("reviewId")
        if rid:
            if rid in seen_ids:
                continue
            seen_ids.add(str(rid))
        out.append(r)
    return out


def _solebazaar_extract_dom_review(item, product_id: str, index: int) -> dict | None:
    """Read one #reviewList .review block (some rows lack a <p> but still count on the site)."""
    user_val = "Customer"
    text_val = ""
    try:
        user_el = item.find_element(By.TAG_NAME, "strong")
        user_val = (user_el.text or "Customer").strip() or "Customer"
    except Exception:
        pass
    try:
        text_el = item.find_element(By.TAG_NAME, "p")
        text_val = (text_el.text or "").strip()
    except Exception:
        pass
    if not text_val:
        full = re.sub(r"\s+", " ", (item.text or "")).strip()
        if user_val and full.startswith(user_val):
            full = full[len(user_val) :].strip(" -—|")
        # Drop star glyphs and filler words from the visible block text.
        text_val = re.sub(r"[★☆]+", "", full).strip()
        text_val = re.sub(r"^\d+\s*", "", text_val).strip()
    stars = (item.text or "").count("★")
    if not text_val and not stars:
        return None
    if not text_val and stars:
        text_val = f"{stars} star rating (no written review)"
    return {
        "text": text_val,
        "stars": stars if stars else None,
        "user": user_val,
        "source": "solebazaar_dom",
        "reviewId": f"sb-{product_id}-dom-{index}",
    }


def _scrape_solebazaar_csv_reviews(url: str, debug: list[str] | None = None) -> list:
    """
    SoleBazaar Netlify shops expose reviews in csv_reviews_data.js
    (window.__PRODUCT_REVIEWS_BY_ID). shoes-ai hosts the file; shopsense-ai
    uses the same product ids — fall back to the shoes-ai mirror when needed.
    """
    if debug is None:
        debug = []

    product_id = _solebazaar_product_id_from_url(url)
    if not product_id:
        debug.append("[SoleBazaar] CSV: URL must include ?product=<id> (e.g. …/?product=1)")
        return []

    bases: list[str] = []
    for candidate in (_solebazaar_site_base(url), *_SOLEBAZAAR_CSV_MIRROR_BASES):
        normalized = candidate.rstrip("/")
        if normalized not in bases:
            bases.append(normalized)

    headers = _solebazaar_csv_fetch_headers()
    for base in bases:
        csv_url = f"{base}/csv_reviews_data.js"
        try:
            response = requests.get(csv_url, timeout=30, headers=headers)
            response.raise_for_status()
            body = response.text
        except Exception as ex:
            debug.append(f"[SoleBazaar] CSV: failed to fetch {csv_url}: {ex}")
            logger.warning("[SoleBazaar] CSV fetch failed for %s: %s", csv_url, ex)
            continue

        reviews = _parse_solebazaar_csv_body(body, product_id)
        if reviews:
            debug.append(
                f"[SoleBazaar] CSV: {len(reviews)} reviews for product {product_id} (from {base})"
            )
            logger.info(
                "[SoleBazaar] CSV path: %s reviews for product %s via %s",
                len(reviews),
                product_id,
                base,
            )
            return reviews

        debug.append(f"[SoleBazaar] CSV: no reviews for product {product_id!r} in {csv_url}")

    return []


def _scrape_solebazaar_reviews(url: str, debug: list[str] | None = None) -> list:
    """
    SoleBazaar India (shoes-ai.netlify.app): merge CSV bundle + API-stored reviews,
    same as the site's loadAndRenderProductReviews(). Selenium fills gaps if counts differ.
    """
    if debug is None:
        debug = []
    product_id = _solebazaar_product_id_from_url(url)
    if not product_id:
        debug.append("[SoleBazaar] URL must include ?product=<id> (e.g. …/?product=1)")
        return []

    expected_csv = _solebazaar_csv_raw_count(url, product_id)
    csv_reviews = _scrape_solebazaar_csv_reviews(url, debug=debug)
    api_reviews = _scrape_solebazaar_stored_api_reviews(url, product_id, debug=debug)
    # Site modal order: API-stored first, then CSV bundle (keep every row).
    merged = _dedupe_solebazaar_reviews(api_reviews + csv_reviews)

    debug.append(
        f"[SoleBazaar] CSV+API: {len(merged)} reviews"
        + (f" (bundled CSV has {expected_csv})" if expected_csv else "")
    )

    target_total = expected_csv + len(api_reviews) if expected_csv else len(merged)
    need_selenium = expected_csv > 0 and len(merged) < target_total
    selenium_reviews = (
        _scrape_solebazaar_selenium(url, debug=debug, skip_if_count=0 if need_selenium else len(merged))
        if need_selenium
        else []
    )
    if selenium_reviews:
        before = len(merged)
        merged = _solebazaar_merge_lists(merged, selenium_reviews)
        if len(merged) > before:
            debug.append(f"[SoleBazaar] Selenium added {len(merged) - before} new reviews")

    if expected_csv and len([r for r in merged if str(r.get("reviewId", "")).find("-csv-") >= 0]) < expected_csv:
        debug.append("[SoleBazaar] Re-syncing full CSV bundle to match site count")
        merged = _dedupe_solebazaar_reviews(api_reviews + csv_reviews)

    if expected_csv:
        debug.append(f"[SoleBazaar] Final: {len(merged)} scraped (site CSV rows: {expected_csv})")

    return merged


def _scrape_solebazaar_selenium(
    url: str, debug: list[str] | None = None, skip_if_count: int = 0
):
    """
    Scraper for your SoleBazaar / Netlify demo shop.
    It mirrors the working logic in the separate scraper_api.py:
    - Open the page with Selenium so JS runs.
    - Ensure the review modal for the requested product is visible.
    - Harvest #reviewList .review blocks into plain {text, stars} rows.
    """
    if debug is None:
        debug = []

    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--window-size=1365,768")
    options.add_argument(
        "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )

    # Use webdriver-manager so ChromeDriver exists even on fresh machines.
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=options)
    driver.set_page_load_timeout(60)
    wait = WebDriverWait(driver, 25)

    product_id = _solebazaar_product_id_from_url(url)
    debug.append(f"[SoleBazaar] Parsed product_id={product_id!r}")

    if skip_if_count > 0 and product_id:
        try:
            csv_only = _scrape_solebazaar_csv_reviews(url, debug=[])
            api_only = _scrape_solebazaar_stored_api_reviews(url, product_id, debug=[])
            expected = len(_dedupe_solebazaar_reviews(api_only + csv_only))
            # expected equals raw CSV+API count (duplicate texts are kept)
            if skip_if_count >= expected and expected > 0:
                debug.append(
                    f"[SoleBazaar] Selenium skipped ({skip_if_count} >= expected {expected} from CSV+API)"
                )
                return []
        except Exception:
            pass

    try:
        debug.append(f"[SoleBazaar] Opening URL: {url}")
        driver.get(url)
        wait.until(EC.presence_of_element_located((By.TAG_NAME, "body")))
        # Product cards are rendered by script.js after csv_reviews_data.js loads.
        try:
            wait.until(lambda d: len(d.find_elements(By.CSS_SELECTOR, ".product-card")) > 0)
        except Exception:
            debug.append("[SoleBazaar] Timed out waiting for product grid")

        def modal_is_open(d):
            el = d.find_element(By.ID, "reviewModal")
            cls = el.get_attribute("class") or ""
            return "hidden" not in cls

        def reviews_loaded(d):
            review_list = d.find_element(By.ID, "reviewList")
            html = (review_list.get_attribute("innerHTML") or "").lower()
            if "loading reviews" in html:
                return False
            if d.find_elements(By.CSS_SELECTOR, "#reviewList .review"):
                return True
            return "no reviews yet" in html

        try:
            # ?product=<id> auto-opens the modal after ~150ms (see script.js).
            debug.append("[SoleBazaar] Waiting for modal to be open...")
            wait.until(modal_is_open)
        except Exception:
            debug.append("[SoleBazaar] Modal not open yet; clicking product card...")
            cards = driver.find_elements(By.CSS_SELECTOR, ".product-card")
            target = None
            if product_id:
                for card in cards:
                    if (card.get_attribute("data-product-id") or "").strip() == str(product_id):
                        target = card
                        break
            if not target and cards:
                target = cards[0]
            if target:
                driver.execute_script("arguments[0].scrollIntoView({block:'center'});", target)
                time.sleep(0.3)
                target.click()
            wait.until(modal_is_open)

        debug.append("[SoleBazaar] Waiting for reviews to finish loading...")
        WebDriverWait(driver, 45).until(reviews_loaded)
        # loadAndRenderProductReviews() fetches /api/products/<id>/reviews asynchronously.
        time.sleep(2.5)

        reviews = []
        if product_id:
            try:
                js_rows = driver.execute_async_script(
                    """
                    const pid = String(arguments[0]);
                    const done = arguments[arguments.length - 1];
                    (async () => {
                      try {
                        let stored = [];
                        const origin = window.location.origin;
                        const bases = [];
                        if (typeof window.__API_BASE_URL === 'string' && window.__API_BASE_URL.trim()) {
                          bases.push(window.__API_BASE_URL.trim().replace(/\\/+$/, ''));
                        }
                        bases.push(origin, 'http://127.0.0.1:5000', 'http://127.0.0.1:5001');
                        for (const base of bases) {
                          try {
                            const res = await fetch(base + '/api/products/' + encodeURIComponent(pid) + '/reviews');
                            if (res.ok) {
                              const payload = await res.json();
                              stored = Array.isArray(payload.reviews) ? payload.reviews : [];
                              if (stored.length) break;
                            }
                          } catch (e) { /* try next base */ }
                        }
                        const byId = window.__PRODUCT_REVIEWS_BY_ID || {};
                        const csv = Array.isArray(byId[pid]) ? byId[pid] : [];
                        const combined = stored.concat(csv);
                        done(combined.map((r) => ({
                          text: String(r.text || ''),
                          stars: r.stars != null ? Number(r.stars) : null,
                          user: String(r.user || 'Customer'),
                        })));
                      } catch (e) {
                        done([]);
                      }
                    })();
                    """,
                    str(product_id),
                )
                if isinstance(js_rows, list) and js_rows:
                    for jidx, row in enumerate(js_rows):
                        if not isinstance(row, dict):
                            continue
                        text = re.sub(r"\s+", " ", str(row.get("text") or "")).strip()
                        if text:
                            reviews.append(
                                {
                                    "text": text,
                                    "stars": row.get("stars"),
                                    "user": row.get("user") or "Customer",
                                    "source": "solebazaar_js",
                                    "reviewId": f"sb-{product_id}-js-{jidx}",
                                }
                            )
                    debug.append(f"[SoleBazaar] JS bundle+API: {len(reviews)} reviews")
            except Exception as ex:
                debug.append(f"[SoleBazaar] JS harvest failed: {ex}")

        # Scroll review list (tall modals) then harvest DOM as fallback.
        try:
            review_list = driver.find_element(By.ID, "reviewList")
            for _ in range(8):
                driver.execute_script(
                    "arguments[0].scrollTop = arguments[0].scrollHeight;", review_list
                )
                time.sleep(0.35)
        except Exception:
            pass

        review_items = driver.find_elements(By.CSS_SELECTOR, "#reviewList .review")
        for didx, item in enumerate(review_items):
            row = _solebazaar_extract_dom_review(item, str(product_id), didx)
            if row:
                reviews.append(row)

        reviews = _solebazaar_normalize_rows(reviews)
        debug.append(f"[SoleBazaar] DOM blocks found: {len(review_items)}, extracted: {len(reviews)}")
        logger.info("[SoleBazaar] harvested %s reviews from modal", len(reviews))
        debug.append(f"[SoleBazaar] Selenium total unique: {len(reviews)} reviews")
        return reviews
    except Exception as e:
        logger.warning("[SoleBazaar] Selenium error: %s", e)
        debug.append(f"[SoleBazaar] Selenium error: {e}")
        return []
    finally:
        driver.quit()


def _extract_amazon_reviews_soup(url):
    """Extract Amazon reviews using requests + BeautifulSoup"""
    user_agents = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.114 Safari/537.36",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.101 Safari/537.36"
    ]
    
    headers = {
        "User-Agent": random.choice(user_agents),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate", 
        "Sec-Fetch-Site": "none",
        "Cache-Control": "max-age=0",
        "Referer": "https://www.google.com/"
    }
    
    time.sleep(random.uniform(2, 5))
    
    session = requests.Session()
    session.headers.update(headers)
    
    try:
        response = session.get(url, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        return _extract_amazon_reviews(soup)
    except Exception as e:
        raise Exception(f"Amazon scraping failed: {e}")


def _extract_generic_reviews_soup(url):
    """Extract generic reviews using requests + BeautifulSoup"""
    user_agents = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.114 Safari/537.36",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.101 Safari/537.36"
    ]
    
    headers = {
        "User-Agent": random.choice(user_agents),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate", 
        "Sec-Fetch-Site": "none",
        "Cache-Control": "max-age=0",
        "Referer": "https://www.google.com/"
    }
    
    time.sleep(random.uniform(2, 5))
    
    session = requests.Session()
    session.headers.update(headers)
    
    try:
        response = session.get(url, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        return _extract_generic_reviews(soup)
    except Exception as e:
        raise Exception(f"Generic scraping failed: {e}")