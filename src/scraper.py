
import os
import time
import logging
import requests
import pandas as pd

from bs4 import BeautifulSoup
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ==========================================
# CONFIGURATION
# ==========================================

BASE_URL = "https://books.toscrape.com/"

START_URL = urljoin(
    BASE_URL,
    "catalogue/page-1.html"
)

USER_AGENT = "DS-C3-DataPipeline/1.0 (Educational Project)"

DELAY = 0.5

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RAW_DATA_DIR = os.path.join(
    BASE_DIR, "data", "raw"
)

OUTPUT_FILE = os.path.join(
    RAW_DATA_DIR, "scraped_books.csv"
)


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ==========================================
# REQUEST SESSION
# ==========================================

session = requests.Session()

session.headers.update({
    "User-Agent": USER_AGENT
})

retry_strategy = Retry(
    total=3,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"]
)

adapter = HTTPAdapter(
    max_retries=retry_strategy
)

session.mount("https://", adapter)


# ==========================================
# CHECK ROBOTS.TXT
# ==========================================

def check_robots():

    robots_url = urljoin(BASE_URL, "robots.txt")

    response = session.get(
        robots_url,
        timeout=15
    )

    if response.status_code == 200:

        parser = RobotFileParser()

        parser.set_url(robots_url)

        parser.parse(response.text.splitlines())

        if not parser.can_fetch(USER_AGENT, START_URL):

            raise PermissionError(
                "robots.txt does not permit scraping."
            )

        logger.info("robots.txt permission verified.")

        return parser

    elif response.status_code == 404:

        logger.warning("robots.txt not found.")

        return None

    else:

        raise RuntimeError(
            f"Could not verify robots.txt: HTTP {response.status_code}"
        )


# ==========================================
# GET PAGE
# ==========================================

def get_page(url):

    try:

        response = session.get(
            url,
            timeout=20
        )

        response.raise_for_status()

        return BeautifulSoup(
            response.text,
            "lxml"
        )

    except requests.RequestException as error:

        logger.error(
            "Failed to fetch %s: %s",
            url,
            error
        )

        return None


# ==========================================
# EXTRACT CATEGORY LINKS
# ==========================================

def extract_categories(soup):

    categories = []

    category_links = soup.select(
        "div.side_categories ul li ul li a"
    )

    for link in category_links:

        category_name = link.get_text(strip=True)

        category_url = urljoin(
            START_URL,
            link.get("href")
        )

        categories.append({
            "category": category_name,
            "url": category_url
        })

    return categories


# ==========================================
# EXTRACT BOOK DETAILS
# ==========================================

def extract_books(soup, category, page_url):

    books = []

    book_cards = soup.select(
        "article.product_pod"
    )

    for book in book_cards:

        try:

            title = book.h3.a["title"]

            price = book.select_one(
                ".price_color"
            ).get_text(strip=True)

            rating_class = book.select_one(
                ".star-rating"
            )["class"]

            rating = rating_class[1]

            availability = book.select_one(
                ".availability"
            ).get_text(strip=True)

            product_url = urljoin(
                page_url,
                book.h3.a["href"]
            )

            image_url = urljoin(
                page_url,
                book.select_one("img")["src"]
            )

            books.append({

                "title": title,

                "price": price,

                "rating": rating,

                "availability": availability,

                "category": category,

                "product_url": product_url,

                "image_url": image_url

            })

        except (
            AttributeError,
            KeyError,
            TypeError,
            IndexError
        ) as error:

            logger.warning(
                "Skipping malformed book: %s",
                error
            )

    return books


# ==========================================
# SCRAPE CATEGORY PAGES
# ==========================================

def scrape_category(category, category_url, robots_parser):

    category_books = []

    current_url = category_url

    page_number = 1

    while current_url:

        if robots_parser and not robots_parser.can_fetch(
            USER_AGENT,
            current_url
        ):

            raise PermissionError(
                f"robots.txt disallows: {current_url}"
            )

        logger.info(
            "Category: %s | Page: %s",
            category,
            page_number
        )

        soup = get_page(current_url)

        if soup is None:

            logger.warning(
                "Could not scrape category page: %s",
                current_url
            )

            break

        page_books = extract_books(
            soup,
            category,
            current_url
        )

        category_books.extend(page_books)

        next_button = soup.select_one(
            "li.next a"
        )

        if next_button:

            current_url = urljoin(
                current_url,
                next_button["href"]
            )

        else:

            current_url = None

        page_number += 1

        if current_url:

            time.sleep(DELAY)

    logger.info(
        "%s books collected from category %s",
        len(category_books),
        category
    )

    return category_books


# ==========================================
# MAIN SCRAPING FUNCTION
# ==========================================

def scrape_books():

    os.makedirs(
        RAW_DATA_DIR,
        exist_ok=True
    )

    robots_parser = check_robots()

    logger.info("Loading catalogue page...")

    soup = get_page(START_URL)

    if soup is None:

        raise RuntimeError(
            "Unable to load catalogue page."
        )

    categories = extract_categories(soup)

    if not categories:

        raise RuntimeError(
            "No categories found on catalogue page."
        )

    logger.info(
        "Total categories found: %s",
        len(categories)
    )

    all_books = []

    for index, item in enumerate(categories, start=1):

        logger.info(
            "Processing category %s/%s: %s",
            index,
            len(categories),
            item["category"]
        )

        category_books = scrape_category(
            item["category"],
            item["url"],
            robots_parser
        )

        all_books.extend(category_books)

        time.sleep(DELAY)

    # ======================================
    # CREATE DATAFRAME
    # ======================================

    if not all_books:

        raise RuntimeError(
            "Scraping failed. No books collected."
        )

    df = pd.DataFrame(all_books)

    df.drop_duplicates(
        subset=["product_url"],
        inplace=True
    )

    df.reset_index(
        drop=True,
        inplace=True
    )

    # ======================================
    # SAVE DATA
    # ======================================

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8"
    )

    logger.info("Scraping completed successfully.")

    logger.info("Total books: %s", len(df))

    logger.info("Total categories: %s", df["category"].nunique())

    logger.info("Dataset saved: %s", OUTPUT_FILE)

    return df


# ==========================================
# EXECUTION
# ==========================================

if __name__ == "__main__":

    try:

        df = scrape_books()

        print("\n========== SCRAPING SUMMARY ==========")

        print("Total Books:", len(df))

        print("Total Columns:", len(df.columns))

        print("\nColumns:")

        print(df.columns.tolist())

        print("\nCategory Distribution:")

        print(df["category"].value_counts())

        print("\nMissing Categories:")

        print(df["category"].isna().sum())

        print("\nFirst 5 Records:")

        print(df.head())

    except Exception as error:

        logger.exception(
            "Scraping failed: %s",
            error
        )

        raise
