import os
import time
import uuid
import warnings

import requests
from requests.adapters import HTTPAdapter
from urllib3.exceptions import InsecureRequestWarning
from urllib3.util.retry import Retry

_MOBILE_UA = (
    "Mozilla/5.0 (Linux; Android 6.0; Nexus 5 Build/MRA58N) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/147.0.0.0 Mobile Safari/537.36"
)
_DESKTOP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/147.0.0.0 Safari/537.36"
)

REQUEST_TIMEOUT = int(os.environ.get("X591_TIMEOUT", "30"))
# 591's cert is missing Subject Key Identifier; TLS verification is disabled only
# when explicitly requested (sandbox / firewalled test networks).
VERIFY_SSL = os.environ.get("RENT591_SSL_VERIFY", "1").lower() not in ("0", "false", "no")


class Client591:
    _SALE_URL = "https://bff-house.591.com.tw/v1/touch/sale/list"
    _DETAIL_URL = "https://bff-house.591.com.tw/v1/touch/sale/detail"
    _RENT_URL = "https://bff-house.591.com.tw/v3/web/rent/list"
    _RENT_DETAIL_URL = "https://bff-house.591.com.tw/v2/web/rent/detail"

    def __init__(self, device_id: str | None = None) -> None:
        self._device_id = device_id or uuid.uuid4().hex
        self._session = requests.Session()
        self._session.headers.update(
            {
                "user-agent": _MOBILE_UA,
                "device": "touch",
                "deviceid": self._device_id,
                "origin": "https://m.591.com.tw",
                "referer": "https://m.591.com.tw/",
                "accept": "application/json, text/plain, */*",
                "accept-language": "zh-TW,zh;q=0.9,en;q=0.8",
            }
        )
        self._session.cookies.set("T591_TOKEN", self._device_id)
        # Backoff + retry on transient failures (429 anti-bot, 5xx, connect errors).
        retry = Retry(
            total=3,
            connect=3,
            read=3,
            status=3,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
        )
        self._session.mount("https://", HTTPAdapter(max_retries=retry))
        self._session.verify = VERIFY_SSL
        if not VERIFY_SSL:
            warnings.filterwarnings("ignore", category=InsecureRequestWarning)
        self._warmed = False

    def _warmup(self) -> None:
        """Prime WAF cookies (T591SSO/i18next) by visiting the site origin.

        GitHub-hosted runner IPs are heavily flagged by 591's CloudFront WAF, which
        returns 403 on a cold API call. A warm-up GET against the site establishes
        the session cookies that let the subsequent API call through.
        """
        if self._warmed:
            return
        try:
            self._session.get("https://m.591.com.tw/", timeout=REQUEST_TIMEOUT)
        except requests.RequestException:
            pass  # warm-up is best-effort; the API call still carries base headers
        self._warmed = True

    def _get_api(self, url: str, params: dict) -> dict:
        """GET an API endpoint with warm-up + jittered retry on WAF 403."""
        import random as _random

        self._warmup()
        last: Exception | None = None
        for attempt in range(4):
            try:
                resp = self._session.get(url, params=params, timeout=REQUEST_TIMEOUT)
                if resp.status_code == 403:
                    # Cold/flagged edge: re-warm with a fresh cookie jar and back off.
                    self._session.cookies.clear()
                    self._warmed = False
                    self._warmup()
                    raise requests.HTTPError("403 WAF", response=resp)
                resp.raise_for_status()
                return resp.json()
            except requests.HTTPError as e:
                code = getattr(e.response, "status_code", None)
                if code not in (403, 429) or attempt == 3:
                    raise
                last = e
                time.sleep(_random.uniform(1.5, 4.0) * (attempt + 1))
        raise last if last is not None else RuntimeError("591 API retries exhausted")  # pragma: no cover

    def search_sale(
        self,
        region_id: int,
        section_ids: list[int],
        *,
        first_row: int = 0,
        page_size: int = 30,
        price_str: str | None = None,
        kind: int | None = None,
        shape_ids: list[int] | None = None,
        pattern_ids: list[int] | None = None,
        toilet_ids: list[int] | None = None,
        area_str: str | None = None,
        age_str: str | None = None,
        keywords: str | None = None,
    ) -> dict:
        """Search for sale listings.

        Args:
            region_id: County ID. e.g. 6 = 桃園市
            section_ids: District IDs. e.g. [67] = 中壢區
            first_row: Pagination offset.
            page_size: Results per page (max 30).
            price_str: Price range in 萬. e.g. "1000_1500" or "1000_1250,1250_1500"
            kind: Property type. e.g. 9 = 住宅 (see KINDS in constants)
            shape_ids: Building shape. e.g. [2] = 電梯大樓 (see SHAPES in constants)
            pattern_ids: Room count. e.g. [3] = 3房, [5] = 5房以上 (see PATTERNS in constants)
            toilet_ids: Bathroom count. e.g. [2] = 2衛 (see TOILETS in constants)
            area_str: Area range key from AREAS. e.g. "30_40" = 30~40坪
            age_str: Age range key from AGES. e.g. "_5" = 5年內
            keywords: Free-text search within listing titles/descriptions.
        """
        params: dict = {
            "type": "sale",
            "version": 2017,
            "regionid": region_id,
            "sectionidStr": ",".join(str(i) for i in section_ids),
            "firstRow": first_row,
            "newPageSize": page_size,
            "device": "touch",
            "device_id": self._device_id,
            "timestamp": int(time.time() * 1000),
        }
        if price_str is not None:
            params["price_str"] = price_str
        if kind is not None:
            params["kind"] = kind
        if shape_ids is not None:
            params["shape_str"] = ",".join(str(i) for i in shape_ids)
        if pattern_ids is not None:
            params["pattern_str"] = ",".join(str(i) for i in pattern_ids)
        if toilet_ids is not None:
            params["toilet_str"] = ",".join(str(i) for i in toilet_ids)
        if area_str is not None:
            params["area_str"] = area_str
        if age_str is not None:
            params["age_str"] = age_str
        if keywords is not None:
            params["keywords"] = keywords

        return self._get_api(self._SALE_URL, params)

    def search_rent(
        self,
        region_id: int,
        section_ids: list[int],
        *,
        first_row: int = 0,
        kind: int | None = None,
        shape_ids: list[int] | None = None,
        pattern_ids: list[int] | None = None,
        price_str: str | None = None,
        keywords: str | None = None,
    ) -> dict:
        """Search for rental listings.

        Args:
            region_id: County ID. e.g. 6 = 桃園市
            section_ids: District IDs. e.g. [67] = 中壢區
            first_row: Pagination offset.
            kind: Room type. e.g. 1=整層住家, 2=獨立套房, 3=分租套房, 4=雅房 (see RENT_KINDS)
            shape_ids: Building shape. e.g. [2] = 電梯大樓 (see SHAPES in constants)
            pattern_ids: Room count. e.g. [3] = 3房 (see PATTERNS in constants)
            price_str: Monthly rent range in TWD. e.g. "11000_18000"
            keywords: Free-text search within listing titles/descriptions.
        """
        params: dict = {
            "regionid": region_id,
            "sectionid": ",".join(str(i) for i in section_ids),
            "firstRow": first_row,
            "timestamp": int(time.time() * 1000),
        }
        if kind is not None:
            params["kind"] = kind
        if shape_ids is not None:
            params["shape"] = ",".join(str(i) for i in shape_ids)
        if pattern_ids is not None:
            params["pattern"] = ",".join(str(i) for i in pattern_ids)
        if price_str is not None:
            params["rentprice"] = price_str
        if keywords is not None:
            params["keywords"] = keywords

        return self._get_api(self._RENT_URL, params)

    def get_rent_detail(self, post_id: str | int) -> dict:
        """Fetch full detail for a rental listing.

        Args:
            post_id: Listing ID from search_rent results. e.g. 21044696
        """
        return self._get_api(self._RENT_DETAIL_URL, {"id": str(post_id)})

    def get_sale_detail(self, post_id: str | int) -> dict:
        """Fetch full detail for a sale listing.

        Args:
            post_id: Listing ID from search results. e.g. 19708683 or "S19708683"
        """
        id_str = str(post_id)
        if not id_str.startswith("S"):
            id_str = f"S{id_str}"
        return self._get_api(
            self._DETAIL_URL,
            {
                "id": id_str,
                "device": "touch",
                "device_id": self._device_id,
            },
        )


if __name__ == "__main__":
    import sys

    from mcp_591.constants import (
        AGES,
        AREAS,
        PATTERNS,
        REGIONS,
        SECTIONS,
        SECTIONS_BY_REGION,
        SHAPES,
        TOILETS,
    )

    # Usage: client.py <縣市> [區域] [型態,...] [格局,...] [衛浴,...] [坪數] [屋齡]
    # e.g.  client.py 桃園市 中壢區 電梯大樓 3房 2衛 30_40 _5
    region_name = sys.argv[1] if len(sys.argv) > 1 else "桃園市"
    section_name = sys.argv[2] if len(sys.argv) > 2 else None
    shape_names = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] else []
    pattern_names = sys.argv[4].split(",") if len(sys.argv) > 4 and sys.argv[4] else []
    toilet_names = sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] else []
    area_arg = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] else None
    age_arg = sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] else None

    region_id = next((rid for rid, name in REGIONS.items() if name == region_name), None)
    if region_id is None:
        print(f"找不到縣市：{region_name}")
        print("可用：", list(REGIONS.values()))
        sys.exit(1)

    if section_name:
        section_ids = [
            sid for sid, (sname, rid) in SECTIONS.items() if sname == section_name and rid == region_id
        ]
        if not section_ids:
            print(f"找不到區域：{section_name}（{region_name}）")
            print("可用：", list(SECTIONS_BY_REGION[region_id].values()))
            sys.exit(1)
    else:
        section_ids = list(SECTIONS_BY_REGION[region_id].keys())

    shape_ids = None
    if shape_names:
        shape_ids = [sid for sid, name in SHAPES.items() if name in shape_names]
        if not shape_ids:
            print(f"找不到型態：{shape_names}")
            print("可用：", list(SHAPES.values()))
            sys.exit(1)

    pattern_ids = None
    if pattern_names:
        pattern_ids = [pid for pid, name in PATTERNS.items() if name in pattern_names]
        if not pattern_ids:
            print(f"找不到格局：{pattern_names}")
            print("可用：", list(PATTERNS.values()))
            sys.exit(1)

    toilet_ids = None
    if toilet_names:
        toilet_ids = [tid for tid, name in TOILETS.items() if name in toilet_names]
        if not toilet_ids:
            print(f"找不到衛浴：{toilet_names}")
            print("可用：", list(TOILETS.values()))
            sys.exit(1)

    area_str = None
    if area_arg:
        if area_arg not in AREAS:
            print(f"找不到坪數區間：{area_arg}")
            print("可用：", list(AREAS.keys()))
            sys.exit(1)
        area_str = area_arg

    age_str = None
    if age_arg:
        if age_arg not in AGES:
            print(f"找不到屋齡區間：{age_arg}")
            print("可用：", list(AGES.keys()))
            sys.exit(1)
        age_str = age_arg

    client = Client591()
    result = client.search_sale(
        region_id=region_id,
        section_ids=section_ids,
        kind=9,
        shape_ids=shape_ids,
        pattern_ids=pattern_ids,
        toilet_ids=toilet_ids,
        area_str=area_str,
        age_str=age_str,
        page_size=5,
    )
    listings = [x for x in result.get("data", []) if "post_id" in x]
    filters = ",".join(
        filter(
            None,
            [
                ",".join(shape_names),
                ",".join(pattern_names),
                ",".join(toilet_names),
                AREAS.get(area_str, "") if area_str else "",
                AGES.get(age_str, "") if age_str else "",
            ],
        )
    )
    label = f" [{filters}]" if filters else ""
    print(f"{region_name}{section_name or '全區'}{label}  totalRows: {result.get('totalRows')}")
    for h in listings:
        print(f"  [{h['post_id']}] {h['price']:>10}  {h['title'][:30]}")
