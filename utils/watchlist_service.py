"""관심목록별 국가·종목·고정 참고 항목 저장 검증. 시세는 공통 quotes 경로가 담당한다."""

import re
from copy import deepcopy
from datetime import UTC, datetime

from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from config import (
    CACHE_TTL_LIVE,
    CACHE_TTL_SLOW,
    WATCHLIST_CHART_COUNTRIES,
    WATCHLIST_COUNTRIES,
    WATCHLIST_MARKET_CAP_CACHE_SECONDS,
    WATCHLIST_MARKET_CAP_TABS,
    WATCHLIST_REFERENCE_ITEMS,
)
from utils.asx_ticker import ensure_asx_prefix
from utils.db_manager import get_db_connection
from utils.realtime_quotes import resolve_toss_us_ticker
from utils.ttl_cache import TtlCache

COLLECTION = "watchlists"
_DOCUMENT_ID = "default"
_MARKET_CAP_CACHE = TtlCache(CACHE_TTL_SLOW, name="watchlist_market_cap_top", max_entries=8)


class WatchlistConflictError(ValueError):
    """다른 화면에서 저장한 목록을 오래된 편집본으로 덮어쓸 수 없다."""


def _collection():
    db = get_db_connection()
    if db is None:
        raise RuntimeError("DB 연결에 실패해 관심목록을 읽거나 저장할 수 없습니다.")
    return db[COLLECTION]


def _au_pool_map() -> dict[str, str]:
    """호주 ETF 종목풀의 티커→종목명 매핑(`ASX:` 표준 접두사 기준)을 돌려준다."""
    from utils.stock_list_io import get_etfs

    return {
        ensure_asx_prefix(item["ticker"]): str(item.get("name") or "").strip()
        for item in get_etfs("aus_etf")
        if item.get("ticker")
    }


def _public(document: dict | None) -> dict:
    from services.price_service import quote_session_changes

    state = (
        {"lists": [], "revision": 0}
        if document is None
        else {"lists": deepcopy(document["lists"]), "revision": document["revision"]}
    )
    for item in state["lists"]:
        _country(item.get("country"))
    return {
        **state,
        "country_options": [
            {
                **option,
                "show_extended": quote_session_changes(option["value"], [], {})["show_extended"],
                "charts_supported": option["value"] in WATCHLIST_CHART_COUNTRIES,
            }
            for option in WATCHLIST_COUNTRIES
        ],
        "chart_refresh_seconds": CACHE_TTL_LIVE,
        "reference_options": [
            {**{key: item[key] for key in ("symbol", "name", "price_unit")}, "charts_supported": True}
            for item in WATCHLIST_REFERENCE_ITEMS
        ],
        "market_cap_tabs": [
            {key: tab[key] for key in ("id", "name", "country", "limit")} for tab in WATCHLIST_MARKET_CAP_TABS
        ],
        "market_cap_cache_seconds": WATCHLIST_MARKET_CAP_CACHE_SECONDS,
    }


def load_watchlists() -> dict:
    return _public(_collection().find_one({"_id": _DOCUMENT_ID}))


def load_watchlist_editor_options(country: str) -> dict:
    country = _country(country)
    option = next(option for option in WATCHLIST_COUNTRIES if option["value"] == country)
    if not option["use_pool"]:
        raise ValueError("이 국가는 종목풀 선택을 사용하지 않습니다.")
    pool = _au_pool_map()
    return {
        "country": country,
        "pool_options": [{"ticker": ticker, "name": name} for ticker, name in sorted(pool.items())],
    }


def load_watchlist_names(country: str, tickers: str) -> dict:
    country = _country(country)
    references = {item["symbol"] for item in WATCHLIST_REFERENCE_ITEMS}
    symbols = {value.strip().upper() for value in tickers.split(",") if value.strip()} - references
    if not symbols:
        return {"names": {}}
    if country == "us":
        from utils.watchlist_chart_service import load_watchlist_us_names

        return load_watchlist_us_names(",".join(sorted(symbols)))
    if country == "au":
        # 호주 탭은 종목명 대신 종목 메모(stock_meta.memo)를 표시한다.
        from utils.stock_memo_store import get_stock_memos

        memos = get_stock_memos(symbols)
        return {"names": {symbol: memos.get(symbol) or None for symbol in symbols}}
    from utils.data_loader import resolve_security_name

    return {"names": {symbol: resolve_security_name(country, symbol) or None for symbol in symbols}}


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} 값이 필요합니다.")
    return value.strip()


def _array(value: object, label: str) -> list:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ValueError(f"{label} 형식이 올바르지 않습니다.")
    return value


def _country(value: object) -> str:
    country = _text(value, "국가")
    if country not in {item["value"] for item in WATCHLIST_COUNTRIES}:
        raise ValueError("지원하지 않는 관심목록 국가입니다.")
    return country


def resolve_watchlist_stock(ticker: str, country: str) -> dict:
    country = _country(country)
    symbol = _text(ticker, "종목코드").upper()
    if country == "us":
        return {"ticker": resolve_toss_us_ticker(symbol), "country_code": country}
    if country == "au":
        au_pool = _au_pool_map()
        normalized = ensure_asx_prefix(symbol)
        if normalized not in au_pool:
            raise ValueError(f"{symbol}은 호주 ETF 종목풀에 없는 종목입니다.")
        return {"ticker": normalized, "name": au_pool[normalized], "country_code": country}
    if not re.fullmatch(r"[0-9A-Z]{6}", symbol):
        raise ValueError("한국 종목코드는 영문·숫자 6자리로 입력하세요.")
    from utils.stock_meta_updater import fetch_stock_info

    info = fetch_stock_info(symbol, country)
    if not info or not info.get("name"):
        raise ValueError(f"{symbol}을 한국 종목으로 확인하지 못했습니다.")
    return {"ticker": symbol, "name": info["name"], "country_code": country}


def _stocks_in_list(item: dict) -> list:
    return [*item["stocks"], *(stock for group in item["groups"] for stock in group["stocks"])]


def _validate_lists(raw: object, previous: list) -> list:
    known = {(item["country"], stock["symbol"]) for item in previous for stock in _stocks_in_list(item)}
    reference_symbols = {item["symbol"] for item in WATCHLIST_REFERENCE_ITEMS}
    fixed_tab_ids = {tab["id"] for tab in WATCHLIST_MARKET_CAP_TABS}
    used_ids: set[str] = set()

    def identity(row: dict) -> str:
        key = _text(row.get("id"), "식별자")
        if key in used_ids:
            raise ValueError("목록·소그룹·종목 식별자가 중복됐습니다.")
        used_ids.add(key)
        return key

    def stocks(rows: object, symbols: set[str], country: str) -> list:
        result = []
        for row in _array(rows, "종목 목록"):
            key = identity(row)
            symbol = _text(row.get("symbol"), "종목코드").upper()
            if country == "au" and symbol not in reference_symbols:
                symbol = ensure_asx_prefix(symbol)
            if symbol in symbols:
                raise ValueError(f"{symbol}은 같은 관심목록에 이미 있습니다.")
            symbols.add(symbol)
            if (country, symbol) not in known and symbol not in reference_symbols:
                resolve_watchlist_stock(symbol, country)
                known.add((country, symbol))
            result.append({"id": key, "symbol": symbol})
        return result

    result = []
    names: set[str] = set()
    for row in _array(raw, "관심목록"):
        key, name = identity(row), _text(row.get("name"), "목록 이름")
        if key in fixed_tab_ids:
            raise ValueError("고정 시총 목록은 저장할 수 없습니다.")
        if name in names:
            raise ValueError("관심목록 이름이 중복됐습니다.")
        names.add(name)
        symbols: set[str] = set()
        country = _country(row.get("country"))
        old = next((item for item in previous if item["id"] == key), None)
        if old and old["country"] != country and _stocks_in_list(old):
            raise ValueError("종목이 있는 관심목록의 국가는 변경할 수 없습니다.")
        item = {
            "id": key,
            "name": name,
            "country": country,
            "stocks": stocks(row.get("stocks"), symbols, country),
            "groups": [],
        }
        group_names: set[str] = set()
        for group in _array(row.get("groups"), "소그룹"):
            group_id, group_name = identity(group), _text(group.get("name"), "소그룹 이름")
            if group_name in group_names:
                raise ValueError("같은 목록 안의 소그룹 이름이 중복됐습니다.")
            group_names.add(group_name)
            item["groups"].append(
                {"id": group_id, "name": group_name, "stocks": stocks(group.get("stocks"), symbols, country)}
            )
        result.append(item)
    return result


def save_watchlists(payload: dict) -> dict:
    revision = payload.get("revision")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        raise ValueError("관심목록 수정 버전이 필요합니다.")
    collection = _collection()
    previous = collection.find_one({"_id": _DOCUMENT_ID})
    current = _public(previous)
    if current["revision"] != revision:
        raise WatchlistConflictError("다른 화면에서 관심목록이 변경됐습니다. 새로 불러온 뒤 수정하세요.")
    lists = _validate_lists(payload.get("lists"), current["lists"])
    try:
        saved = collection.find_one_and_update(
            {"_id": _DOCUMENT_ID, "revision": revision},
            {"$set": {"lists": lists, "updated_at": datetime.now(UTC)}, "$inc": {"revision": 1}},
            upsert=revision == 0,
            return_document=ReturnDocument.AFTER,
        )
    except DuplicateKeyError:
        saved = None
    if saved is None:
        raise WatchlistConflictError("다른 화면에서 관심목록이 변경됐습니다. 새로 불러온 뒤 수정하세요.")
    return _public(saved)


def load_watchlist_market_cap_top(country: str) -> dict:
    """고정 시총 탭의 국가별 상위 종목 목록을 반환한다."""
    country = _country(country)
    tab = next((item for item in WATCHLIST_MARKET_CAP_TABS if item["country"] == country), None)
    if tab is None:
        raise ValueError(f"시총 상위 고정 목록을 지원하지 않는 국가입니다: {country}")

    reference_by_symbol = {item["symbol"]: item for item in WATCHLIST_REFERENCE_ITEMS}
    leading_stocks = []
    for symbol in tab["leading_symbols"]:
        if symbol not in reference_by_symbol:
            raise ValueError(f"고정 시총 상단 참고 항목이 설정에 없습니다: {symbol}")
        leading_stocks.append(
            {"id": f"{tab['id']}:{symbol}", "symbol": symbol, "name": reference_by_symbol[symbol]["name"]}
        )

    def fetch() -> dict:
        if country == "us":
            from utils.us_stock_market_service import load_us_top_market_cap_companies

            rows = load_us_top_market_cap_companies(tab["limit"])
        elif country == "kor":
            from utils.kor_stock_market_service import load_kor_top_market_cap_stocks

            rows = load_kor_top_market_cap_stocks(tab["limit"])
        else:
            raise ValueError(f"시총 상위 고정 목록을 지원하지 않는 국가입니다: {country}")

        return {
            "id": tab["id"],
            "name": tab["name"],
            "country": country,
            "fetched_at": datetime.now(UTC).isoformat(),
            "stocks": [
                *leading_stocks,
                *[{"id": f"{tab['id']}:{row['ticker']}", "symbol": row["ticker"], "name": row["name"]} for row in rows],
            ],
        }

    return deepcopy(_MARKET_CAP_CACHE.get_or_compute(country, fetch))
