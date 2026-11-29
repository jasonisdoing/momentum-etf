"""관심목록 저장과 미국 종목·고정 참고 항목 검증. 시세는 공통 quotes 경로가 담당한다."""

from datetime import UTC, datetime

from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from config import WATCHLIST_QUOTE_REFRESH_SECONDS, WATCHLIST_REFERENCE_ITEMS
from utils.db_manager import get_db_connection
from utils.realtime_quotes import resolve_toss_us_ticker

COLLECTION = "watchlists"
_DOCUMENT_ID = "default"
COUNTRY = "us"


class WatchlistConflictError(ValueError):
    """다른 화면에서 저장한 목록을 오래된 편집본으로 덮어쓸 수 없다."""


def _collection():
    db = get_db_connection()
    if db is None:
        raise RuntimeError("DB 연결에 실패해 관심목록을 읽거나 저장할 수 없습니다.")
    return db[COLLECTION]


def _public(document: dict | None) -> dict:
    state = (
        {"lists": [], "revision": 0}
        if document is None
        else {"lists": document["lists"], "revision": document["revision"]}
    )
    return {
        **state,
        "country": COUNTRY,
        "quote_refresh_seconds": WATCHLIST_QUOTE_REFRESH_SECONDS,
        "reference_options": [
            {key: item[key] for key in ("symbol", "name", "price_unit")} for item in WATCHLIST_REFERENCE_ITEMS
        ],
    }


def load_watchlists() -> dict:
    return _public(_collection().find_one({"_id": _DOCUMENT_ID}))


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} 값이 필요합니다.")
    return value.strip()


def _array(value: object, label: str) -> list:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ValueError(f"{label} 형식이 올바르지 않습니다.")
    return value


def _validate_lists(raw: object, previous: list) -> list:
    known = {
        stock["symbol"]
        for item in previous
        for stock in [*item["stocks"], *(stock for group in item["groups"] for stock in group["stocks"])]
    }
    reference_symbols = {item["symbol"] for item in WATCHLIST_REFERENCE_ITEMS}
    used_ids: set[str] = set()

    def identity(row: dict) -> str:
        key = _text(row.get("id"), "식별자")
        if key in used_ids:
            raise ValueError("목록·소그룹·종목 식별자가 중복됐습니다.")
        used_ids.add(key)
        return key

    def stocks(rows: object, symbols: set[str]) -> list:
        result = []
        for row in _array(rows, "종목 목록"):
            key = identity(row)
            symbol = _text(row.get("symbol"), "미국 티커").upper()
            if symbol in symbols:
                raise ValueError(f"{symbol}은 같은 관심목록에 이미 있습니다.")
            symbols.add(symbol)
            if symbol not in known and symbol not in reference_symbols:
                if resolve_toss_us_ticker(symbol) != symbol:
                    raise ValueError("미국 티커를 확인하지 못했습니다.")
                known.add(symbol)
            result.append({"id": key, "symbol": symbol})
        return result

    result = []
    names: set[str] = set()
    for row in _array(raw, "관심목록"):
        key, name = identity(row), _text(row.get("name"), "목록 이름")
        if name in names:
            raise ValueError("관심목록 이름이 중복됐습니다.")
        names.add(name)
        symbols: set[str] = set()
        item = {"id": key, "name": name, "stocks": stocks(row.get("stocks"), symbols), "groups": []}
        group_names: set[str] = set()
        for group in _array(row.get("groups"), "소그룹"):
            group_id, group_name = identity(group), _text(group.get("name"), "소그룹 이름")
            if group_name in group_names:
                raise ValueError("같은 목록 안의 소그룹 이름이 중복됐습니다.")
            group_names.add(group_name)
            item["groups"].append({"id": group_id, "name": group_name, "stocks": stocks(group.get("stocks"), symbols)})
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
