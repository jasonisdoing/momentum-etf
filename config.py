"""프로젝트 전역에서 사용하는 설정 값 정의."""

import json
import re
from pathlib import Path

# 슬랙 채널 이름과 발송·수정 API에 전달할 채널 ID.
SLACK_CHANNEL_IDS = {
    "#momentum-etf": "C0A0X2LTS3X",
    "#momentum-etf-summary": "C0CGCUETNKT",
}
SLACK_CHANNEL = SLACK_CHANNEL_IDS["#momentum-etf"]
SLACK_ASSET_SUMMARY_CHANNEL = SLACK_CHANNEL_IDS["#momentum-etf-summary"]

# 화면과 슬랙 자산 요약이 같은 종목명·티커 규칙을 사용한다 — 3배·2배·인버스로 나눠 두고,
# 레버리지 여부(`LEVERAGE_NAME_RE`)는 셋을 합쳐 본다.
with (Path(__file__).resolve().parent / "web" / "lib" / "leverage_name.json").open(
    encoding="utf-8"
) as leverage_name_file:
    _LEVERAGE_RULES = json.load(leverage_name_file)
LEVERAGE_NAME_RE = re.compile("|".join(_LEVERAGE_RULES[key] for key in ("triple", "double", "inverse")), re.IGNORECASE)
# 이름으로는 알 수 없는 2배 종목 티커.
LEVERAGE_TICKERS = frozenset(_LEVERAGE_RULES["double_tickers"])

# python scripts/update_market_calendars.py CACHE_START_DATE 변경시 실행
CACHE_START_DATE = "2018-12-31"

# 지표 기준 창(개월) — 고점 대비(%)·MDD·소르티노 등 화면 지표는 최근 이 기간을 기준으로 계산한다.
METRIC_WINDOW_MONTHS = 12

# 메모리 캐시 기본 TTL(초). 별도 시세 신선도는 공통 가격 경로에 명시한다.
# 캐시·신선도 값을 호출부에 중복 선언하지 않고 이 설정을 공유한다.
CACHE_TTL_LIVE = 60  # 실시간성 필요 — 시세·설정·목록
# 관심목록 국가 선택지는 저장 검증과 화면이 공유한다.
WATCHLIST_COUNTRIES = (
    {
        "value": "us",
        "label": "미국",
        "emoji": "🇺🇸",
        "input_label": "미국 티커",
        "placeholder": "VOO / QQQ",
        "use_pool": False,
        "quote_refresh_seconds": 10,
        "quote_stale_seconds": 30,
    },
    {
        "value": "kor",
        "label": "한국",
        "emoji": "🇰🇷",
        "input_label": "한국 종목코드",
        "placeholder": "005930 / 0234N0",
        "use_pool": False,
        "quote_refresh_seconds": 10,
        "quote_stale_seconds": 30,
    },
    {
        "value": "au",
        "label": "호주",
        "emoji": "🇦🇺",
        "input_label": "호주 ETF",
        "placeholder": "티커·이름 검색 (예: VAS, ACDC)",
        "use_pool": True,
        "quote_refresh_seconds": 60,
        "quote_stale_seconds": 300,
    },
)
WATCHLIST_CHART_COUNTRIES = ("us", "kor")
WATCHLIST_REFERENCE_REFRESH_SECONDS = 10  # 실시간 참고 시세(토스 지수 등) 공통 캐시 신선도(초)
WATCHLIST_MARKET_CAP_TOP_LIMIT = 30
WATCHLIST_MARKET_CAP_CACHE_SECONDS = 24 * 60 * 60  # 브라우저 시총 순위 캐시 유지 시간(24시간)
WATCHLIST_MARKET_CAP_TABS = (
    {
        "id": "market-cap:us",
        "name": "🇺🇸 시총",
        "country": "us",
        "limit": WATCHLIST_MARKET_CAP_TOP_LIMIT,
        "leading_symbols": ("SP500", "NDX100"),
        "extended_futures": {"SP500": "SP500_FUT", "NDX100": "NQ_FUT"},
    },
    {
        "id": "market-cap:kor",
        "name": "🇰🇷 시총",
        "country": "kor",
        "limit": WATCHLIST_MARKET_CAP_TOP_LIMIT,
        "leading_symbols": ("KOSPI", "KOSDAQ"),
        "extended_futures": {},
    },
)


def watchlist_quote_refresh_seconds(country: str) -> int:
    """관심목록 국가별 시세 갱신 주기(초) — 설정에 없는 국가는 즉시 에러를 낸다."""
    key = str(country or "").strip().lower()
    for option in WATCHLIST_COUNTRIES:
        if option["value"] == key:
            return int(option["quote_refresh_seconds"])
    raise ValueError(f"지원하지 않는 관심목록 국가입니다: {country}")


# 관심목록의 고정 참고 항목 — 저장 검증·시세 조회·화면 선택지를 함께 제공한다.
# 원천은 시세·차트가 공유한다. 토스 실시간 항목은 지연 표기를 하지 않는다.
# https://help.yahoo.com/kb/finance/article-exchanges-data-delays-sln2310.html
WATCHLIST_REFERENCE_ITEMS = (
    {
        "symbol": "USDKRW",
        "source": "fx",
        "name": "달러/원 환율",
        "price_unit": "KRW_RATE",
        "currency": "USD",
        "source_symbol": "KRW=X",
        "delay_label": None,
    },
    {
        "symbol": "AUDKRW",
        "source": "fx",
        "name": "호주달러/원 환율",
        "price_unit": "KRW_RATE",
        "currency": "AUD",
        "delay_label": None,
    },
    {
        "symbol": "NQ_FUT",
        "source": "toss",
        "name": "나스닥100 선물",
        "price_unit": "POINT",
        "currency": None,
        "source_symbol": "RFU.NQc1",
        "delay_label": None,
        "chart_type": "us-s",
        "timezone": "America/New_York",
    },
    {
        "symbol": "SP500_FUT",
        "source": "toss",
        "name": "S&P500 선물",
        "price_unit": "POINT",
        "currency": None,
        "source_symbol": "RFU.ESc1",
        "delay_label": None,
        "chart_type": "us-s",
        "timezone": "America/New_York",
    },
    {
        "symbol": "VIX",
        "source": "yahoo",
        "name": "VIX 변동성지수",
        "price_unit": "POINT",
        "currency": None,
        "source_symbol": "^VIX",
        "delay_label": "지연",
    },
    {
        "symbol": "USOIL",
        "source": "toss",
        "name": "WTI 원유선물",
        "price_unit": "USD",
        "currency": None,
        "source_symbol": "RFU.CLv1",
        "delay_label": None,
        "chart_type": "us-s",
        "timezone": "America/New_York",
    },
    {
        "symbol": "GOLD",
        "source": "toss",
        "name": "금선물",
        "price_unit": "USD",
        "currency": None,
        "source_symbol": "RFU.GCv1",
        "delay_label": None,
        "chart_type": "us-s",
        "timezone": "America/New_York",
    },
    {
        "symbol": "DXY",
        "source": "yahoo",
        "name": "미국 달러 인덱스(DXY)",
        "price_unit": "POINT",
        "currency": None,
        "source_symbol": "DX-Y.NYB",
        "delay_label": "지연",
    },
    {
        "symbol": "BTC_KRW",
        "source": "toss",
        "name": "비트코인 (원화)",
        "price_unit": "KRW",
        "currency": None,
        "source_symbol": "VWAP.KRW-BTC",
        "delay_label": None,
        "chart_type": "crypto",
        "timezone": "Asia/Seoul",
    },
    {
        "symbol": "SP500",
        "source": "yahoo",
        "name": "S&P500",
        "price_unit": "POINT",
        "currency": None,
        "source_symbol": "^GSPC",
        "delay_label": None,
    },
    {
        "symbol": "NDX100",
        "source": "yahoo",
        "name": "나스닥 100",
        "price_unit": "POINT",
        "currency": None,
        "source_symbol": "^NDX",
        "delay_label": None,
    },
    {
        "symbol": "KOSPI",
        "source": "toss",
        "name": "코스피",
        "price_unit": "POINT",
        "currency": None,
        "source_symbol": "KGG01P",
        "delay_label": None,
        "chart_type": "kr-s",
        "timezone": "Asia/Seoul",
    },
    {
        "symbol": "KOSDAQ",
        "source": "toss",
        "name": "코스닥",
        "price_unit": "POINT",
        "currency": None,
        "source_symbol": "QGG01P",
        "delay_label": None,
        "chart_type": "kr-s",
        "timezone": "Asia/Seoul",
    },
)

CACHE_TTL_COMPUTE = 300  # 무거운 계산·집계 결과 — 랭킹·전략 현재 상태·외부 집계
CACHE_TTL_SLOW = 3600  # 느리게 변하는 외부 값 — 환율·심볼 해석

# 백테스트 시작 자본 — **통화별**. 주식은 정수 주수로만 살 수 있어 백테스트도 정수로 굴리는데,
# "1주"가 의미를 가지려면 시작 자본이 있어야 한다(상대곡선만으로는 주수를 셀 수 없다).
#
# 계좌 총자산을 쓰지 않는다 — 백테스트·튜닝은 종목풀 단위로 돌고, 계좌가 연결되지 않은 풀도
# 있어 참조할 잔고가 없다. 계좌 잔고를 쓰면 입출금 때마다 같은 설정의 결과가 달라지기도 한다.
#
# 금액은 **실제 운용 규모에 맞춘다**. 정수 제약의 마찰(1주 값에 걸려 남는 현금)은 자본이
# 클수록 옅어져서, 넉넉히 잡으면 백테스트가 실제보다 낙관적으로 나온다.
BACKTEST_INITIAL_CAPITAL = {
    "KRW": 50_000_000,
    "USD": 30_000,
    "AUD": 50_000,
}

# 이동평균 종류 선택지 — 종목풀 설정 화면 셀렉트와 저장 검증이 이 목록 하나를 쓴다.
MOVING_AVERAGE_TYPE_OPTIONS = ("SMA", "EMA")

# **종목풀에 속하지 않는** 계산이 쓰는 공통 이동평균 종류 — 시장지수 추세(레짐)·레버리지.
# 지수·레버리지는 어느 종목풀 것도 아니라 풀 설정을 고를 수 없어서 이 값 하나를 따른다.
#
# 전략 판정(추세선·이격도·순위·신고가 이탈선)은 **종목풀 설정**의 `MOVING_AVERAGE_TYPE`
# 이다 — 이평선 일수와 같은 자리다. 실측에서 최적이 풀마다 갈렸다(60개월:
# us_stock SMA +828.6% vs EMA +608.1%, kor_stock SMA +1393.4% vs EMA +1958.5%).
MOVING_AVERAGE_TYPE = "SMA"


# -----------------------------------------------------------------------
# 버킷(Bucket) 설정 및 스타일링
# -----------------------------------------------------------------------
# 버킷 테마의 단일 소스 — 웹(web/lib/bucket-theme.ts)이 정적 임포트하는 파일을
# 파이썬도 같이 읽는다.
_BUCKET_THEME_PATH = Path(__file__).resolve().parent / "web" / "lib" / "bucket_theme.json"
with _BUCKET_THEME_PATH.open("r", encoding="utf-8") as bucket_theme_file:
    _BUCKET_THEME = json.load(bucket_theme_file)

BUCKET_THEME = {int(bucket_id): value for bucket_id, value in (_BUCKET_THEME.get("buckets") or {}).items()}

BUCKET_CONFIG = {
    int(bucket_id): value
    for bucket_id, value in (_BUCKET_THEME.get("buckets") or {}).items()
    if int(bucket_id) in {1, 2, 3, 4}
}
CASH_CONFIG = BUCKET_THEME[5]

BUCKET_MAPPING = {k: v["name"] for k, v in BUCKET_CONFIG.items()}
ALL_BUCKET_MAPPING = {k: v["name"] for k, v in BUCKET_THEME.items()}
BUCKET_REVERSE_MAPPING = {v: k for k, v in BUCKET_MAPPING.items()}
BUCKET_OPTIONS = list(BUCKET_MAPPING.values())

# 네이버 금융 API 설정
NAVER_FINANCE_ETF_API_URL = "https://finance.naver.com/api/sise/etfItemList.nhn"
NAVER_FINANCE_CHART_API_URL = "https://fchart.stock.naver.com/sise.nhn"
NAVER_FINANCE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Referer": "https://finance.naver.com/sise/etfList.nhn",
    "Accept": "application/json, text/plain, */*",
}

# 네이버 벌크 종목 시세 정보 (KOSPI/KOSDAQ)
NAVER_STOCK_MARKET_VALUE_URL = "https://m.stock.naver.com/api/stocks/marketValue/{market}"
NAVER_STOCK_MARKET_VALUE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 13_2_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/13.0.3 Mobile/15E148 Safari/04.1",
    "Referer": "https://m.stock.naver.com/",
    "Accept": "application/json, text/plain, */*",
}

# 토스증권 API 설정 (미국·국내 주식 실시간 시세·캔들)
TOSS_INVEST_API_BASE_URL = "https://wts-info-api.tossinvest.com"
TOSS_INVEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Referer": "https://tossinvest.com/",
    "Origin": "https://tossinvest.com",
    "Content-Type": "application/json",
}


# 네이버 미국 개별주 시가총액/업종 정보
NAVER_US_STOCK_MARKET_VALUE_URL = "https://stock.naver.com/api/stockSecurity/individual-stocks/v1/foreign"

# 호주 MarketIndex QuoteAPI 설정
AU_QUOTEAPI_URL = "https://quoteapi.com/api/v5/symbols"
AU_QUOTEAPI_APP_ID = "af5f4d73c1a54a33"  # marketindex.com.au 제공
AU_QUOTEAPI_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Referer": "https://www.marketindex.com.au/",
    "Origin": "https://www.marketindex.com.au",
}

# KIS 종목정보파일 다운로드 URL
KIS_KOSPI_MASTER_URL = "https://new.real.download.dws.co.kr/common/master/kospi_code.mst.zip"
KIS_KOSDAQ_MASTER_URL = "https://new.real.download.dws.co.kr/common/master/kosdaq_code.mst.zip"
# 미국 3개 거래소 종목 마스터 (같은 KIS 배포 서버) — /us-market-etf 유니버스.
KIS_US_MASTER_URLS = {
    "NAS": "https://new.real.download.dws.co.kr/common/master/nasmst.cod.zip",
    "NYS": "https://new.real.download.dws.co.kr/common/master/nysmst.cod.zip",
    "AMS": "https://new.real.download.dws.co.kr/common/master/amsmst.cod.zip",
}
# 미국 ETF 마켓 목록 규모 — 전체 약 6천 개 중 거래대금 상위만 담는다(배치·화면 부하).
US_ETF_MARKET_TOP_COUNT = 1000

# Hyperliquid (24시간 토큰화 주식 시세) — /hyperliquid 화면.
# 빌더 DEX `xyz` 가 SMSN(삼성전자)/SKHX(SK하이닉스)/MU(마이크론) 등 perp 을 24h 거래한다.
# 가격은 USD. 한국 종목은 환율로 KRW 환산해 실제(KRX) 가와 비교하고, 미국 종목은 USD 그대로 비교.
HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
HYPERLIQUID_DEX = "xyz"
# live-24h 슬랙 알림: 최근 1시간 |변동률| 이 이 값(%) 이상인 종목이 있으면 @channel 핑.
LIVE_24H_ALERT_PCT = 3.0
# type: "stock"=개별주(가격 USD, 한국은 환율로 KRW 환산 / 실제가=네이버·토스),
#       "index"=지수(포인트 그대로, 통화 없음 / 실제가=네이버 KR 지수 또는 야후 심볼)
HYPERLIQUID_SYMBOLS = [
    {
        "symbol": "SKHX",
        "name": "SK하이닉스",
        "type": "stock",
        "country": "kor",
        "actual_ticker": "000660",
    },
    {
        "symbol": "SMSN",
        "name": "삼성전자",
        "type": "stock",
        "country": "kor",
        "actual_ticker": "005930",
    },
    {
        "symbol": "MU",
        "name": "마이크론",
        "type": "stock",
        "country": "us",
        "actual_ticker": "MU",
    },
]


# 통합 시장 거래 시간표
from datetime import time

# `premarket_open`·`aftermarket_close` 는 정규장 밖 거래 시간이다(현지 시각).
# 없는 시장(호주)은 키를 두지 않는다 — 값을 지어내면 화면이 없는 세션을 보여준다.
MARKET_SCHEDULES = {
    "kor": {
        "open": time(9, 0),
        "close": time(15, 30),
        "close_offset_minutes": 30,
        "premarket_open": time(8, 0),
        "aftermarket_close": time(20, 0),
        # 애프터마켓 가격의 일간(%)이 그날 전체 변동(통합 전일가 대비)이다 — 네이버·토스 기준.
        # 그래서 이 구간에는 일간이 마감일 변동을 보이고 전거래일은 그 이전 거래일을 보인다.
        # 이 키가 없는 시장은 애프터 일간이 정규장 종가 대비 시간외 변동이다.
        "aftermarket_in_daily_change": True,
        "timezone": "Asia/Seoul",
        "name": "한국",
    },
    "us": {
        "open": time(9, 30),
        "close": time(16, 0),
        "close_offset_minutes": 30,
        "premarket_open": time(4, 0),
        "aftermarket_close": time(20, 0),
        # 토스 기준 — 애프터 일간(%)은 전일 종가 대비 전체 변동이다(정규장 상승분 + 시간외).
        "aftermarket_in_daily_change": True,
        # 데이장(오버나이트) — 애프터가 끝난 20:00 부터 다음 거래일 새벽까지. 한국 주간에
        # 미국 주식이 거래되는 구간이다. 자정을 넘기므로 시작·종료가 다른 날짜에 있다.
        "daymarket_open": time(20, 0),
        # 토스 시세의 데이마켓은 프리마켓이 시작하는 04:00 ET까지다.
        "daymarket_close": time(4, 0),
        "timezone": "America/New_York",
        "name": "미국",
    },
    "au": {
        "open": time(10, 0),
        "close": time(16, 0),
        "close_offset_minutes": 30,
        "timezone": "Australia/Sydney",
        "name": "호주",
    },
}

# 종목 종류별 새 주문(신호·주문 접수) 구간(시장 현지 시각, 종료 시각 미포함).
# 한국은 KRX 단일가 구간(08:50~09:00 시가, 15:20~15:30 종가)에는 1호가 지정가를 정할 수 없어 새 주문을 내지 않는다.
# 개별주는 NXT 프리(08:00~08:50)·정규(09:00~15:20)·애프터(15:30~20:00, 16:00 부터는 KRX 애프터마켓도 — 2026-09-14 신설),
# ETF 는 KRX 정규장만 사용한다(KRX 애프터마켓은 ETF·ETN 제외).
_KOR_REGULAR_ORDER_WINDOW = (MARKET_SCHEDULES["kor"]["open"], time(15, 20))
_KOR_REGULAR_WINDOW = (MARKET_SCHEDULES["kor"]["open"], MARKET_SCHEDULES["kor"]["close"])
_KOR_KRX_AFTER_WINDOW = (time(16, 0), MARKET_SCHEDULES["kor"]["aftermarket_close"])
# 미장 데이장 주문 마감은 토스 시세 마감과 구분한다(미국 동부시간).
US_DAYMARKET_ORDER_CLOSE = time(3, 50)
# 미장 새 주문은 애프터마켓 종료 10분 전부터 데이장 개장까지 받지 않는다(미국 동부시간).
_US_EQUITY_WINDOWS = (
    (MARKET_SCHEDULES["us"]["premarket_open"], MARKET_SCHEDULES["us"]["open"]),
    (MARKET_SCHEDULES["us"]["open"], MARKET_SCHEDULES["us"]["close"]),
    (MARKET_SCHEDULES["us"]["close"], time(19, 50)),
)
_AU_EQUITY_WINDOWS = ((MARKET_SCHEDULES["au"]["open"], MARKET_SCHEDULES["au"]["close"]),)
INSTRUMENT_TRADING_WINDOWS = {
    "kor": {
        "etf": (_KOR_REGULAR_ORDER_WINDOW,),
        "stock": (
            (MARKET_SCHEDULES["kor"]["premarket_open"], time(8, 50)),
            _KOR_REGULAR_ORDER_WINDOW,
            (MARKET_SCHEDULES["kor"]["close"], MARKET_SCHEDULES["kor"]["aftermarket_close"]),
        ),
    },
    "us": {"etf": _US_EQUITY_WINDOWS, "stock": _US_EQUITY_WINDOWS},
    "au": {"etf": _AU_EQUITY_WINDOWS, "stock": _AU_EQUITY_WINDOWS},
}
# 한국 종목을 KRX 로 주문하는 구간 — 이 밖의 개별주 새 주문 구간(프리·15:30~16:00)은 NXT 로 주문한다.
KOR_KRX_ORDER_WINDOWS = {
    "etf": (_KOR_REGULAR_ORDER_WINDOW,),
    "stock": (_KOR_REGULAR_ORDER_WINDOW, _KOR_KRX_AFTER_WINDOW),
}
# 한국 거래소별로 이미 낸 주문이 살아 있는 구간 — 미체결 주문 만료·마감 경고가 쓴다. 새 주문 구간보다 넓다
# (15:20 전에 낸 KRX 주문은 종가 단일가 15:30 까지, NXT 주문은 15:20~15:30 거래정지 중에도 유지된다).
KOR_VENUE_OPEN_WINDOWS = {
    "KRX": {"etf": (_KOR_REGULAR_WINDOW,), "stock": (_KOR_REGULAR_WINDOW, _KOR_KRX_AFTER_WINDOW)},
    "NXT": {
        "stock": (
            (MARKET_SCHEDULES["kor"]["premarket_open"], time(8, 50)),
            (MARKET_SCHEDULES["kor"]["open"], MARKET_SCHEDULES["kor"]["aftermarket_close"]),
        )
    },
}

# 1개월 = 20 거래일 (MA 개월 → 거래일 변환에 사용)
TRADING_DAYS_PER_MONTH = 20

# 지표 계산에 필요한 절대 최소 거래일 수 (항상 적용)
# ENABLE_DATA_SUFFICIENCY_CHECK = True  → 엄격 기준 적용
# ENABLE_DATA_SUFFICIENCY_CHECK = False → 이 값만 체크 (신규 상장 ETF 조기 포착용)
# 60일(3달) 미만 데이터는 추세 판단이 불가하므로 제외
MIN_TRADING_DAYS = 60

# -----------------------------------------------------------------------
# 전략 공용 셀렉트 선택지
# -----------------------------------------------------------------------
# 모멘텀·신고가가 **같은 의미**로 쓰는 값의 단일 소스. 전략마다 상수를 따로 두면
# 한쪽만 고쳐져 화면 셀렉트·튜닝 축·저장 검증이 전략별로 갈린다 — 실제로 종목 수에
# 2 를 넣을 때 모멘텀만 바뀌어 두 화면이 달라졌다.
# 여기에 두는 기준은 **의미가 같은가** 다. 값이 우연히 같아도 뜻이 다르면
# 각 전략에 남긴다.
# 화면 셀렉트는 API 응답으로 받은 목록만 렌더한다(프론트에 복사본을 두지 않는다).

# 풀별 보유 종목 수 선택지 — 실제 값은 DB(pool_settings)의 각 풀 문서에 저장한다.
TOP_N_HOLD_OPTIONS: tuple[int, ...] = (2, 3, 4, 5, 8, 10)

# 손절 기준(%) — 평단 대비 하락률. **보유종목 손절 알림**(pool_settings_store.
# STOPLOSS_PCT_OPTIONS)만 쓴다.
STOP_LOSS_PCT_OPTIONS: tuple[float, ...] = (-7.0, -10.0)


# 편도 슬리피지(%) — 종목풀·레버리지 설정이 이 목록 하나만 쓴다(표준 셀렉트).
SLIPPAGE_PCT_OPTIONS: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 1.0)

# 종목풀 성격 — 'stock'(개별주) 또는 'etf'. 업종 개념이 있는 풀인지 화면들이 이 값으로 본다.
POOL_KIND_OPTIONS: tuple[str, ...] = ("stock", "etf")

# 미국 종목의 섹터·업종 표시 설정 — utils/industry_map.py에서 화면 표시명에 적용한다.
# SP500·NDX100에 저장된 Yahoo 섹터·업종 관계로 작성한 목록이며 전체 업종 사전은 아니다.
# display: sector는 섹터 label, industry는 industries의 표시명을 사용한다.
# 원문 키는 유지하고 표시명·display를 수정한다. 한국·호주의 다른 분류체계는 포함하지 않는다.
# industries 값: "표시명" 이면 업종 칸만 그 이름이다. ("묶음", "표시명") 이면 업종 칸은 표시명,
# 섹터 칸은 "섹터/묶음" 으로 나온다 — 한 섹터 안에서 업종 계열을 구분하고 싶을 때 쓴다.
# 예) "Software - Application": ("소프트웨어", "어플리케이션") → 섹터 "기술/소프트웨어", 업종 "어플리케이션".
INDUSTRY_DISPLAY_CONFIG = {
    "Basic Materials": {
        "label": "기초소재",
        "display": "industry",
        "industries": {
            "Agricultural Inputs": "농업",
            "Building Materials": "건축자재",
            "Chemicals": "화학",
            "Copper": "광물",
            "Gold": "광물",
            "Specialty Chemicals": "화학",
            "Steel": "철강",
        },
    },
    "Communication Services": {
        "label": "커뮤니케이션",
        "display": "industry",
        "industries": {
            "Advertising Agencies": "광고",
            "Electronic Gaming & Multimedia": "게임·미디어",
            "Entertainment": "게임·미디어",
            "Internet Content & Information": "인터넷",
            "Telecom Services": "통신",
        },
    },
    "Consumer Cyclical": {
        "label": "경기소비재",
        "display": "industry",
        "industries": {
            "Apparel Manufacturing": "의류",
            "Apparel Retail": "의류",
            "Auto & Truck Dealerships": "자동차",
            "Auto Manufacturers": "자동차",
            "Auto Parts": "자동차",
            "Footwear & Accessories": "의류",
            "Home Improvement Retail": "소매",
            "Internet Retail": "온라인판매",
            "Leisure": "레저",
            "Lodging": "여행·숙박",
            "Luxury Goods": "명품",
            "Packaging & Containers": "포장·용기",
            "Personal Services": "서비스",
            "Residential Construction": "건설",
            "Resorts & Casinos": "레저",
            "Restaurants": "외식",
            "Specialty Retail": "소매",
            "Travel Services": "여행·숙박",
        },
    },
    "Consumer Defensive": {
        "label": "필수소비재",
        "display": "industry",
        "industries": {
            "Beverages - Brewers": "음료",
            "Beverages - Non-Alcoholic": "음료",
            "Beverages - Wineries & Distilleries": "음료",
            "Confectioners": "제과",
            "Discount Stores": "할인점",
            "Farm Products": "농업매장",
            "Food Distribution": "식료품",
            "Grocery Stores": "식료품",
            "Household & Personal Products": "소비재",
            "Packaged Foods": "식료품",
            "Tobacco": "담배",
        },
    },
    "Energy": {
        "label": "에너지",
        "display": "industry",
        "industries": {
            "Oil & Gas E&P": "석유·가스생산",
            "Oil & Gas Equipment & Services": "에너지장비",
            "Oil & Gas Integrated": "종합에너지",
            "Oil & Gas Midstream": "에너지인프라",
            "Oil & Gas Refining & Marketing": "정유",
        },
    },
    "Financial Services": {
        "label": "금융",
        "display": "industry",
        "industries": {
            "Asset Management": "자산운용",
            "Banks - Diversified": "은행",
            "Banks - Regional": "은행",
            "Capital Markets": "증권",
            "Credit Services": "카드·여신",
            "Financial Data & Stock Exchanges": "금융데이터",
            "Insurance - Diversified": "보험",
            "Insurance - Life": "보험",
            "Insurance - Property & Casualty": "보험",
            "Insurance - Reinsurance": "보험",
            "Insurance Brokers": "보험",
        },
    },
    "Healthcare": {
        "label": "헬스케어",
        "display": "industry",
        "industries": {
            "Biotechnology": "바이오",
            "Diagnostics & Research": "진단·연구",
            "Drug Manufacturers - General": "제약",
            "Drug Manufacturers - Specialty & Generic": "제약",
            "Health Information Services": "의료정보",
            "Healthcare Plans": "건강보험",
            "Medical Care Facilities": "의료기관",
            "Medical Devices": "의료기기",
            "Medical Distribution": "의약품유통",
            "Medical Instruments & Supplies": "의료기기",
        },
    },
    "Industrials": {
        "label": "산업재",
        "display": "industry",
        "industries": {
            "Aerospace & Defense": "우주방산",
            "Airlines": "항공",
            "Building Products & Equipment": "건설",
            "Conglomerates": "복합기업",
            "Consulting Services": "컨설팅",
            "Electrical Equipment & Parts": "전기장비부품",
            "Engineering & Construction": "건설",
            "Farm & Heavy Construction Machinery": "중장비",
            "Industrial Distribution": "산업재",
            "Integrated Freight & Logistics": "물류",
            "Pollution & Treatment Controls": "환경설비",
            "Railroads": "철도",
            "Rental & Leasing Services": "렌탈",
            "Security & Protection Services": "보안",
            "Specialty Business Services": "기업서비스",
            "Specialty Industrial Machinery": "산업기계",
            "Tools & Accessories": "공구",
            "Trucking": "물류",
            "Waste Management": "환경설비",
        },
    },
    "Real Estate": {
        "label": "부동산",
        "display": "industry",
        "industries": {
            "REIT - Diversified": "리츠",
            "REIT - Healthcare Facilities": "리츠",
            "REIT - Hotel & Motel": "리츠",
            "REIT - Industrial": "리츠",
            "REIT - Office": "리츠",
            "REIT - Residential": "리츠",
            "REIT - Retail": "리츠",
            "REIT - Specialty": "리츠",
            "Real Estate Services": "부동산서비스",
        },
    },
    "Technology": {
        "label": "기술",
        "display": "industry",
        "industries": {
            "Communication Equipment": ("장비", "통신"),
            "Computer Hardware": ("장비", "컴퓨터"),
            "Consumer Electronics": "전기가전",
            "Electronic Components": "전기부품",
            "Information Technology Services": "IT서비스",
            "Scientific & Technical Instruments": ("장비", "과학"),
            "Semiconductor Equipment & Materials": ("장비", "반도체"),
            "Semiconductors": "반도체",
            "Software - Application": ("소프트웨어", "어플리케이션"),
            "Software - Infrastructure": ("소프트웨어", "인프라"),
            "Solar": "태양광",
        },
    },
    "Utilities": {
        "label": "유틸리티",
        "display": "industry",
        "industries": {
            "Utilities - Diversified": "유틸리티",
            "Utilities - Independent Power Producers": "발전",
            "Utilities - Regulated Electric": "전력",
            "Utilities - Regulated Gas": "가스",
            "Utilities - Regulated Water": "수도",
        },
    },
}

# 기간 셀렉트(개월) — 시스템 전체가 이 목록 하나만 쓴다(전략·화면별로 따로 두지 않는다).
# 가격 캐시가 못 채우는 구간을 빼는 건 `pool_signal_backtest_service.get_month_options()`.
BACKTEST_MONTH_OPTIONS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 12, 24, 36, 48, 60)
BACKTEST_DEFAULT_DISPLAY_MONTHS = 60

# 종목풀 신호 백테스트의 보유일(거래일) 선택지.
FORWARD_DAY_OPTIONS: tuple[int, ...] = (5, 10, 20, 40, 60)

# 모멘텀 ADR 하한 — 그날 시장 ADR(20일 등락비율)이 이 값 미만이면 신규 진입만 건너뛴다.
# None = 게이트 없음(기본). 시장은 풀 설정의 시장 레짐 지수를 따른다.
# 85~95 는 코스닥 검증에서 확인된 유효 구간 — 100 은 중앙값 부근이라 상시 껌뻑여 제외.
ADR_FLOOR_OPTIONS: tuple[int | None, ...] = (None, 85, 90, 95)

# 모멘텀 업종(한국)·섹터(미국) 상한(%) — 같은 분류가 차지할 수 있는 슬롯 = 내림(슬롯 수 × %), 최소 1.
# 진입할 때 상한에 걸린 후보는 건너뛰고 다음 순위로 채운다. 100 = 상한 없음.
# 분류가 빈 종목은 상한을 적용하지 않는다. 개별주 풀에만 쓴다(ETF 는 분류를 두지 않는다).
INDUSTRY_CAP_PCT_OPTIONS: tuple[int, ...] = (40, 60, 80, 100)

# 거래대금 하한 — 평소(20일 평균) 대비 몇 배 이상이어야 신호로 인정할지. None = 제한 없음.
# **국가별**이다 — 이평선 선택지(SHORT_MA_DAYS_BY_COUNTRY)와 같은 방식으로, 신고가의
# 화면 셀렉트·튜닝 축·저장 검증이 풀 국가의 목록을 쓴다(`utils/new_high_service` 가 골라 준다).
MIN_VALUE_MULT_OPTIONS_BY_COUNTRY: dict[str, tuple[float | None, ...]] = {
    "kor": (None, 2.0, 3.0, 5.0),
    "us": (None, 1.0, 2.0, 3.0),
    "au": (None, 1.0, 2.0, 3.0),
}

# 모멘텀 진입 문턱 — 이격이 "이 배수 × 그 종목의 20일 일평균 변동폭(%)" 이상이어야 진입 자격.
# 청산선(0선) 바로 위의 종목을 사서 하루 만에 되파는 왕복을 막는다(진입에만 적용, 청산 불변).
# None = 문턱 없음(기본·첫 선택지 = 미설정 풀의 보정값이라 도입 전 동작과 같다).
# **국가별**이다 — 이평선 선택지(SHORT/LONG_MA_DAYS_BY_COUNTRY)와 같은 방식으로, 모멘텀·순위·
# 종목풀 설정·튜닝이 풀 국가의 목록을 쓴다(`utils/entry_vol_options` 가 국가로 골라 준다).
ENTRY_VOL_MULT_OPTIONS_BY_COUNTRY: dict[str, tuple[float | None, ...]] = {
    "kor": (None, 1.0, 2.0),
    "us": (None,),
    "au": (None,),
}

# 이평선 일수 선택지 — **국가별**이다. 종목풀 설정·순위·종목풀 백테스트·모멘텀·
# 신고가(이탈선)·보유종목 알림이 전부 여기서 받는다(`utils/ma_options` 가 국가로 골라 준다).
# 한국은 거래일 기준 3·4.5·6·9개월(60·90·120·180), 미국·호주는 관례(50·100일선)에 맞춘
# 50·75·100·150 — 한국:미국 = 1.2 배로 칸마다 짝이 맞아 두 시장 결과를 같은 자리끼리
# 비교할 수 있다. 값을 늘릴 때 이 대응이 깨지지 않는지 함께 본다. 단기는 세 국가 공통.
SHORT_MA_DAYS_BY_COUNTRY: dict[str, tuple[int, ...]] = {
    "kor": (20, 30, 40, 50),
    "us": (20, 30, 40, 50),
    "au": (20, 30, 40, 50),
}
LONG_MA_DAYS_BY_COUNTRY: dict[str, tuple[int, ...]] = {
    "kor": (90, 120, 150, 180, 240),
    "us": (75, 100, 125, 150, 200),
    "au": (75, 100, 125, 150, 200),
}

# -----------------------------------------------------------------------
# 시장지수 추세 (/market-trend)
# -----------------------------------------------------------------------
# 백엔드(추세점수 정규화 / 레짐 판정)에서 쓰는 단일 진실 소스.

# 추세점수 정규화 앵커 퍼센타일. 12개월 괴리율의 상위 P%를 +100, 하위 (100-P)%를 −100 으로
# 환산한다. 예) 95 → 상위 5%/하위 5%, 90 → 상위 10%/하위 10%. 값↓ = 100%/10% 에 더 쉽게 도달.
MARKET_TREND_SCORE_ANCHOR_PERCENTILE = 90

# 추세 점수용 이동평균 일수
MARKET_TREND_SCORE_MA_DAYS = 20

# 시장 추세 알림(`market_trend_notify`)이 다루는 지수·환율 — /market-trend 표의 위에서부터 미국달러까지.
# 나스닥 100 선물과 종목풀 합성 지수는 알림 대상이 아니다.
MARKET_TREND_ALERT_TICKERS: tuple[str, ...] = ("^KS11", "^KQ11", "^SOX", "^DJI", "^GSPC", "^NDX", "KRW=X")

# 시장 추세 슈퍼트렌드의 공통 ATR 기간.
MARKET_TREND_SUPERTREND_PERIOD = 10

# ADR(등락비율, Advance-Decline Ratio) 설정.
# ADR = 기간 내 상승종목수 합 / 하락종목수 합 × 100. 지수는 대형주 몇 종목에 끌려가지만
# ADR 은 '얼마나 많은 종목이 함께 오르는가'(시장 폭)를 본다. 지수가 오르는데 ADR 이 빠지면
# 상승 종목이 좁아지는 국면이라 모멘텀 전략에 불리하다.
MARKET_ADR_WINDOW_DAYS = 20

# 과매수/과매도 판정 경계. 한국 시장에서 통용되는 관례값이다.
MARKET_ADR_OVERHEATED = 120.0
MARKET_ADR_OVERSOLD = 75.0

# 강세/약세를 가르는 중립선. ADR 100 = 상승 종목수와 하락 종목수가 같다.
MARKET_ADR_NEUTRAL = 100.0

# ADR 대상 종목 수 — 시가총액 상위 N 종목. 전 종목이 아니라 상위 N 인 이유는
# 동전주·거래정지 종목의 잡음을 빼고 매일 같은 기준으로 비교하기 위해서다.
MARKET_ADR_UNIVERSE_SIZE = 200

# 사고팔기 하루 순 체결 한도 — 종목별 그날 (매수 체결 − 매도 체결) 건수가 ±이 값을 넘지 못한다.
# 한쪽으로 하루에 이 회차 넘게 쏠리는 것만 막고, 사고 판 것은 서로 상쇄한다(매수 1번 뒤에는 매도 3번까지).
TRADE_DAILY_NET_FILL_LIMIT = 2

# 시장 캘린더(/market-calendar) 하단 요일별 평균 등락률의 기간(개월) 선택지와 기본값.
WEEKDAY_STATS_MONTH_OPTIONS: tuple[int, ...] = (3, 6, 12, 24, 36, 60)
WEEKDAY_STATS_DEFAULT_MONTHS = 3


# ─────────────────────────────────────────────────────────────────────────────
# 튜닝 병렬 프로세스 수
# ─────────────────────────────────────────────────────────────────────────────
# 모멘텀·신고가 화면의 '튜닝' 이 조합마다 백테스트를 돌릴 때 몇 개의 프로세스를 띄울지.
# `None` 이면 이 기계의 논리 코어 수를 그대로 쓴다(최대 32).
#
# 코어를 전부 쓰면 처리량이 최대가 되는 대신 OS·브라우저·mongod 가 밀려 노트북 전체가
# 버벅인다. 특히 Apple Silicon 은 코어가 균질하지 않다 — M4 Pro 14코어는 성능 10 + 효율 4
# 이고, 효율 코어는 성능 코어의 1/4 수준이라 14개를 띄워도 실제 처리량은 11 정도다.
# 늘어나는 건 처리량보다 경합 쪽이다.
#
#   14 (=None, 전체)  처리량 ~11   다른 작업이 밀림
#   10 (성능 코어만)    처리량 ~10   효율 코어 4개가 OS·mongod 몫으로 남는다
#    8               처리량  ~8   여유는 넉넉, 튜닝은 25% 느려짐
#
# 워커는 이미 `os.nice(5)` 로 우선순위를 낮춰 두었지만(`utils/strategy_tuning.py`),
# nice 는 CPU 순서를 양보할 뿐 코어를 비워주지는 않아서 전부 점유하면 효과가 없다.
TUNING_WORKERS: int | None = 10


# ─────────────────────────────────────────────────────────────────────────────
# 보유 종목 차트 기간
# ─────────────────────────────────────────────────────────────────────────────
# 전략 화면(모멘텀·신고가·합성·포트폴리오)과 순위 화면의 「차트」 탭이 몇 개월치 일봉을
# 보여줄지. `utils/holding_chart_service.holding_charts` 가 이 값을 쓰고, 화면 안내 문구
# ("최근 N개월 일봉입니다")도 이 값을 받아 쓴다 — 숫자와 문구가 갈리지 않는다.
#
# 이평선은 잘린 앞부분까지 써서 계산하므로, 이 값을 줄여도 MA240 같은 장기선은 그대로
# 그려진다. 다만 창이 짧으면 장기선이 거의 직선으로 보여 판정선 구실을 못 한다 —
# 장기 이평선이 240일인 풀(kor_div_etf)은 12개월 이상이 읽을 만하다.
HOLDING_CHART_MONTHS = 13

# 차트에 **내 평균 매입가 선**을 그릴지. 끄면 점선과 왼쪽 배지가 함께 사라진다.
# 카드 머리의 「수익률」 배지는 이 스위치와 무관하게 항상 평균 매입가로 계산해 보인다.
#
# 실제로 들고 있는 종목에만 나오므로(`utils/portfolio_io.average_buy_price_by_ticker`)
# 전략 판단에 내 단가가 끼어드는 게 싫을 때 끈다 — 물타기 유혹을 줄이려는 목적이다.
HOLDING_CHART_SHOW_AVG_BUY_PRICE = False


# ─────────────────────────────────────────────────────────────────────────────
# 가격 캐시 점검 슬랙
# ─────────────────────────────────────────────────────────────────────────────
# 가격 캐시 문제(종가·거래량 결측, 의심 날짜 제거)를 **며칠 전 것까지** 슬랙으로 알릴지.
#
# 결측과 전체 재수집으로 되살아나는 과거 의심 날짜는 다음 실행에서도 반복될 수 있다.
# 발견 직후만 알리고 오래된 항목은 로그에만 남긴다. 0 으로 두면 날짜 기반 문제는
# 통보하지 않는다. 수집 실패는 이번 실행 자체의 실패이므로 이 값과 무관하게 항상 알린다.
CACHE_ISSUE_NOTIFY_RECENT_TRADING_DAYS = 2

# ─────────────────────────────────────────────────────────────────────────────
# 로컬 개발(`run_local_dev.py`) 배치 큐 워커 실행 여부
# ─────────────────────────────────────────────────────────────────────────────
# False(기본): 맥미니(서버)에서만 배치를 실행하고, 로컬 개발 서버는 FastAPI·Next 만 띄운다.
# True: 문제 대응 등 필요 시 로컬(`APP_TYPE=Local`)에서도 큐 워커를 함께 띄워 배치를 처리한다.
LOCAL_QUEUE_WORKER_ENABLED = False
