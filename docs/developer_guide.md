# 개발자 가이드

유지보수를 위한 문서다. 무엇이 있고 어디가 단일 소스인지, 코드만 봐서는 알 수 없는 결정만 적는다.
화면 사용법·설정값·컬럼은 적지 않는다 — 코드가 단일 소스다.

## 1. 구조

| 층 | 위치 | 역할 |
| --- | --- | --- |
| 웹 | `web/app/<화면>/`, `web/app/api/` | Next.js 화면과 API 프록시. 로직 없는 프록시는 `web/lib/fastapi-proxy.ts` 의 `createFastApiProxy` 로 쓴다 |
| 백엔드 | `fastapi_app/routes/` | 내부 FastAPI(`/internal/...`). 웹만 호출한다 |
| 도메인 서비스 | `utils/<도메인>_service.py` | 화면·API·스크립트가 공용으로 쓰는 계산·오케스트레이션 |
| 저장/IO | `utils/<도메인>_store.py` · `_io.py` | DB·파일 읽기/쓰기 |
| 외부 연동 | `services/` | 외부 API 1소스 1파일, 자체 TTL 캐시 포함. 화면·유틸은 외부를 직접 부르지 않는다 |
| 순수 계산 | `core/strategy/` | 네트워크·DB 없는 지표 계산 |
| 배치 | `scripts/` + `infra/cron/crontab` + `infra/server_scheduler.py` | 운영은 [server_infrastructure.md](server_infrastructure.md) |
| 정적 데이터 | `data/` | 거래일 캘린더 등 연 단위로만 바뀌는 것. 서버에선 읽기 전용 마운트 |
| 레버리지 | `leverage/` | 폐기된 `leverage-switching` 앱에서 이전. 자체 엔진, 시세·슬랙은 `utils` 재사용 |

기존 파일은 옮기지 않는다 — 신규 코드부터 위 기준으로 수렴시킨다.

미국 ETF 구성종목은 `utils/stock_meta_updater.py`의 공통 수집 경로를 거쳐 저장한다. 공식 연동은 ETF 이름으로 정한 발행사(`utils/data_source_catalog.py`의 발행사 규칙)의 것만 호출한다 — 한 운용사 사이트가 막혀도 다른 발행사 ETF 수집은 영향을 받지 않는다. Cloudflare로 막힌 사이트는 `utils/http_session.py`의 `browser_get`이 브라우저 지문을 바꿔 가며 받는다. 공식 연동은 `services/invesco_us_service.py`·`services/ishares_us_service.py`·`services/ishares_au_service.py`·`services/spdr_us_service.py`·`services/vaneck_us_service.py`·`services/vistashares_us_service.py`·`services/ark_us_service.py`·`services/firsttrust_us_service.py`·`services/fidelity_us_service.py`·`services/tortoise_us_service.py`·`services/globalx_us_service.py`·`services/globalx_au_service.py`·`services/vaneck_au_service.py`·`services/victoryshares_us_service.py`·`services/vanguard_us_service.py`·`services/direxion_us_service.py`·`services/roundhill_us_service.py`·`services/alps_us_service.py`·`services/marketdesk_us_service.py`·`services/wisdomtree_us_service.py`·`services/schwab_us_service.py`·`services/proshares_us_service.py`·`services/amplify_us_service.py`, 호주 SPDR 전체 구성종목은 `services/spdr_au_service.py`, SPDR 공시 검증은 `services/spdr_holdings_service.py`, 운용사 공통 XLSX 판독은 `services/xlsx_holdings_service.py`가 담당한다. Global X 공식 페이지 JSON 판독은 `services/globalx_page_service.py`에서 공유한다. iShares 미국·호주의 상품 명단·CSV 검증·정규화는 `services/ishares_holdings_service.py`, Filepoint CSV 검증·정규화는 `services/filepoint_holdings_service.py`, 외부 소스 목록은 `utils/data_source_catalog.py`가 담당한다. 실물 보유 상품은 `services/us_physical_etf_service.py`에서 확인한 공식 공시를 `holdings_cache.disclosure`에 저장하며 주식 구성종목 수집과 구분한다. 구성종목의 상장 시장을 식별할 수 없거나 시세 조회 대상이 아닌 자산은 목록에 유지하되 가격 조회에서 제외한다. 미국 상장 명단은 `utils/us_etf_market_service.py`의 KIS 공통 명단을 사용한다.

### 로컬 실행

```bash
python run_local_dev.py            # FastAPI(8000) + Next dev(3000)
python infra/server_scheduler.py   # 배치 스케줄러 (crontab 파싱 → APScheduler)
```

## 2. 화면과 모듈

| 화면 | 역할 | 서비스 |
| --- | --- | --- |
| `/pools-rank` | 종목풀 순위(추세%)와 종목 관리 | `utils/rankings.py`, `core/strategy/metrics.py` |
| `/pools-risk-return` | 종목풀 종목별 CAGR·MDD 산점도 | `utils/pool_risk_return_service.py` |
| `/pools-settings` | 종목풀 설정 | `utils/pool_settings_store.py` |
| `/pools-backtest` | 종목풀 백테스트 | `utils/pool_signal_backtest_service.py` |
| `/strategy-momentum` | 모멘텀 전략(주간) 선정·백테스트·튜닝 | `utils/momentum_service.py`, `momentum_backtest.py`, `momentum_tuning.py` |
| `/strategy-new-high` | 신고가 전략 선정·백테스트·튜닝 | `utils/new_high_service.py`, `new_high_backtest.py`, `new_high_tuning.py` |
| `/strategy-mix` | 계좌 평가액 기준 합성 운용 — 회수·채우기(합성 백테스트 없음, 백테스트는 각 전략 화면에만 있다) | `utils/strategy_mix_service.py`(계좌·슬리브 설정), `utils/strategy_mix_positions.py`(목표·액션), `utils/mix_sleeve.py`(전략별 현재 상태 어댑터) |
| `/strategy-trade` | 계좌별 분할 매매 전략(합성과 별도, 백테스트 없음). 설정은 `system_config.strategy_trade_settings`, 판단·가격·호가는 `core/strategy/trade/rules.py`와 `strategy_trade_market.py`가 단일 소스다. 회차는 증권사 체결을 재생한 원장(`strategy_trade_ledgers`)으로 정하며, 기준점(`strategy_trade_ledger_anchors`)·일별 체결(`strategy_trade_day_fills`)을 계좌별로 보관하고, 증권사 앱 주문을 처음 본 시각(`strategy_trade_order_seen`, 7일 TTL)을 판정 구간 사용 여부에 쓴다. 배치는 원장을 갱신하고 화면은 저장본을 읽으며 실제 주문 직전에는 다시 검증한다. 잔고와 원장이 맞지 않으면 오류로 막는다. 자동·수동 신호는 같은 Slack 주문·회수 경로를 사용하며, 화면 수동 주문은 `/internal/strategy-trade/manual-order`에서 확인한 뒤 공통 주문 경로로 바로 실행하며 Slack에 결과를 남긴다. | `utils/strategy_trade_service.py`, `strategy_trade_notify.py`, `strategy_trade_threads.py`, `strategy_trade_ledger.py`, `core/strategy/trade/` |
| `/strategy-core-trade` | 코어 사고팔기 — 코어(포트폴리오 전략)와 계좌 사고팔기 종목을 한 계좌에서 운용하고 오늘의 코어 적립·보충 액션을 표시한다(주문 없음). 켜기는 계좌 설정의 `core_trade_enabled`(합성과 한 계좌에서 하나만), 코어 설정은 `account_settings`의 `core_trade_pool`·`core_trade_reserve_cash`(만원)·`core_trade_floor_pct`, 사고팔기 상세 모달·신호 셀은 `/strategy-trade` 화면 것을 공유한다. | `utils/core_trade_service.py`, `core/strategy/core_trade.py` |
| `/leverage-settings` | 레버리지 이동평균 크로스 설정·튜닝 | `leverage/` |
| `/account-settings` | 계좌 메타·증권사 연동·합성 슬리브·보유종목 알림. 운영 계좌 목록은 `load_live_account_docs`를 공유하며 숨김 계좌를 제외한다. 현금·보유·원금이 모두 0인 계좌만 숨길 수 있다. | `utils/account_settings_store.py`, `utils/holdings_alarm_service.py`, `services/broker_api_service.py` |
| `/assets`, `/holdings*` | 자산·보유 | `utils/holdings_detail_service.py`, `portfolio_master` |
| `/daily`, `/weekly`, `/monthly`, `/yearly`, `/dashboard`, `/snapshots` | 일별 원장과 집계 | `utils/daily_fund_service.py` 등 |
| `/market-trend`, `/market-calendar`, `/market`, `/live-24h` | 시장 지수 추세·캘린더·지표 | `utils/market_trend_service.py`, `utils/market_calendar_service.py`, `services/toss_market_service.py` 등 |
| `/kor-market-stock`, `/us-market-stock`, `/kor-market-etf` | 시장별 종목 탐색·종목풀 추가 | `index_constituents`, KIS 마스터 |
| `/ticker`, `/compare` | 개별 종목 상세·비교 | `services/etf_holdings_service.py` |
| `/batch`, `/system` | 배치 수동 실행·상태 | `utils/system_service.py`, `utils/batch_queue.py` |
| `/data-tables` | DB 컬렉션 카탈로그 — 분류·크기·고아 데이터 | `utils/data_table_catalog.py` |
| `/m`, `/m/assets`, `/m/details` | 미니앱. 화면·공통 틀·스타일·데이터 연결은 `web/app/m/`에 모으고, `MobileFrame`이 하단 탐색을 공유하며 `watchlist/`가 관심목록 편집을 담당하며 공용 `/internal/watchlists` API가 MongoDB `watchlists`에 저장한다. 수정 버전으로 동시 덮어쓰기를 차단한다. 국가는 관심목록별 필수 값이며 선택지는 `config.WATCHLIST_COUNTRIES`가 관리한다. 종목이 있는 목록의 국가 변경은 서버에서 차단한다. 미국 종목 검증은 공통 상품 식별 경로, 한국은 공통 종목 메타 조회, 고정 참고 항목은 `config.WATCHLIST_REFERENCE_ITEMS`, 가격은 기존 `/internal/quotes`를 사용하며 관심목록 프로필도 공통 캐시·가격 판정을 공유하며 갱신 성공 여부는 공통 캐시 메타로 판정한다. 브라우저의 목록·종목명·시세 저장본은 표시 전용이며 편집은 서버 수정 버전 확인 뒤에만 허용한다. 고정 시총 상위 탭(`🇺🇸 시총`·`🇰🇷 시총`)은 `config.WATCHLIST_MARKET_CAP_TABS`가 단일 소스이며 `/internal/watchlists/market-cap`이 네이버 시총 API 상위 목록을 제공하고 브라우저는 `config.WATCHLIST_MARKET_CAP_CACHE_SECONDS`(24시간) 동안 `localStorage`에 캐시한다. 차트는 IndexedDB에 저장하고 화면에 보이는 종목부터 공용 갱신 큐로 조회한다. 목록 API는 이름·편집 종목풀 조회를 기다리지 않으며 이름 API와 설정 시점의 편집 옵션 API가 이를 담당한다. 카드 차트·미국 종목명은 `watchlist_chart_service`와 공용 관심목록 API가 담당하며 기존 토스 캔들·미국 종목 마스터를 재사용한다. 참고 시세의 원천은 `WATCHLIST_REFERENCE_ITEMS`가 단일 소스이며 토스 실시간 지수는 공통 가격 캐시를 사용한다. 매크로 차트도 같은 원천의 15분봉을 조회하며 가장 최근 관측 시각부터 24시간을 표시한다. 차트와 가격 조회는 독립적이며 차트 종가를 현재가로 대입하지 않는다. 목록·소그룹의 이모지는 이름의 접두사로 보존한다. 참고 항목도 공통 시세 캐시를 사용하며 목록의 종목과 같은 저장 구조를 쓴다. 모바일 전용 API는 만들지 않으며 `mobile-data.ts`가 기존 API를 합성한다. 가격 판정은 데스크톱과 같은 공통 경로를 사용한다. | `web/app/m/` |

미니앱 업데이트 판정의 단일 소스는 `utils/logger.py`의 `APP_VERSION`이다. `next.config.ts`가 이를 `NEXT_PUBLIC_APP_VERSION`으로 서버·브라우저에 함께 주입하며 별도 환경 설정은 필요 없다. `MiniAppUpdateGate`가 `/api/app-version`과 비교해 버전이 다르면 공용 `AppModal`의 차단 모드로 업데이트를 요구한다. 개발 모드에서는 활성화하지 않으며 버전 API는 금융 데이터 없이 버전만 공개하고 캐시하지 않는다.

미니앱의 설치 정체성과 시작 주소는 `/m/manifest.webmanifest`가 정하며, 데스크톱 설치와 구분한다. 설치 자산은 `web/lib/pwa.ts`, 등록은 `ServiceWorkerRegistrar`, 네트워크 실패 안내는 `public/sw.js`가 담당한다. 서비스워커는 API·자산·시세·인증 응답과 앱 코드를 저장하지 않으며 페이지 이동의 네트워크 실패만 처리한다. 설치에는 HTTPS가 필요하다(로컬 개발의 localhost 예외).

사고팔기의 구버전 화면·배치가 공유 DB를 더 이상 읽지 않으면 `strategy_trade_settings.accounts.*.pools`를 일괄 제거한다. `strategies.*.pool`은 가격 출처와 기존 주문 연결에 사용한다.
`strategy_trade_settings.strategies.*.sort_order`는 계좌별 사고팔기 목록의 표시 순서다.
`strategy_trade_settings.accounts.*.groups`는 사고팔기 표의 계좌별 표시 그룹이며 자산 표의 그룹과 별도로 저장한다.

전략 공용 모듈:
- 전략 시작일은 모멘텀의 `pool_settings.MOMENTUM_START_DATE`, 신고가·포트폴리오의 풀별 `start_date`에 저장한다. 검증은 `utils/strategy_settings.py`, 개별 운용 현황과 합성은 같은 저장일로 계산한다.
- `utils/strategy_settings.py` — 선택지 밖 저장값을 첫 선택지로 보정하고 내역을 돌려준다(화면만; 배치·백테스트는 엄격 검증).
- `utils/strategy_tuning.py` — 선택지 전 조합 백테스트의 지표·축별 평균·병렬 실행. 부모가 데이터를 프리로드해 spawn 워커에 넘기며, 서버 전체에 튜닝 하나만 허용한다. 새 실행·중단 API는 기존 프로세스 풀을 직접 종료한다.

### Slack 주문과 증권사 API

- 합성과 사고팔기의 Slack 주문·확인·취소는 `utils/slack_mock_orders.py`와 서명을 검증하는 `/api/slack/interactions`를 거친다. 주문은 사용자 확인 뒤 `strategy_trade_orders`에 기록한다. 순매수 금액 한도를 넘겨 접수한 수동 주문은 확인 범위와 정정 가격 상한을 주문 기록에 남긴다. 접수와 체결은 별도 상태이며, `slack_mock_order_notify`는 증권사 조회 결과를 같은 스레드로 알린다. 접수 여부를 확인할 수 없으면 재전송하지 않고 기존 기록을 조회한다. 메리츠의 일시적인 조회 통신 오류는 공통 요청 경로에서 제한적으로 재시도하며, API 경로·추적 ID로 복구와 최종 실패를 구분한다. 메리츠 토큰은 사전 갱신 시점과 조회 재시도를 마칠 최소 수명을 분리한다. 갱신은 계좌별 DB 선점 후 공유본을 재확인하며, 같은 단기 토큰이 반환되면 공유 문서의 `refresh_not_before`까지 재발급을 보류한다. 화면에는 인증 갱신 대기로 알리고, 잔고 배치는 계좌별 가능 시각 이후 제한적으로 재조회해 복구 또는 최종 실패를 알린다. 갱신 직후의 만료 응답도 GET만 제한적으로 지연 재조회한다. 토큰 원문 대신 식별 해시와 발급·만료 시각을 기록한다. 주문 결과 조회의 실패는 계좌별로 격리하며 토큰 만료는 다음 배치로 미루고, 다른 오류는 나머지 계좌 처리 후 실패로 보고한다. 주문 전 검증 실패는 미전송으로 구분하고, 주문·정정·취소의 통신 오류는 자동 재전송하지 않는다.
- 계좌 ID로 증권사를 선택하는 잔고·호가·지정가 주문·취소·주문내역 경로는 `services/broker_trade_service.py`다. 연동 설정은 `broker_api_service.PROVIDERS`가 단일 소스다. 나무는 계좌번호를 저장하고 운영·모의 서버는 변경 불가능한 계좌 구분으로 결정한다. 메리츠는 계좌별 키를 쓰며 운영 계좌만 지원한다. 모의 계좌는 계좌 설정의 주문 시험에만 쓰고 합성·사고팔기 운용 계좌 목록에서 제외한다. 운영 API 주문의 계좌 스위치와 일일 한도는 `strategy_trade_orders._require_order_allowed`에서 확인한다.
- 주문 활성 여부는 `broker_trade_service.list_order_states`, 과거 체결 이력은 `list_day_orders`로 분리한다. 메리츠 미국 주문은 기간 내역의 계산 잔량 대신 당일 응답의 실제 잔량과 정정·취소 가능 수량을 대조한다. 당일 조회에서 사라졌다는 이유만으로 만료시키지 않으며 조회 실패·불일치는 명시적으로 차단한다.
- 합성의 주문 대상·수량은 화면과 Slack 알림이 공유하는 `core/strategy/mix/actions.py`의 오늘 액션이 단일 소스다. 사고팔기는 회차 원장으로 주문 대상을 정한다. 메인 메시지와 주문 재검증은 각 전략이 담당한다. 수동 발송·주문 확인·최종 접수는 종목별 공통 거래 시간표를 사용한다. 합성은 주문 직전에 같은 날의 액션·증권사 보유·미체결 주문·호가를 다시 확인하며, Slack에서 승인한 가격이나 수량이 바뀌면 다시 승인받는다.

합성의 활성 신호와 일회용 확인 상태는 `strategy_mix_order_signals`에 계좌·종목별로 둔다. 미사용 합성 신호도 사고팔기와 같은 Slack 회수 경로를 사용한다. 회수는 화면에서 확인한 스레드에 한정하며 주문 기록이 있으면 막는다. 주문번호가 없는 합성 주문은 증권사 접수 여부를 확인하기 전까지 진행 중으로 남겨 중복 주문을 막는다.

사고팔기와 합성의 발송·회수·주문은 `strategy_trade_signal_lock`의 계좌·종목별 MongoDB 예약을 공유한다. 외부 API 대기는 다른 종목을 막지 않으며, 배치는 예약 중인 종목만 다음 실행으로 미룬다. 설정 저장은 해당 계좌의 관련 종목을 함께 예약한다. 실행 중 예약은 소유 토큰으로 갱신하며 경합 로그에 점유 프로세스를 남긴다. `sent_log`는 변경한 항목만 원자적으로 반영한다. 계좌 주문 한도 확인과 접수 전 기록 삽입도 짧은 계좌 예약으로 묶어 동시 주문의 한도 초과를 막고, 증권사 요청은 그 예약 밖에서 실행한다.

원장·기준점은 조회 시작 시각으로 오래된 조회의 덮어쓰기를 막는다. 기준점 복구는 최근 조회 범위에서 해결되지 않을 때 연속된 과거 체결 캐시로 확장하며, 보유가 0이던 시점과 현재 잔고의 일치를 확인해야 한다. 캐시가 끊기면 가격을 추정하지 않는다. 설정 저장 시 원장 확인은 총 회차 수를 줄이는 경우에만 필요하고, 원장이 불명확한 종목의 주문 차단은 유지한다. 계좌·종목·회차·방향의 활성 신호는 하나이며 발송 예약을 전송 전에 저장한다. 전송 결과가 불명확하면 자동 재발송하지 않는다. 예약 키를 바꾸는 배포는 이전 버전의 신호 작업을 종료한 뒤 교체해야 한다.

`strategy_trade_slack_messages`의 신호 원본은 완료·회수 여부의 단일 소스이며 완료 후에도 재주문 방지를 위해 보존한다. 미발주 수동 신호와 답글은 TTL·세션 정리에서 제외한다. 주문 만료 시 체결 수량과 무관하게 활성 발송 기록만 종료하며, 원본은 `signal_expired`로 재주문을 막고 주문 이력과 함께 보존한다. 이 종료 판정은 화면·배치·새 수동 발송이 공유한다. 자동 일반 답글은 `expires_at` TTL을 사용하며 기존 `created_at` TTL은 초기화 시 교체한다. 체결 출처는 주문 기록에서 원장으로 전달한다. 자동 신호를 사람이 승인해 실행한 주문은 `confirmed`로 분류한다. 화면에서 확인 후 바로 실행한 회차 주문은 `manual_order`, 회차 없는 API 직접 주문은 `api`, 증권사 직접 거래는 `hts`로 구분하며 표시·필터는 이 출처를 공유한다. 과거 수동 확인 주문도 수동 주문으로 보존한다. 주문 출처·API 경로 변경은 저장 이력 이전과 프론트·백엔드의 동시 반영이 필요하다.

## 3. DB 단일 소스

| 컬렉션 / 문서 | 내용 |
| --- | --- |
| `fx_quote_cache` | `services/price_service.py`의 통화별 환율 공유 캐시. 서버·배치가 유효기간 내 Yahoo 조회 결과를 재사용 |
| `pool_settings` | 종목풀 정의(국가·통화·벤치마크·풀 성격 stock/etf·보유 종목 수·이평 종류와 기간)와 모멘텀 설정(`MOMENTUM_START_DATE`·`ADR_FLOOR`·`ENTRY_VOL_MULT`·`INDUSTRY_CAP_PCT` — 상한은 개별주 풀만). 화면 `/pools-settings` |
| `account_settings` | 계좌 정의(운영/모의 구분 `env` 포함)·합성 배분·코어 사고팔기 설정 |
| `stock_meta` | 종목 관리 원본(버킷·종목명). 삭제는 즉시 하드 딜리트 |
| `stock_cache_meta` | 저빈도 메타(`meta_cache`)·ETF 구성종목(`holdings_cache`). 구성종목 갱신은 저장된 계산 캐시를 제거하며, 상세·비교 화면은 `services/stock_cache_service.py`의 원본 식별값으로 메모리 캐시도 검증한다 |
| `pool_strategy_backtest` | 종목풀별 저장된 전략 백테스트 결과. 풀 삭제 시 함께 제거 |
| `cache_refresh_status` | 종목풀별 가격 캐시 갱신 완료 시각. 풀 삭제 시 함께 제거 |
| 가격 캐시 | `utils/cache_utils.py` Parquet → Mongo. 요청한 풀만 읽고 다른 풀로 fallback 하지 않는다. **소유자 캐시는 `cache_<소유자>_stocks`, 소유자 없는 참조 시세(환율·레버리지 지수)는 `reference_*`** — 수명이 정반대라 이름 형식을 나눠 둔다(§6) |
| `index_constituents` | SP500/NDX100/KOSPI200/KOSDAQ150 구성종목. 파일이 아닌 DB 인 이유: 서버 `data/` 가 읽기 전용. 한국은 공식 API 가 없어 **추종 ETF 보유종목**을 명단으로 쓴다(`KOR_INDEX_SOURCES`) |
| `kor_dividend_stocks` | `/kor-dividend`가 읽는 배당·재무 원시값. 수집 배치는 `/kor-market-stock`의 코스피 보기와 같은 종목 선정 함수를 사용한다 |
| `system_config.momentum_settings` / `new_high_settings` | 전략 설정, 풀별 `settings_by_pool` |
| `leverage_config` / `leverage_state` | 레버리지 전략 설정·상태 |
| `portfolio_master` | 계좌 보유·메모·표시용 그룹 구분선(단일 컬렉션) |
| `daily_fund_data` → `weekly_fund_data` / `monthly_fund_data` | 일별 원장이 기준, 주/월은 재집계 |
| `batch_locks`, `batch_queue` | 배치 락·큐 |
| `daily_snapshots` | 일자별 계좌 자산 스냅샷. **계좌를 지워도 남긴다** — 지우면 지난 수익률 그래프가 바뀐다 |

컬렉션이 무엇에 속하는지는 **`utils/data_table_catalog.py` 가 단일 소스**다 (§4 참조).

거래일 캘린더만 파일(`data/country/<국가>/market_calendars.json`)이다. 없거나 범위 밖이면 에러.

## 4. 지켜야 할 규칙

- **암묵적 기본값 금지.** 설정이 없으면 에러. 화면은 폼 대신 실패 사유를 보여준다.
- **호주 티커는 `ASX:` 접두사.** 미국과 영문 티커가 겹친다(`TECH`, `HACK`). DB·API·화면까지 붙인 채로 유통하고, 외부 호출 직전에만 `utils/asx_ticker.py` 로 벗긴다. 구성종목의 상장 국가는 수집 소스 신호로만 판별(추정 금지).
- **캐시 TTL 은 `config.py` 상수 3개**(`CACHE_TTL_LIVE/COMPUTE/SLOW`)와 `utils/ttl_cache.TtlCache` 만 쓴다.
- **종목 가격 경로는 수집 어댑터(`utils/realtime_quotes.py`) → 공통 시세 서비스(`services/price_service.py`) → 봉 반영(`utils/effective_prices.py`)이다.** 화면·전략·알림은 공통 시세·확정 종가 결과만 사용한다. 관심목록의 정규장·확장 등락률과 세션별 노출 정책도 `price_service.quote_session_changes`가 정한다. 확정 정규장 등락률은 기존 확정 봉 경로로 비동기 확인해 거래일별 공유 캐시에 두며 현재가 응답을 지연시키지 않는다. 참고 시세의 제공처 지연 표기는 `WATCHLIST_REFERENCE_ITEMS`가 단일 소스이며 시세 API를 통해 전달한다. 거래대금·NAV 수집은 가격 판정과 별개다.
- 관심목록의 시간 단위 변동률은 공통 현재가와 `watchlist_hour_change`가 비동기로 확보한 분봉을 비교한다. 분봉 조회를 기다리느라 현재가 응답이 지연되지 않는다.
- **최신 거래일 기준 날짜(화면 `as_of`)는 모든 시장 공통 한국 날짜.** 단 **실시간을 붙일 봉의 날짜**는 그 시장 현지 날짜다(`utils/effective_prices.effective_bar_date`) — 한국 날짜로 미국 봉을 세면 하루 어긋난다.
- **제외 종목(`exclude_from_trading`)** 은 **거래 제외**다 — 순위 번호는 받고(순위·모멘텀 화면 번호가 같아야 한다), 모든 선정·백테스트 매매에서는 뺀다. 모멘텀은 `compute_signals(excluded=…)` 로 진입만 막는다.
- **배치 추가·삭제는 7곳을 함께 고친다**: `utils/system_service.py` 의 `SystemAction`·`SCHEDULE_ROWS`·`_SCRIPT_BY_ACTION`, `web/app/api/system/route.ts` 의 `allowed`, `web/lib/system-store.ts`, `web/app/batch/SystemManager.tsx`, `infra/cron/crontab`. 한 곳이 빠지면 `/batch` 에서 400.
- **새 컬렉션은 `utils/data_table_catalog.py` 에 등록한다.** 종목풀·계좌 삭제(`purge_owner`)와 고아 점검(`scan_orphans`)이 이 카탈로그 하나만 본다. 등록하지 않으면 `/data-tables` 에 **미분류**로 뜨고, 소유자를 지울 때 함께 정리되지 않는다.
- 사고팔기 체결 조회 캐시와 회차 원장·기준점은 `account_id`로 계좌 삭제에 연동한다. 증권사 주문 이력은 계좌 삭제 후에도 보존한다.
- **종목풀·계좌 삭제는 `purge_owner()` 를 쓴다.** 지울 자리를 삭제 함수가 직접 들고 있으면 컬렉션이 늘 때마다 한쪽만 갱신돼 찌꺼기가 남는다(§6).
- **소유자 삭제와 가격 캐시·저장 백테스트 쓰기는 같은 소유자 잠금으로 직렬화한다.** 정리 실패 시 소유자 문서를 지우지 않는다.
- **폐기는 코드·DB·crontab·문서까지 전부 제거.**
- 실시간 값을 주는 Next API 는 응답에 `Cache-Control: no-store`.

### 자산 수익률 정의

- 기간 수익률 = `period_profit / 직전 기간 총자산`. 분자는 누적손익 차분이라 입출금이 제거된다.
- 누적 수익률 = `cumulative_profit / total_principal` (ROI).
- 합계 행은 `/daily` 입력 입출금으로 정확하고, 계좌별 행은 스냅샷 원금 차이로 추정한다 — 인출일에 원금 수정을 같은 날 반영하지 않으면 왜곡된다.
- 프론트는 백엔드 값을 그대로 쓴다(자체 계산 금지).

## 5. 화면 UI 표준

`/pools-rank` 레이아웃이 기준. 메뉴 헤더(메뉴명 / 요약) → 메인 헤더(`appMainHeader`: 주 제어 / 특별 버튼) → CRUD 액션 헤더(버튼 2개 이상일 때만 별도 줄) → 테이블(AG Grid, `AppAgGrid`).
컨트롤 높이 30px 은 `globals.css` 공통 클래스에서만 정한다. 공용 셀 표기는 `web/lib/grid-cells.tsx`. 업종·섹터 노출은 풀 성격(`pool_kind`)이 기준.

## 6. 겪은 문제

| 증상 | 원인 | 조치 |
| --- | --- | --- |
| 주말 나스닥선물 변동률이 -1.01%→+0.57%→+1.60%로 변경 | 시간봉 마감 추정과 연속 선물 일봉 비교 모두 quote 기준가와 불일치. 야후 금요일 일봉도 사후 변경됨 | `price_service`는 NQ=F의 단일 history metadata 응답에서 현재가·전일 기준가·제공 등락률을 함께 읽는다. 필수값 누락 시 오류, 일봉·시간봉 대체 폐기. 환율 경로 유지 |
| 튜닝 중 Mongo 타임아웃, 다른 화면까지 실패 | 워커 여러 개가 동시에 DB 읽음 | 부모 프리로드 + 워커 캐시 시딩(`strategy_tuning.seed_worker_caches`) |
| 중단·새 실행 뒤 튜닝 워커 누적 | 요청 스트림이 첫 결과를 기다리는 동안 연결 종료를 처리하지 못함 | 서버 전역 실행 핸들 + 프로세스 풀 강제 종료 |
| 호주 종목이 미국 변동률로 표시 | 티커만으로 시장 구분 불가 | `ASX:` 접두사 규칙 |
| NASDAQ100 갱신이 한 달간 조용히 실패 | 위키 문서 이동 | 구성종목 수 범위 검증, 벗어나면 실패 처리·슬랙 |
| `/batch` 버튼 400 | 배치 목록 7곳 중 누락 | 위 체크리스트 |
| 삭제한 종목풀 데이터가 수백 건 남음 | 지울 자리가 `delete_pool`/`delete_account` 안에 흩어져 컬렉션이 늘 때 누락 | `utils/data_table_catalog.py` 로 소유 관계를 선언하고 삭제·점검·화면이 공유 |
| 고아 점검이 환율 캐시를 "주인 없는 데이터" 로 잡음 | OHLCV 저장 코드를 재사용하려고 환율·레버리지도 `cache_<토큰>_stocks` 에 넣어, 소유자 캐시와 이름 형식이 같았다 | 참조 시세를 `reference_*` 로 분리(`cache_utils._REFERENCE_COLLECTIONS`). 예외 목록으로 막지 않고 형식을 갈랐다 |
| `/batch` 에 뜨는데 실행 버튼이 400 (`kor_dividend_stocks`) | `SCHEDULE_ROWS` 에만 등록되고 `SystemAction`·`_SCRIPT_BY_ACTION`·crontab 누락 | 위 7곳 체크리스트대로 채움 |

합성 액션 사유는 `core/strategy/mix/actions.py`에서 조립하며 화면·슬랙이 같은 문구를 읽는다. 포트폴리오 `current_positions`의 거래 내역 중 기준일 거래를 `SlotState.engine_trades`로 전달하며 목표 계산에는 사용하지 않는다.

`utils/share_allocation.py`에는 슬롯 엔진의 백테스트 시작 자본(`backtest_initial_capital`)만 남아 있다. 목표 금액을 정수 주수로 나누던 배분은 합성이 고정 기준금액 회수·채우기로 바뀌며 폐기했다.

2026-09-09 전환: 기존 설정값은 새 정책에 전용하지 않고 사용자 결정으로 전 계좌 0 초기화 후 옛 필드를 제거했다. 전환 전 로컬 백업은 `backups/mix-allowance-20260909T090452Z.json`이며 저장소 추적 대상이 아니다.

합성 운용 응답의 `currency`·`krw_rate`는 계좌 국가 통화와 평가에 사용한 환율이다. 화면의 총액·평가액·목표액·배분액은 원화 계산값을 해당 환율로 나누어 표시하고, 종목 가격은 원래 현지 통화 값을 표시한다.

모멘텀·신고가 `current_positions`의 `target_holdings`·`target_entries`는 실시간 표시를 적용하기 전 확정 엔진 상태다. 합성 목표는 이 상태만 읽으며, 목표 밖 계좌 종목의 평가도 엔진 기준일까지의 종가로 제한한다.

합성 계좌 설정은 `mix_harvest_pct`·`mix_refill_pct`를 함께 저장한다. 운용 기준금액은 저장하지 않고 계좌 평가액에서 계산한다.
`mix/capital_policy.py`가 화면·슬랙의 단일 판정 경로다. 미설정 계좌는 주문을 생성하지 않는다.
