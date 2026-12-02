export function createTickerNameMatcher(search: string) {
  const query = search.trim().toLocaleLowerCase();
  return (ticker: string | null | undefined, name: string | null | undefined): boolean =>
    !query || Boolean(ticker?.toLocaleLowerCase().includes(query) || name?.toLocaleLowerCase().includes(query));
}

export function TickerNameSearchField({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  return (
    <label className="appLabeledField">
      <span className="appLabeledFieldLabel">검색</span>
      <input
        className="form-control"
        type="search"
        value={value}
        placeholder="티커 또는 종목명"
        aria-label="티커 또는 종목명 검색"
        onChange={(event) => onChange(event.target.value)}
      />
    </label>
  );
}
