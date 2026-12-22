/**
 * Vercel Serverless Function: GET /api/stock?ticker=AAPL&range=5y
 * Fetches split- & dividend-adjusted daily close prices from Yahoo Finance.
 */

const ALLOWED_RANGES = new Set(["1y", "2y", "3y", "5y", "10y"]);
const TICKER_PATTERN = /^[A-Z0-9.\-^=]{1,20}$/;

const CURRENCY_SYMBOLS = {
  USD: "$",
  INR: "₹",
  EUR: "€",
  GBP: "£",
  JPY: "¥",
  CAD: "C$",
  AUD: "A$",
  CHF: "CHF ",
  HKD: "HK$",
};

async function fetchYahooChart(ticker, range) {
  const hosts = ["query1.finance.yahoo.com", "query2.finance.yahoo.com"];
  let lastError = null;

  for (const host of hosts) {
    const url = `https://${host}/v8/finance/chart/${encodeURIComponent(ticker)}?range=${encodeURIComponent(range)}&interval=1d&events=div%2Csplits`;
    try {
      const resp = await fetch(url, {
        headers: {
          "User-Agent": "Mozilla/5.0 (compatible; MonteCarloSim/1.0)",
          Accept: "application/json",
        },
        signal: AbortSignal.timeout(9000),
      });
      if (!resp.ok) {
        lastError = new Error(`Upstream returned HTTP ${resp.status} for ${ticker}`);
        continue;
      }
      const data = await resp.json();
      const result = data?.chart?.result?.[0];
      if (!result) {
        const errMsg = data?.chart?.error?.description || `No data found for ticker '${ticker}'.`;
        throw new Error(errMsg);
      }
      return result;
    } catch (err) {
      lastError = err;
    }
  }
  throw lastError || new Error(`Failed to fetch market data for '${ticker}'.`);
}

module.exports = async function handler(req, res) {
  if (req.method !== "GET") {
    res.setHeader("Allow", "GET");
    return res.status(405).json({ error: "Method not allowed. Use GET." });
  }

  const rawTicker = String(req.query?.ticker || "AAPL").trim().toUpperCase();
  const range = String(req.query?.range || "5y").trim().toLowerCase();

  if (!TICKER_PATTERN.test(rawTicker)) {
    return res.status(400).json({
      error: "Invalid ticker symbol. Use letters, numbers, '.', '-', '^', or '=' (e.g., AAPL, RELIANCE.NS, ^NSEI).",
    });
  }

  if (!ALLOWED_RANGES.has(range)) {
    return res.status(400).json({
      error: "Invalid range. Choose one of: 1y, 2y, 3y, 5y, 10y.",
    });
  }

  try {
    const result = await fetchYahooChart(rawTicker, range);
    const meta = result.meta || {};
    const timestamps = Array.isArray(result.timestamp) ? result.timestamp : [];
    const quoteCloses = result.indicators?.quote?.[0]?.close || [];
    const adjCloses = result.indicators?.adjclose?.[0]?.adjclose || [];

    const useAdj = Array.isArray(adjCloses) && adjCloses.length === timestamps.length;
    const rawCloses = useAdj ? adjCloses : quoteCloses;

    const dates = [];
    const prices = [];
    for (let i = 0; i < timestamps.length; i++) {
      const ts = timestamps[i];
      const p = rawCloses[i] ?? quoteCloses[i];
      if (typeof ts !== "number" || typeof p !== "number" || !Number.isFinite(p) || p <= 0) {
        continue;
      }
      dates.push(new Date(ts * 1000).toISOString().slice(0, 10));
      prices.push(Number(p.toFixed(4)));
    }

    if (prices.length < 30) {
      return res.status(404).json({
        error: `Insufficient historical data for '${rawTicker}' (${prices.length} days). Try a longer range or verify the symbol.`,
      });
    }

    const currency = String(meta.currency || "USD").toUpperCase();
    res.setHeader("Cache-Control", "public, s-maxage=900, stale-while-revalidate=3600");
    return res.status(200).json({
      ticker: rawTicker,
      name: String(meta.shortName || meta.longName || rawTicker),
      currency,
      symbol: CURRENCY_SYMBOLS[currency] || `${currency} `,
      exchange: String(meta.exchangeName || meta.fullExchangeName || ""),
      range,
      adjusted: useAdj,
      dates,
      prices,
    });
  } catch (err) {
    const message = err?.message || "Failed to retrieve stock data.";
    const status = /not found|no data/i.test(message) ? 404 : 502;
    return res.status(status).json({ error: message });
  }
};
