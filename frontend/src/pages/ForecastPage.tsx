import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useAppStore } from "../store/useAppStore";
import { forecastHealth } from "../api/client";
import { FORECAST_GUIDE } from "../lib/forecastGuide";
import RriLineChart from "../components/RriLineChart";

const HORIZONS = [3, 5] as const;

function GuideText({ text }: { text: string }) {
  const paragraphs = text.trim().split(/\n\n+/);
  return (
    <div className="space-y-4 text-sm text-[#333] leading-relaxed">
      {paragraphs.map((para) => {
        const parts = para.split(/(\*\*[^*]+\*\*)/g);
        return (
          <p key={para.slice(0, 40)}>
            {parts.map((part, i) =>
              part.startsWith("**") && part.endsWith("**") ? (
                <strong key={i} className="text-[#0a0a0a]">{part.slice(2, -2)}</strong>
              ) : (
                <span key={i}>{part}</span>
              ),
            )}
          </p>
        );
      })}
    </div>
  );
}

export default function ForecastPage() {
  const { waypoints, subject, vehicle, result } = useAppStore();
  const [active, setActive] = useState<number>(3);
  const [data, setData] = useState<Awaited<ReturnType<typeof forecastHealth>> | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (waypoints.length < 2) {
      setError("Complete a route simulation first.");
      setLoading(false);
      return;
    }
    setLoading(true);
    forecastHealth(waypoints, subject, vehicle, [...HORIZONS])
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : "Forecast failed"))
      .finally(() => setLoading(false));
  }, [waypoints, subject, vehicle]);

  if (!result) {
    return (
      <div className="p-8 text-center">
        <p className="text-[#666]">Run a simulation first.</p>
        <Link to="/app/route" className="text-sm underline mt-2 inline-block">Build route</Link>
      </div>
    );
  }

  const snap = data?.horizons?.[String(active)];
  const means = data?.climate_means;

  return (
    <div className="h-full overflow-y-auto p-6 max-w-4xl mx-auto">
      <h1 className="font-display text-3xl font-bold tracking-tighter">Health outlook</h1>
      <p className="text-sm text-[#666] mt-1">
        3–5 day route forecast with Climate-Seasonal Graph Kriging (CSGK) + digital twin.
      </p>

      <div className="panel p-6 mt-6 bg-white">
        <p className="text-xs uppercase tracking-widest text-[#666] mb-4">Understanding this page</p>
        <GuideText text={FORECAST_GUIDE} />
      </div>

      <div className="flex gap-2 mt-6">
        {HORIZONS.map((h) => (
          <button
            key={h}
            type="button"
            onClick={() => setActive(h)}
            className={`px-4 py-2 text-sm hairline ${active === h ? "bg-[#0a0a0a] text-white" : "bg-white hover:bg-[#f0ece4]"}`}
          >
            {h} days
          </button>
        ))}
      </div>

      {loading && <p className="mt-8 text-sm text-[#666]">Computing CSGK forecast…</p>}
      {error && <p className="mt-8 text-sm text-red-700">{error}</p>}

      {snap && !loading && (
        <div className="mt-8 space-y-6">
          <div className="panel p-6 bg-white">
            <div className="flex items-baseline gap-4 flex-wrap">
              <p className="font-display text-5xl font-bold tracking-tighter">{snap.rri}</p>
              <span className="text-sm text-[#666]">RRI at day {active}</span>
              <span className={`text-xs uppercase tracking-widest px-2 py-0.5 hairline ${
                snap.concern_level === "high" ? "bg-red-50 text-red-800"
                  : snap.concern_level === "moderate" ? "bg-amber-50 text-amber-800"
                    : "bg-emerald-50 text-emerald-800"
              }`}>{snap.concern_level}</span>
            </div>
            <p className="text-sm text-[#444] mt-4 leading-relaxed">{snap.explanation}</p>
            <div className="grid grid-cols-3 gap-4 mt-6 text-center">
              <div className="hairline p-3 bg-[#faf8f5]">
                <p className="text-xs text-[#666]">LBI</p>
                <p className="text-xl font-bold">{snap.lbi}</p>
                <p className="text-[10px] text-[#999]">Δ {snap.delta_lbi > 0 ? "+" : ""}{snap.delta_lbi}</p>
              </div>
              <div className="hairline p-3 bg-[#faf8f5]">
                <p className="text-xs text-[#666]">Deposited</p>
                <p className="text-xl font-bold">{snap.deposited_ug}</p>
                <p className="text-[10px] text-[#999]">µg PM2.5</p>
              </div>
              <div className="hairline p-3 bg-[#faf8f5]">
                <p className="text-xs text-[#666]">Trend</p>
                <p className="text-xl font-bold capitalize">{snap.trend}</p>
              </div>
            </div>
          </div>

          <div className="grid md:grid-cols-2 gap-4">
            <div className="panel p-5 bg-white">
              <p className="text-xs uppercase tracking-widest text-[#666] mb-2">Climate impact</p>
              <p className="text-sm text-[#333] leading-relaxed">
                {data?.climate_impact || "Climate features loaded with the live weather field."}
              </p>
              {means && (
                <div className="grid grid-cols-2 gap-2 mt-4 text-[11px] text-[#555]">
                  <div className="hairline p-2 bg-[#faf8f5]">
                    Temp <span className="float-right font-medium text-[#0a0a0a]">{means.temperature_c ?? "—"}°C</span>
                  </div>
                  <div className="hairline p-2 bg-[#faf8f5]">
                    Humidity <span className="float-right font-medium text-[#0a0a0a]">{means.humidity_pct ?? "—"}%</span>
                  </div>
                  <div className="hairline p-2 bg-[#faf8f5]">
                    Rain <span className="float-right font-medium text-[#0a0a0a]">{means.precipitation_mm ?? "—"} mm</span>
                  </div>
                  <div className="hairline p-2 bg-[#faf8f5]">
                    Wind <span className="float-right font-medium text-[#0a0a0a]">{means.wind_speed_ms ?? "—"} m/s</span>
                  </div>
                </div>
              )}
            </div>
            <div className="panel p-5 bg-white">
              <p className="text-xs uppercase tracking-widest text-[#666] mb-2">Season impact</p>
              {data?.season_label && (
                <p className="text-sm font-medium text-[#0a0a0a] mb-2">{data.season_label}</p>
              )}
              <p className="text-sm text-[#333] leading-relaxed">
                {data?.season_impact || "Seasonal day-of-year features modulate the route field."}
              </p>
              {means && (
                <p className="text-[11px] text-[#999] mt-3">
                  CAMS route PM2.5 {means.cams_mean_pm25 ?? "—"} µg/m³ → CSGK {means.csgk_mean_pm25 ?? "—"} µg/m³
                  {" "}({(means.mean_correction_pct ?? 0) > 0 ? "+" : ""}{means.mean_correction_pct ?? 0}% mean correction, capped ±40%).
                </p>
              )}
            </div>
          </div>

          {data?.daily_series && (
            <div className="panel p-6 bg-white">
              <p className="text-xs uppercase tracking-widest text-[#666] mb-2">Daily RRI trajectory</p>
              <p className="text-[11px] text-[#888] mb-4">Line shows projected RRI after each simulated commute day — read left to right for trend.</p>
              <RriLineChart series={data.daily_series} activeDays={active} />
            </div>
          )}

          <p className="text-[11px] text-[#999]">{data?.model_note}</p>
        </div>
      )}

      <Link to="/app/results" className="inline-block mt-8 text-sm underline">← Back to results</Link>
    </div>
  );
}
