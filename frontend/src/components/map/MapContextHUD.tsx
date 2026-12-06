import { useEffect, useState } from "react";
import { getMapContext } from "../../api/client";

interface MapContextHUDProps {
  lat: number;
  lon: number;
}

export default function MapContextHUD({ lat, lon }: MapContextHUDProps) {
  const [ctx, setCtx] = useState<{
    temperature_c?: number;
    humidity_pct?: number;
    pm2_5?: number;
    cpcb_aqi?: number;
  } | null>(null);

  useEffect(() => {
    const load = () => getMapContext(lat, lon).then(setCtx).catch(() => setCtx(null));
    load();
    const t = setInterval(load, 5 * 60 * 1000);
    return () => clearInterval(t);
  }, [lat, lon]);

  if (!ctx) return null;

  return (
    <div className="absolute top-4 right-4 panel px-3 py-2 text-[10px] z-[1000] pointer-events-none space-y-0.5 min-w-[120px]">
      <p className="font-semibold uppercase tracking-widest text-[#666] mb-1">Live context</p>
      {ctx.temperature_c != null && <p>Temp {ctx.temperature_c.toFixed(0)}°C</p>}
      {ctx.humidity_pct != null && <p>Humidity {ctx.humidity_pct.toFixed(0)}%</p>}
      {ctx.pm2_5 != null && <p>PM2.5 {ctx.pm2_5.toFixed(0)} µg/m³</p>}
      {ctx.cpcb_aqi != null && <p>AQI {ctx.cpcb_aqi.toFixed(0)}</p>}
      <p className="text-[9px] text-[#999] pt-1">CAMS modelled</p>
    </div>
  );
}
