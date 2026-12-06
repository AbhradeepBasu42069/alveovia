import { useEffect, useRef, useState } from "react";
import { Bell } from "lucide-react";
import { fetchNotifications } from "../api/client";
import { useAppStore } from "../store/useAppStore";
import type { AppNotification } from "../types/api";

export default function NotificationDropdown() {
  const [open, setOpen] = useState(false);
  const [items, setItems] = useState<AppNotification[]>([]);
  const ref = useRef<HTMLDivElement>(null);
  const { waypoints, vehicle } = useAppStore();

  useEffect(() => {
    const load = () => {
      fetchNotifications(waypoints, vehicle).then((r) => setItems(r.notifications)).catch(() => {
        setItems([{
          id: "offline",
          severity: "info",
          title: "Notifications unavailable",
          body: "Connect to backend to scan route hazards.",
          timestamp: new Date().toISOString(),
          read: false,
        }]);
      });
    };
    load();
    const t = setInterval(load, 10 * 60 * 1000);
    return () => clearInterval(t);
  }, [waypoints, vehicle]);

  useEffect(() => {
    const handler = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, []);

  const unread = items.filter((n) => !n.read).length;

  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="relative p-2.5 hairline hover:bg-[#f0ece4] transition-colors rounded-sm"
        aria-label="Notifications"
      >
        <Bell size={20} />
        {unread > 0 && (
          <span className="absolute top-1.5 right-1.5 w-2.5 h-2.5 bg-red-600 rounded-full ring-2 ring-[#f7f4ef]" />
        )}
      </button>
      {open && (
        <div className="absolute left-0 top-full mt-2 w-[min(22rem,calc(100vw-2rem))] max-h-[28rem] overflow-y-auto bg-white border-2 border-[#0a0a0a] shadow-xl z-50 rounded-sm">
          <div className="px-4 py-3 bg-[#0a0a0a] text-white">
            <p className="text-sm font-semibold tracking-wide">Route alerts</p>
            <p className="text-xs text-white/70 mt-0.5">Hazard scan for your corridor</p>
          </div>
          {items.length === 0 ? (
            <p className="px-4 py-6 text-sm text-[#666]">No alerts right now.</p>
          ) : (
            items.map((n) => (
              <div key={n.id} className="px-4 py-4 border-b border-[#e5e0d8] last:border-0 hover:bg-[#faf8f5]">
                <p className={`text-sm font-semibold leading-snug ${
                  n.severity === "high" ? "text-red-700"
                    : n.severity === "medium" ? "text-amber-800"
                      : "text-[#0d3b3b]"
                }`}>{n.title}</p>
                <p className="text-sm text-[#444] mt-2 leading-relaxed">{n.body}</p>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}
