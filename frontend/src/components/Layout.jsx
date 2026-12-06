import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import {
  BarChart3,
  Database,
  History as HistoryIcon,
  LayoutDashboard,
  Menu,
  Sparkles,
  X,
} from "lucide-react";

import { useBackend } from "../context/BackendContext";
import { StatusDot } from "./ui";

const NAV_ITEMS = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/predict", label: "Customer Prediction", icon: Sparkles },
  { to: "/performance", label: "Model Performance", icon: BarChart3 },
  { to: "/history", label: "Prediction History", icon: HistoryIcon },
];

const PAGE_META = {
  "/": {
    title: "Dashboard",
    subtitle: "Dataset overview of the UCI Bank Marketing campaign",
  },
  "/predict": {
    title: "Customer Prediction",
    subtitle: "Score a customer with the trained model",
  },
  "/performance": {
    title: "Model Performance",
    subtitle: "Evaluation of the six trained classifiers",
  },
  "/history": {
    title: "Prediction History",
    subtitle: "Every real prediction stored by the API",
  },
};

export default function Layout() {
  const location = useLocation();
  const [mobileOpen, setMobileOpen] = useState(false);
  const { health, modelReady, apiOnline } = useBackend();
  const meta = PAGE_META[location.pathname] || PAGE_META["/"];

  useEffect(() => {
    setMobileOpen(false);
  }, [location.pathname]);

  const statusTone = !apiOnline ? "danger" : modelReady ? "success" : "warning";
  const statusLabel = !apiOnline
    ? "API offline"
    : modelReady
      ? "Model ready"
      : "Model not loaded";

  return (
    <div className="min-h-screen bg-mist-50">
      {mobileOpen ? (
        <button
          type="button"
          aria-label="Close navigation"
          onClick={() => setMobileOpen(false)}
          className="fixed inset-0 z-40 bg-navy-950/50 backdrop-blur-sm lg:hidden"
        />
      ) : null}

      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-[264px] flex-col bg-navy-900 transition-transform duration-300 lg:translate-x-0 ${
          mobileOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex items-center justify-between px-5 pb-4 pt-6">
          <div className="flex items-center gap-3">
            <span className="grid size-10 place-items-center rounded-xl bg-aqua-500/15 text-aqua-400 ring-1 ring-aqua-400/30">
              <BarChart3 size={20} />
            </span>
            <div>
              <p className="text-sm font-bold tracking-tight text-white">BankPredict</p>
              <p className="text-[11px] font-medium uppercase tracking-[0.16em] text-aqua-400/80">
                ML Studio
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setMobileOpen(false)}
            className="rounded-lg p-1.5 text-white/60 hover:bg-white/10 hover:text-white lg:hidden"
            aria-label="Close menu"
          >
            <X size={18} />
          </button>
        </div>

        <nav className="flex-1 space-y-1 px-3 py-4">
          <p className="px-3.5 pb-2 text-[10px] font-semibold uppercase tracking-[0.2em] text-white/35">
            Workspace
          </p>
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) =>
                `nav-item ${isActive ? "nav-item-active" : ""}`
              }
            >
              <item.icon size={17} strokeWidth={2} />
              {item.label}
            </NavLink>
          ))}
        </nav>

        <div className="mx-3 mb-3 rounded-xl border border-white/10 bg-white/[0.04] p-3.5">
          <div className="flex items-center gap-2">
            <StatusDot tone={statusTone} />
            <p className="text-xs font-semibold text-white/90">{statusLabel}</p>
          </div>
          <p className="mt-1.5 text-[11px] leading-relaxed text-white/50">
            {health?.model_detail || "Checking the API status…"}
          </p>
        </div>

        <div className="flex items-center gap-2 border-t border-white/10 px-5 py-4 text-[11px] text-white/40">
          <Database size={13} />
          UCI Bank Marketing · 41,176 rows
        </div>
      </aside>

      <div className="lg:pl-[264px]">
        <header className="sticky top-0 z-30 border-b border-mist-200 bg-white/85 backdrop-blur-md">
          <div className="mx-auto flex w-full max-w-[1440px] items-center gap-3 px-4 py-3.5 sm:px-6 lg:px-8">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-mist-200 p-2 text-navy-800 hover:bg-mist-50 lg:hidden"
              aria-label="Open menu"
            >
              <Menu size={18} />
            </button>
            <div className="min-w-0 flex-1">
              <h1 className="truncate text-base font-semibold tracking-tight text-navy-900 sm:text-lg">
                {meta.title}
              </h1>
              <p className="hidden truncate text-xs text-ink-500 sm:block">{meta.subtitle}</p>
            </div>
            <div className="flex items-center gap-2 rounded-full border border-mist-200 bg-white px-3 py-1.5">
              <StatusDot tone={statusTone} />
              <span className="text-[11px] font-semibold uppercase tracking-[0.1em] text-ink-500">
                {statusLabel}
              </span>
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
